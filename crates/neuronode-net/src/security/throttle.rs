//! Async token-bucket bandwidth limiter backed by `governor`.

use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use governor::clock::DefaultClock;
use governor::state::{InMemoryState, NotKeyed};
use governor::{Quota, RateLimiter};

type ByteRateLimiter = RateLimiter<NotKeyed, InMemoryState, DefaultClock>;

/// Decimal megabits per second to bytes per second (`1 Mbps = 125,000 B/s`).
const BYTES_PER_SEC_PER_MBPS: f64 = 125_000.0;

#[derive(Debug)]
struct InnerLimiter {
    limiter: Option<ByteRateLimiter>,
    max_burst: usize,
    bytes_per_sec: u64,
    bytes_transferred: AtomicU64,
}

/// Cloneable async bandwidth limiter enforcing upload or download caps on byte streams.
#[derive(Debug, Clone)]
pub struct BandwidthLimiter {
    inner: Arc<InnerLimiter>,
}

impl BandwidthLimiter {
    /// Creates a new limiter from a rate in decimal Mbps (`0.0` = unlimited).
    pub fn from_mbps(mbps: f64, burst_bytes: usize) -> Self {
        let bytes_per_sec = if mbps <= 0.0 || !mbps.is_finite() {
            0
        } else {
            (mbps * BYTES_PER_SEC_PER_MBPS).round().max(1.0) as u64
        };
        Self::from_bytes_per_sec(bytes_per_sec, burst_bytes)
    }

    /// Creates a new limiter from a rate in bytes per second (`0` = unlimited).
    pub fn from_bytes_per_sec(bytes_per_sec: u64, burst_bytes: usize) -> Self {
        if bytes_per_sec == 0 {
            return Self {
                inner: Arc::new(InnerLimiter {
                    limiter: None,
                    max_burst: usize::MAX,
                    bytes_per_sec: 0,
                    bytes_transferred: AtomicU64::new(0),
                }),
            };
        }

        let rate_u32 = bytes_per_sec.min(u32::MAX as u64) as u32;
        let rate_nz = NonZeroU32::new(rate_u32).expect("bytes_per_sec > 0");
        // Clamp burst to at least 1 byte and at most u32::MAX; if the requested burst
        // exceeds the per-second rate on very low-bandwidth links, cap to `rate_u32`
        // unless the caller needs a larger slice (we slice in `acquire`).
        let burst_u32 = burst_bytes
            .max(1)
            .min(u32::MAX as usize)
            .min(rate_u32 as usize) as u32;
        let burst_nz = NonZeroU32::new(burst_u32).expect("burst >= 1");

        let quota = Quota::per_second(rate_nz).allow_burst(burst_nz);
        let limiter = RateLimiter::direct(quota);

        Self {
            inner: Arc::new(InnerLimiter {
                limiter: Some(limiter),
                max_burst: burst_u32 as usize,
                bytes_per_sec,
                bytes_transferred: AtomicU64::new(0),
            }),
        }
    }

    /// Returns an unlimited limiter that records transferred bytes without waiting.
    pub fn unlimited() -> Self {
        Self::from_bytes_per_sec(0, 1)
    }

    /// Waits until `bytes` tokens are available and records them as transferred.
    ///
    /// Transfers larger than the bucket burst capacity are transparently sliced into
    /// sub-acquisitions of at most `max_burst` bytes so `governor` never returns
    /// `InsufficientCapacity`.
    pub async fn acquire(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        self.inner
            .bytes_transferred
            .fetch_add(bytes as u64, Ordering::Relaxed);

        let Some(ref limiter) = self.inner.limiter else {
            return;
        };

        let mut remaining = bytes;
        while remaining > 0 {
            let take = remaining.min(self.inner.max_burst);
            let n = NonZeroU32::new(take as u32).expect("take >= 1");
            // `take <= max_burst`, so capacity is guaranteed sufficient.
            let _ = limiter.until_n_ready(n).await;
            remaining -= take;
        }
    }

    /// Configured rate limit in bytes per second (`0` means unlimited).
    pub fn bytes_per_sec(&self) -> u64 {
        self.inner.bytes_per_sec
    }

    /// Maximum single acquisition burst size in bytes.
    pub fn max_burst(&self) -> usize {
        self.inner.max_burst
    }

    /// Cumulative bytes accounted through this limiter.
    pub fn bytes_transferred(&self) -> u64 {
        self.inner.bytes_transferred.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    #[tokio::test]
    async fn unlimited_records_bytes_without_delay() {
        let limiter = BandwidthLimiter::unlimited();
        let start = Instant::now();
        limiter.acquire(10 * 1024 * 1024).await;
        assert!(start.elapsed() < Duration::from_millis(50));
        assert_eq!(limiter.bytes_transferred(), 10 * 1024 * 1024);
    }

    #[tokio::test]
    async fn throttles_bytes_including_requests_larger_than_burst() {
        // 4000 bytes/s with 1000-byte burst: acquiring 2000 bytes should consume the 1000-byte
        // initial burst and then wait ~250 ms for the next 1000 bytes.
        let limiter = BandwidthLimiter::from_bytes_per_sec(4000, 1000);
        let start = Instant::now();
        limiter.acquire(2000).await;
        let elapsed = start.elapsed();
        assert!(
            elapsed >= Duration::from_millis(180),
            "expected throttling delay >= 180ms, got {elapsed:?}"
        );
        assert_eq!(limiter.bytes_transferred(), 2000);
    }
}
