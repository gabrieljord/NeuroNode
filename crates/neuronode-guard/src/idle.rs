//! Dynamic volunteer host idle detection (pauses training on user activity or full-screen apps).

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// Observed snapshot of host user/system activity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostActivity {
    /// Seconds since last keyboard/mouse interaction (if available on this OS).
    pub user_idle_secs: Option<u64>,
    /// Current aggregate host CPU utilization in `[0.0, 1.0]`.
    pub cpu_utilization: f64,
    /// Whether a full-screen application (e.g., game/video) is currently active.
    pub fullscreen_active: bool,
    /// Optional explicit user pause override.
    pub manual_pause: bool,
}

impl Default for HostActivity {
    fn default() -> Self {
        Self {
            user_idle_secs: Some(300),
            cpu_utilization: 0.1,
            fullscreen_active: false,
            manual_pause: false,
        }
    }
}

/// Pluggable probe reading host activity signals.
pub trait HostActivityProbe: Send + Sync {
    fn sample(&self) -> HostActivity;
}

/// Cross-platform system activity probe.
///
/// - **Linux:** Samples `/proc/stat` deltas to measure live CPU utilization.
/// - **macOS:** Uses `ioreg -c IOHIDSystem` to read `HIDIdleTime` seconds when available.
#[derive(Debug, Default)]
pub struct SystemActivityProbe {
    #[cfg(target_os = "linux")]
    prev_cpu: Mutex<Option<(u64, u64)>>,
    fullscreen_override: Arc<Mutex<bool>>,
    manual_pause: Arc<Mutex<bool>>,
}

impl SystemActivityProbe {
    pub fn new() -> Self {
        Self::default()
    }

    /// Hook allowing desktop tray/window monitors to report full-screen state.
    pub fn set_fullscreen_active(&self, active: bool) {
        if let Ok(mut g) = self.fullscreen_override.lock() {
            *g = active;
        }
    }

    /// Hook allowing the user to manually pause/resume volunteer compute.
    pub fn set_manual_pause(&self, paused: bool) {
        if let Ok(mut g) = self.manual_pause.lock() {
            *g = paused;
        }
    }

    #[cfg(target_os = "linux")]
    fn sample_cpu_linux(&self) -> f64 {
        let Ok(contents) = std::fs::read_to_string("/proc/stat") else {
            return 0.0;
        };
        let Some(first) = contents.lines().next() else {
            return 0.0;
        };
        let nums: Vec<u64> = first
            .split_whitespace()
            .skip(1)
            .filter_map(|s| s.parse().ok())
            .collect();
        if nums.len() < 4 {
            return 0.0;
        }
        let idle = nums[3] + nums.get(4).copied().unwrap_or(0);
        let total: u64 = nums.iter().sum();

        let mut prev = self.prev_cpu.lock().unwrap_or_else(|e| e.into_inner());
        let util = if let Some((prev_idle, prev_total)) = *prev {
            let dt = total.saturating_sub(prev_total);
            let di = idle.saturating_sub(prev_idle);
            if dt == 0 {
                0.0
            } else {
                (dt.saturating_sub(di) as f64 / dt as f64).clamp(0.0, 1.0)
            }
        } else {
            0.0
        };
        *prev = Some((idle, total));
        util
    }

    #[cfg(target_os = "macos")]
    fn sample_idle_secs_macos() -> Option<u64> {
        let out = std::process::Command::new("ioreg")
            .args(["-c", "IOHIDSystem"])
            .output()
            .ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines() {
            if line.contains("HIDIdleTime")
                && let Some(val) = line.split('=').nth(1)
                && let Ok(ns) = val.trim().parse::<u64>()
            {
                return Some(ns / 1_000_000_000);
            }
        }
        None
    }
}

impl HostActivityProbe for SystemActivityProbe {
    fn sample(&self) -> HostActivity {
        let fullscreen_active = self.fullscreen_override.lock().map(|g| *g).unwrap_or(false);
        let manual_pause = self.manual_pause.lock().map(|g| *g).unwrap_or(false);

        #[cfg(target_os = "linux")]
        let (cpu_utilization, user_idle_secs) = (self.sample_cpu_linux(), None);

        #[cfg(target_os = "macos")]
        let (cpu_utilization, user_idle_secs) = (0.0, Self::sample_idle_secs_macos());

        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let (cpu_utilization, user_idle_secs) = (0.0, None);

        HostActivity {
            user_idle_secs,
            cpu_utilization,
            fullscreen_active,
            manual_pause,
        }
    }
}

/// Policy thresholds controlling when volunteer compute pauses and resumes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdlePolicy {
    /// Pause when user input occurred within this many seconds (if probe reports idle time).
    pub min_user_idle_secs: u64,
    /// Pause when host CPU utilization exceeds this ratio (e.g., `0.85`).
    pub max_host_cpu_utilization: f64,
    /// Pause immediately whenever a full-screen app is detected.
    pub pause_on_fullscreen: bool,
    /// Hysteresis cooldown after activity clears before resuming compute.
    pub resume_cooldown_secs: u64,
}

impl Default for IdlePolicy {
    fn default() -> Self {
        Self {
            min_user_idle_secs: 60,
            max_host_cpu_utilization: 0.85,
            pause_on_fullscreen: true,
            resume_cooldown_secs: 30,
        }
    }
}

/// Decision emitted by [`IdleMonitor::evaluate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum IdleDecision {
    Run,
    Pause { reason: String },
}

/// Stateful monitor applying hysteresis so workloads don't flap rapidly.
#[derive(Debug)]
pub struct IdleMonitor {
    policy: IdlePolicy,
    paused: bool,
    last_busy_at: Option<Instant>,
}

impl IdleMonitor {
    pub fn new(policy: IdlePolicy) -> Self {
        Self {
            policy,
            paused: false,
            last_busy_at: None,
        }
    }

    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// Evaluates the latest host activity snapshot at timestamp `now`.
    pub fn evaluate_at(&mut self, activity: &HostActivity, now: Instant) -> IdleDecision {
        let busy_reason = if activity.manual_pause {
            Some("manual user pause".to_string())
        } else if self.policy.pause_on_fullscreen && activity.fullscreen_active {
            Some("full-screen application active".to_string())
        } else if let Some(idle_secs) = activity.user_idle_secs
            && idle_secs < self.policy.min_user_idle_secs
        {
            Some(format!(
                "recent user input ({idle_secs}s < {}s)",
                self.policy.min_user_idle_secs
            ))
        } else if activity.cpu_utilization > self.policy.max_host_cpu_utilization {
            Some(format!(
                "high host CPU utilization ({:.0}% > {:.0}%)",
                activity.cpu_utilization * 100.0,
                self.policy.max_host_cpu_utilization * 100.0
            ))
        } else {
            None
        };

        if let Some(reason) = busy_reason {
            self.paused = true;
            self.last_busy_at = Some(now);
            return IdleDecision::Pause { reason };
        }

        if self.paused
            && let Some(last_busy) = self.last_busy_at
        {
            let cooldown = Duration::from_secs(self.policy.resume_cooldown_secs);
            if now.saturating_duration_since(last_busy) < cooldown {
                return IdleDecision::Pause {
                    reason: "waiting for idle cooldown".to_string(),
                };
            }
        }

        self.paused = false;
        self.last_busy_at = None;
        IdleDecision::Run
    }

    pub fn evaluate(&mut self, activity: &HostActivity) -> IdleDecision {
        self.evaluate_at(activity, Instant::now())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pauses_immediately_and_waits_for_cooldown_before_resuming() {
        let mut monitor = IdleMonitor::new(IdlePolicy {
            min_user_idle_secs: 30,
            max_host_cpu_utilization: 0.80,
            pause_on_fullscreen: true,
            resume_cooldown_secs: 15,
        });
        let t0 = Instant::now();

        let idle = HostActivity {
            user_idle_secs: Some(120),
            cpu_utilization: 0.15,
            fullscreen_active: false,
            manual_pause: false,
        };
        assert_eq!(monitor.evaluate_at(&idle, t0), IdleDecision::Run);

        let fullscreen = HostActivity {
            fullscreen_active: true,
            ..idle.clone()
        };
        assert!(matches!(
            monitor.evaluate_at(&fullscreen, t0 + Duration::from_secs(1)),
            IdleDecision::Pause { .. }
        ));

        // Still inside cooldown (only 5s after busy).
        assert!(matches!(
            monitor.evaluate_at(&idle, t0 + Duration::from_secs(6)),
            IdleDecision::Pause { .. }
        ));

        // After 15s cooldown elapsed -> resumes.
        assert_eq!(
            monitor.evaluate_at(&idle, t0 + Duration::from_secs(17)),
            IdleDecision::Run
        );
    }
}
