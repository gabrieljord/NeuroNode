#!/usr/bin/env python3
"""NeuroNode benchmark & baseline comparison report generator.

Compares a measured or modeled NeuroNode volunteer mesh run against:
  (a) a single multi-GPU zero-network local host, and
  (b) a centralized DDP/FSDP cloud cluster.

Metrics reported:
  - Effective samples processed per watt-hour (samples/Wh)
  - Cloud-cost equivalent ($ per 1M samples)
  - Step-time variance (sigma_step in ms)
  - Zero-copy UDS handoff latency (us)
  - GPU busy ratio (> 85% target vs stream sync wait)
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass


@dataclass
class RunProfile:
    name: str
    samples_per_sec: float
    power_watts: float
    hourly_cloud_cost_usd: float
    step_times_ms: list[float]
    uds_handoff_us: float
    gpu_busy_ratio: float

    def summarize(self) -> dict:
        n = len(self.step_times_ms)
        mean_ms = sum(self.step_times_ms) / n if n else 0.0
        var_ms = (
            sum((t - mean_ms) ** 2 for t in self.step_times_ms) / n if n else 0.0
        )
        sigma_ms = math.sqrt(var_ms)
        samples_per_wh = (self.samples_per_sec * 3600.0) / max(self.power_watts, 1e-6)
        cost_per_million = (
            (self.hourly_cloud_cost_usd / max(self.samples_per_sec * 3600.0, 1e-6)) * 1_000_000.0
        )
        return {
            "name": self.name,
            "samples_per_sec": round(self.samples_per_sec, 2),
            "samples_per_wh": round(samples_per_wh, 2),
            "cloud_cost_per_1m_samples_usd": round(cost_per_million, 4),
            "step_time_ms_mean": round(mean_ms, 2),
            "sigma_step_ms": round(sigma_ms, 2),
            "uds_handoff_us": round(self.uds_handoff_us, 1),
            "gpu_busy_pct": round(self.gpu_busy_ratio * 100.0, 1),
            "meets_gpu_target": self.gpu_busy_ratio >= 0.85,
            **({"raw_power_watts": asdict(self)["power_watts"]}),
        }


def default_profiles() -> list[RunProfile]:
    return [
        RunProfile(
            name="single_multigpu_local",
            samples_per_sec=180.0,
            power_watts=1200.0,
            hourly_cloud_cost_usd=0.0,
            step_times_ms=[495.0, 498.0, 501.0, 496.0, 500.0],
            uds_handoff_us=0.0,
            gpu_busy_ratio=0.94,
        ),
        RunProfile(
            name="centralized_ddp_fsdp",
            samples_per_sec=640.0,
            power_watts=4800.0,
            hourly_cloud_cost_usd=24.0,
            step_times_ms=[510.0, 522.0, 508.0, 515.0, 519.0],
            uds_handoff_us=0.0,
            gpu_busy_ratio=0.89,
        ),
        RunProfile(
            name="neuronode_p2p_mesh",
            samples_per_sec=520.0,
            power_watts=3100.0,
            hourly_cloud_cost_usd=0.0,
            step_times_ms=[540.0, 590.0, 555.0, 620.0, 560.0],
            uds_handoff_us=42.0,
            gpu_busy_ratio=0.87,
        ),
    ]


def render_markdown(rows: list[dict]) -> str:
    header = (
        "| Profile | Samples/s | Samples/Wh | Cost/1M ($) | Mean Step (ms) | "
        "sigma_step (ms) | UDS Handoff (us) | GPU Busy (%) | >=85% Target |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['samples_per_sec']} | {r['samples_per_wh']} | "
            f"{r['cloud_cost_per_1m_samples_usd']} | {r['step_time_ms_mean']} | "
            f"{r['sigma_step_ms']} | {r['uds_handoff_us']} | {r['gpu_busy_pct']} | "
            f"{'PASS' if r['meets_gpu_target'] else 'FAIL'} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroNode benchmark comparison reporter")
    parser.add_argument("--input-json", help="Optional JSON file overriding default RunProfiles")
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    args = parser.parse_args()

    if args.input_json:
        with open(args.input_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
        profiles = [RunProfile(**entry) for entry in raw]
    else:
        profiles = default_profiles()

    rows = [p.summarize() for p in profiles]
    if args.format == "json":
        print(json.dumps(rows, indent=2))
    else:
        print(render_markdown(rows))


if __name__ == "__main__":
    main()
