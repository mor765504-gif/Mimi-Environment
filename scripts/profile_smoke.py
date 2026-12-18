#!/usr/bin/env python3
"""Exercise ``torch.profiler`` and export a Chrome/Perfetto trace.

This is a smoke test for the profiling stack. It uses CPU activities when no
GPU is visible and CPU+GPU activities otherwise, so it is safe to run on a
CPU-only machine as well as in the Mimi-Environment images.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("mimi-profile.json"),
        help="Chrome trace output path (default: ./mimi-profile.json).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=5,
        help="Number of profiled iterations (default: 5).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        import torch
        import torch.profiler
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: cannot import torch: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0") if use_cuda else torch.device("cpu")
    activities = [torch.profiler.ProfilerActivity.CPU]
    if use_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    torch.manual_seed(0)
    left = torch.randn(1024, 1024, device=device, dtype=torch.float32)
    right = torch.randn(1024, 1024, device=device, dtype=torch.float32)

    def step() -> None:
        hidden = torch.nn.functional.gelu(left @ right)
        (hidden * hidden).sum()
        if use_cuda:
            torch.cuda.synchronize()

    for _ in range(2):
        step()

    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as profile:
        for _ in range(args.steps):
            step()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    profile.export_chrome_trace(str(args.output))

    averages = profile.key_averages()
    if use_cuda and averages and hasattr(averages[0], "self_device_time_total"):
        sort_key = "self_device_time_total"
    else:
        sort_key = "self_cpu_time_total"
    print(
        f"Profiled {args.steps} step(s) on {device}"
        f" (activities: {', '.join(activity.name for activity in activities)})"
    )
    print(averages.table(sort_by=sort_key, row_limit=12))
    print(f"Chrome/Perfetto trace written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
