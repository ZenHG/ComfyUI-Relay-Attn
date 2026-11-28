# -*- coding: utf-8 -*-
"""Summarize nvidia-smi CSV samples collected during a ComfyUI run."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    rows = []
    for line in args.log.read_text(encoding="utf-8").splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) != 7:
            continue
        try:
            rows.append([float(value) for value in values])
        except ValueError:
            continue
    if not rows:
        raise SystemExit("no samples")
    data = np.asarray(rows)
    active = data[(data[:, 0] >= 10) | (data[:, 2] >= 50)]
    for label, subset in (("all", data), ("active", active)):
        if not len(subset):
            continue
        print(
            f"{label}: samples={len(subset)} "
            f"util_med={np.median(subset[:, 0]):.1f}% "
            f"util_p90={np.percentile(subset[:, 0], 90):.1f}% "
            f"power_med={np.median(subset[:, 2]):.1f}W "
            f"power_p90={np.percentile(subset[:, 2], 90):.1f}W "
            f"power_max={subset[:, 2].max():.1f}W "
            f"sm_med={np.median(subset[:, 4]):.0f}MHz "
            f"mem_med={np.median(subset[:, 5]):.0f}MHz"
        )
    print(f"util>=90: {(data[:, 0] >= 90).mean() * 100:.1f}%")
    print(f"power>=200W: {(data[:, 2] >= 200).mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
