"""CI gate: fail if an evaluation run falls below the recorded minimum metrics.

Usage: python scripts/check_thresholds.py build/ci-hybrid.json eval/ci_thresholds.json

The thresholds are regression guards measured on the committed CI fixture. They are not
quality claims about the full corpus.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(run_path: str, thresholds_path: str) -> int:
    agg = json.loads(Path(run_path).read_text())["aggregate"]
    minimums = json.loads(Path(thresholds_path).read_text())["minimum"]
    failures = []
    for metric, floor in minimums.items():
        value = agg.get(metric)
        ok = value is not None and value >= floor
        print(f"{'ok' if ok else 'FAIL':4} {metric:24} value={value} floor={floor}")
        if not ok:
            failures.append(metric)
    if failures:
        print(f"threshold check failed: {', '.join(failures)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
