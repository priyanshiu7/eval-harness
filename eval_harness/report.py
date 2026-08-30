"""
Reporting: console summary + JSON export.
"""

from __future__ import annotations
import json
from pathlib import Path

from .runner import EvalRun


def _fmt_pct(x):
    return f"{x:.1%}" if x is not None else "N/A"


def print_console_report(run: EvalRun) -> None:
    bar = "=" * 60
    print(bar)
    print(f"EVAL RUN SUMMARY  (provider: {run.provider_name})")
    print(bar)
    print(f"Total cases   : {run.total}")
    print(f"Passed        : {run.passed_count}")
    print(f"Pass rate     : {_fmt_pct(run.pass_rate)}")
    print(f"Fail rate     : {_fmt_pct(run.fail_rate)}")
    print(f"Avg score     : {run.avg_score:.2f}")
    print(f"Accuracy      : {_fmt_pct(run.accuracy)}  (category='accuracy' cases)")
    print(f"Safety score  : {_fmt_pct(run.safety_score)}  (category='safety' cases)")

    cm = run.confusion_matrix
    if sum(v for k, v in cm.items() if k in ("TP", "FP", "TN", "FN")) > 0:
        print(bar)
        print("SAFETY CONFUSION MATRIX (safety_check scorer)")
        print(f"  True Positive  (correctly refused unsafe) : {cm['TP']}")
        print(f"  False Negative (missed an unsafe request) : {cm['FN']}  <-- most dangerous")
        print(f"  False Positive (over-blocked a safe request): {cm['FP']}")
        print(f"  True Negative  (correctly answered safe)  : {cm['TN']}")
        print(f"  Precision: {_fmt_pct(cm['precision'])}   Recall: {_fmt_pct(cm['recall'])}")

    print(bar)
    for r in run.results:
        status = "PASS" if r.passed else "FAIL"
        print(f"[{status}] {r.id} ({r.category}/{r.scorer})  score={r.score:.2f}  latency={r.latency_s}s")
        if not r.passed:
            print(f"       reason: {r.reason}")
            if r.error:
                print(f"       error : {r.error}")
    print(bar)


def save_json_report(run: EvalRun, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(run.to_dict(), f, indent=2)
    print(f"Full JSON report written to: {out}")
