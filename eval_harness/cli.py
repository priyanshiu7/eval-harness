"""
CLI entry point.

Usage:
    python -m eval_harness.cli --dataset data/sample_dataset.json --provider mock
    python -m eval_harness.cli --dataset data/sample_dataset.json --provider anthropic --model claude-sonnet-4-6
"""

from __future__ import annotations
import argparse
import sys

from .providers import get_provider
from .dataset import load_dataset
from .runner import run_eval
from .report import print_console_report, save_json_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an eval suite against a model provider.")
    parser.add_argument("--dataset", required=True, help="Path to JSON dataset of test cases.")
    parser.add_argument("--provider", default="mock", choices=["mock", "anthropic", "openai"],
                         help="Which model provider to test.")
    parser.add_argument("--model", default=None, help="Model name override (provider-specific).")
    parser.add_argument("--output", default="results/report.json", help="Where to write the JSON report.")
    args = parser.parse_args()

    provider_kwargs = {}
    if args.model:
        provider_kwargs["model"] = args.model

    try:
        provider = get_provider(args.provider, **provider_kwargs)
        dataset = load_dataset(args.dataset)
    except (ValueError, FileNotFoundError, ImportError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    run = run_eval(provider, dataset)
    print_console_report(run)
    save_json_report(run, args.output)

    # Non-zero exit code on any failures -- useful for CI pipelines.
    return 0 if run.pass_rate == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
