"""Run Day 22 lab steps."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent

STEPS = {
    "1": "01_langsmith_rag_pipeline.py",
    "2": "02_prompt_hub_ab_routing.py",
    "3": "03_ragas_evaluation.py",
    "4": "04_guardrails_validator.py",
}


def run_script(script_name: str) -> None:
    print("\n" + "=" * 70)
    print(f"Running {script_name}")
    print("=" * 70)
    subprocess.run([sys.executable, str(ROOT / script_name)], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=STEPS.keys(), help="Run one step only")
    args = parser.parse_args()

    selected = [args.step] if args.step else ["1", "2", "3", "4"]
    for step in selected:
        run_script(STEPS[step])


if __name__ == "__main__":
    main()

