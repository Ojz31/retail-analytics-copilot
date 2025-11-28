# run_agent_hybrid.py
"""
Simple runner for the RetailCopilot Hybrid Agent.
This version does NOT require command-line parameters.
Just run:

    python run_agent_hybrid.py

It will read:
    sample_questions_hybrid_eval.jsonl
and write:
    outputs_hybrid.jsonl
"""

import json
from agent.graph_hybrid import run_batch

INPUT_FILE = "sample_questions_hybrid_eval.jsonl"
OUTPUT_FILE = "outputs_hybrid.jsonl"
TRACE_FILE = "trace.log"


def main():
    print(f"Running batch from {INPUT_FILE} ...")
    run_batch(
        batch_path=INPUT_FILE,
        out_path=OUTPUT_FILE,
        docs_dir="docs",
        db_path="data/northwind.sqlite",
        trace_log=TRACE_FILE,
    )
    print(f"\nDONE! Results saved to {OUTPUT_FILE}")
    print(f"Trace log saved to {TRACE_FILE}")


if __name__ == "__main__":
    main()
