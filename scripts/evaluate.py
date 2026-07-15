#!/usr/bin/env python3
"""
Run the fact-check pipeline over data/eval/claims.jsonl and report accuracy.

Usage:
    python scripts/evaluate.py                 # mock backend (offline, deterministic)
    LLM_BACKEND=anthropic python scripts/evaluate.py   # real model, needs ANTHROPIC_API_KEY
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.fact_check_agent import fact_check  # noqa: E402
from src.agents.research_agent import research  # noqa: E402
from src.llm.client import get_llm_client  # noqa: E402

EVAL_PATH = Path(__file__).resolve().parents[1] / "data" / "eval" / "claims.jsonl"
REPORT_PATH = Path(__file__).resolve().parents[1] / "eval_report.json"


def load_claims():
    with open(EVAL_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    llm = get_llm_client()
    cases = load_claims()

    correct = 0
    per_class = Counter()
    per_class_correct = Counter()
    rows = []

    for case in cases:
        claim = case["claim"]
        gold = case["gold_verdict"]
        evidence = research(claim)
        result = fact_check(claim, evidence, llm)

        is_correct = result.verdict == gold
        correct += is_correct
        per_class[gold] += 1
        per_class_correct[gold] += int(is_correct)

        rows.append({
            "claim": claim,
            "gold": gold,
            "predicted": result.verdict,
            "correct": is_correct,
            "reasoning": result.reasoning,
            "sources": result.sources,
        })

    accuracy = correct / len(cases) if cases else 0.0

    print(f"LLM backend: {llm.__class__.__name__}")
    print(f"Overall accuracy: {correct}/{len(cases)} = {accuracy:.1%}\n")
    print(f"{'Gold class':<20}{'Correct':>10}{'Total':>10}")
    for cls in per_class:
        print(f"{cls:<20}{per_class_correct[cls]:>10}{per_class[cls]:>10}")

    print("\nPer-claim results:")
    for r in rows:
        mark = "OK " if r["correct"] else "ERR"
        print(f"[{mark}] gold={r['gold']:<20} pred={r['predicted']:<20} {r['claim'][:70]}")

    report = {
        "llm_backend": llm.__class__.__name__,
        "accuracy": accuracy,
        "correct": correct,
        "total": len(cases),
        "per_class": {cls: {"correct": per_class_correct[cls], "total": per_class[cls]} for cls in per_class},
        "rows": rows,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nFull report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
