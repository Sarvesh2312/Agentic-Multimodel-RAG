"""Ask one question as a user and print the answer, citations and trace.

uv run python -m scripts.ask "How did Microsoft Cloud revenue change from FY24 to FY25?"
uv run python -m scripts.ask "..." --user fiona --baseline --json out.json
"""

import argparse
import json
import sys
from pathlib import Path

from app.agent.graph import AgentResult
from app.agent.service import build


def show(result: AgentResult) -> None:
    print(f"\n[{result.mode}] {result.status.upper()}\n")
    print(result.answer)
    if result.missing:
        print(f"\nNot covered: {result.missing}")
    for warning in result.warnings:
        print(f"Warning: {warning}")
    print("\nSources:")
    for item in result.cited:
        print(f"  {item.id}  {item.label()}")
    dropped = [c for c in result.claims if not c.kept]
    if dropped:
        print("\nDropped claims:")
        for c in dropped:
            print(f"  - {c.text}  ({', '.join(c.errors) or c.verdict})")
    print("\nTrace:")
    for step in result.trace.steps:
        calls = ", ".join(
            f"{c.purpose}: {c.target or 'failed'}{' (cached)' if c.cached else ''}"
            f" {c.input_tokens}+{c.output_tokens} tok"
            for c in step.llm
        )
        print(f"  {step.name:24} {step.latency_ms:>7} ms  {calls}")
    totals = result.trace.totals()
    print(
        f"  total {totals['latency_ms']} ms, {totals['llm_calls']} LLM calls, "
        f"{totals['input_tokens']}+{totals['output_tokens']} tokens, ${totals['cost_usd']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--user", default="admin")
    parser.add_argument("--baseline", action="store_true", help="also run plain RAG")
    parser.add_argument("--json", type=Path, help="write the full results here")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    services = build()
    user_id = services.user_id(args.user)
    results = [services.agent.run(args.question, user_id)]
    if args.baseline:
        results.append(services.baseline.run(args.question, user_id))
    for result in results:
        show(result)
    if args.json:
        args.json.write_text(
            json.dumps([r.to_dict() for r in results], indent=2, default=str), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
