"""Convert simulator CSV exports to JSONL without selecting scenarios."""
import argparse
import ast
import json
from pathlib import Path

COLS_TO_CONVERT = [
    "Conversation", "Judge Decisions", "Solutions", "Rewards",
    "Initial Attempts", "Initial Rewards", "Conversation from student perspective",
    "pedagogical_reward",
]


def _ensure_parsed(value):
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    return value


def leakage_per_row(row):
    decisions = _ensure_parsed(row.get("Judge Decisions"))
    if not decisions or not isinstance(decisions, dict) or "does_not_leak_answer" not in decisions:
        return None
    votes = decisions["does_not_leak_answer"]
    if not votes:
        return None
    return sum(vote.get("decision") == "REJECT" for vote in votes) / len(votes)


def solve_rate_per_row(row):
    rewards = _ensure_parsed(row.get("Rewards"))
    initial = _ensure_parsed(row.get("Initial Rewards"))
    if isinstance(rewards, list) and rewards and isinstance(initial, list) and initial:
        return sum(rewards) / len(rewards) - sum(initial) / len(initial)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/outputs"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/json"))
    args = parser.parse_args()
    paths = sorted(args.input_dir.rglob("*.csv"))
    if not paths:
        parser.error(f"CSV 입력이 없습니다: {args.input_dir}")
    import pandas as pd

    for path in paths:
        frame = pd.read_csv(path)
        for column in COLS_TO_CONVERT:
            if column in frame:
                frame[column] = frame[column].apply(_ensure_parsed)
        output = args.output_dir / path.relative_to(args.input_dir).with_suffix(".jsonl")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as stream:
            for record in frame.to_dict(orient="records"):
                record["Leakage"] = leakage_per_row(record)
                record["Solve_rate"] = solve_rate_per_row(record)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
