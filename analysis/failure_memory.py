"""Inspect failure memory bank cases."""

import argparse
import json
import sqlite3
from pathlib import Path
from typing import List, Dict, Any


def load_cases(db_path: Path, limit: int) -> List[Dict[str, Any]]:
    if not db_path.exists():
        raise FileNotFoundError(f"Failure memory database not found at {db_path}")

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT failure_id, run_name, scenario_type, label, summary, created_at, reason, lesson FROM cases"
            " ORDER BY failure_id DESC LIMIT ?;",
            (limit,),
        )
        rows = cur.fetchall()
    finally:
        conn.close()

    return [
        {
            "failure_id": r[0],
            "run_name": r[1],
            "scenario_type": r[2],
            "label": r[3],
            "summary": r[4],
            "created_at": r[5],
            "reason": r[6],
            "lesson": r[7],
        }
        for r in rows
    ]


def load_case_detail(db_path: Path, failure_id: int) -> Dict[str, Any]:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT failure_id, run_name, scenario_type, scenario_params, features, summary,"
            " prompt, response, outcome, label, seed, created_at, reason, lesson"
            " FROM cases WHERE failure_id = ?;",
            (failure_id,),
        )
        row = cur.fetchone()
    finally:
        conn.close()

    if not row:
        raise ValueError(f"No failure case found with id {failure_id}")

    keys = [
        "failure_id",
        "run_name",
        "scenario_type",
        "scenario_params",
        "features",
        "summary",
        "prompt",
        "response",
        "outcome",
        "label",
        "seed",
        "created_at",
        "reason",
        "lesson",
    ]
    record = dict(zip(keys, row))
    for json_field in ("scenario_params", "features", "outcome"):
        if record.get(json_field):
            try:
                record[json_field] = json.loads(record[json_field])
            except Exception:
                pass
    return record


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    default_db = base_dir / "results-db" / "failure_memory.db"

    parser = argparse.ArgumentParser(description="Inspect failure memory bank entries")
    parser.add_argument(
        "db_path",
        nargs="?",
        default=str(default_db),
        help="Path to failure_memory.db (default: results-db/failure_memory.db)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of recent cases to show in the summary table",
    )
    parser.add_argument(
        "--detail",
        type=int,
        help="Failure ID to show in detail (prints JSON)",
    )
    args = parser.parse_args()

    db_path = Path(args.db_path)
    if not db_path.is_absolute():
        db_path = base_dir / db_path

    try:
        cases = load_cases(db_path, args.limit)
    except Exception as exc:
        raise SystemExit(f"Unable to read failure memory bank: {exc}")

    if not cases:
        print("No failure cases recorded yet.")
    else:
        print("Recent failure/near-miss cases:")
        for case in cases:
            print(
                f"  #{case['failure_id']} | run={case['run_name']} | scenario={case['scenario_type']} "
                f"| label={case['label']} | summary={case['summary']} | at {case['created_at']}"
            )
            if case.get("reason"):
                print(f"    Failure reason: {case['reason']}")
            if case.get("lesson"):
                print(f"    Lesson: {case['lesson']}")

    if args.detail is not None:
        try:
            detail = load_case_detail(db_path, args.detail)
        except Exception as exc:
            raise SystemExit(f"Unable to load detail: {exc}")
        print("\nDetail:")
        print(json.dumps(detail, indent=2))


if __name__ == "__main__":
    main()
