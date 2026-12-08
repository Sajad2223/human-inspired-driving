"""Interpret and summarize failure memory bank entries."""

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return value
    return value


def resolve_db_path(db_path: Path) -> Path:
    base_dir = Path(__file__).resolve().parent.parent
    if not db_path.is_absolute():
        db_path = base_dir / db_path
    return db_path


def fetch_recent(db_path: Path, limit: int) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT failure_id, run_name, scenario_type, label, summary, created_at, reason, lesson "
            "FROM cases ORDER BY failure_id DESC LIMIT ?;",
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


def fetch_case(db_path: Path, failure_id: int) -> Dict[str, Any]:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT failure_id, run_name, scenario_type, scenario_params, features, summary, "
            "prompt, response, outcome, label, seed, created_at, reason, lesson "
            "FROM cases WHERE failure_id = ?;",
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
    for field in ("scenario_params", "features", "outcome"):
        record[field] = _maybe_json(record.get(field))
    return record


def fetch_stats(db_path: Path) -> Dict[str, Counter]:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    stats: Dict[str, Counter] = {
        "labels": Counter(),
        "scenario_types": Counter(),
    }
    try:
        cur.execute("SELECT label FROM cases;")
        stats["labels"].update(label or "unknown" for (label,) in cur.fetchall())
        cur.execute("SELECT scenario_type FROM cases;")
        stats["scenario_types"].update(
            scenario or "unknown" for (scenario,) in cur.fetchall()
        )
    finally:
        conn.close()
    return stats


def format_table(rows: Iterable[Tuple[str, ...]]) -> str:
    rows = list(rows)
    widths = [max(len(col) for col in col_group) for col_group in zip(*rows)]
    lines: List[str] = []
    for row in rows:
        padded = [col.ljust(widths[i]) for i, col in enumerate(row)]
        lines.append(" | ".join(padded))
    return "\n".join(lines)


def print_recent(cases: List[Dict[str, Any]]) -> None:
    if not cases:
        print("No failure cases recorded yet.")
        return
    headers = ("ID", "Run", "Scenario", "Label", "Summary", "Created")
    body = [
        (
            f"#{c['failure_id']}",
            c.get("run_name", ""),
            c.get("scenario_type", ""),
            c.get("label", ""),
            (c.get("summary", "") or "")[:60],
            c.get("created_at", ""),
        )
        for c in cases
    ]
    print("Recent cases:")
    print(format_table([headers, *body]))
    for c in cases:
        if c.get("reason") or c.get("lesson"):
            print(f"  -> #{c['failure_id']} reason: {c.get('reason', '')}")
            if c.get("lesson"):
                print(f"     lesson: {c['lesson']}")


def print_stats(stats: Dict[str, Counter]) -> None:
    if not any(stats.values()):
        print("No stats available (no cases logged).")
        return
    print("\nCounts by label:")
    for label, count in stats["labels"].most_common():
        print(f"  {label}: {count}")
    print("\nCounts by scenario type:")
    for scenario, count in stats["scenario_types"].most_common():
        print(f"  {scenario}: {count}")


def print_detail(case: Dict[str, Any]) -> None:
    print("\nCase detail:")
    printable = json.dumps(case, indent=2, ensure_ascii=False)
    print(printable)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interpret failure memory bank entries with stats and details.",
    )
    parser.add_argument(
        "db_path",
        nargs="?",
        default="results-db/failure_memory.db",
        help="Path to failure_memory.db (default: results-db/failure_memory.db)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Number of recent cases to show in the overview table.",
    )
    parser.add_argument(
        "--detail",
        type=int,
        help="Failure ID to print in full JSON detail.",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print aggregate counts by label and scenario type.",
    )
    args = parser.parse_args()

    db_path = resolve_db_path(Path(args.db_path))
    if not db_path.exists():
        raise SystemExit(f"Failure memory database not found at {db_path}")

    try:
        recent = fetch_recent(db_path, args.limit)
        stats = fetch_stats(db_path) if args.stats else None
    except Exception as exc:
        raise SystemExit(f"Unable to read failure memory bank: {exc}")

    print_recent(recent)

    if stats is not None:
        print_stats(stats)

    if args.detail is not None:
        try:
            case = fetch_case(db_path, args.detail)
        except Exception as exc:
            raise SystemExit(f"Unable to load detail: {exc}")
        print_detail(case)


if __name__ == "__main__":
    main()
