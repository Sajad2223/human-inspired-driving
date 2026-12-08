"""Readable inspection and export helper for Drive Like a Human SQLite runs.

This script targets the ``highwayv0.db`` files produced by ``HELLM.py`` and
presents their contents in a human-friendly way. It can also export each table
into CSV files for offline inspection.
"""

import argparse
import csv
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


def list_tables(conn: sqlite3.Connection) -> List[str]:
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
    return [row[0] for row in cur.fetchall()]


def describe_table(conn: sqlite3.Connection, table: str) -> List[Tuple[str, str, int]]:
    cur = conn.cursor()
    cur.execute(f"PRAGMA table_info({table});")
    return [(row[1], row[2], row[5]) for row in cur.fetchall()]


def fetch_rows(
    conn: sqlite3.Connection, table: str, where_clause: str = "", params: Sequence[Any] = ()
) -> List[Tuple]:
    cur = conn.cursor()
    query = f"SELECT * FROM {table}"
    if where_clause:
        query += " " + where_clause
    cur.execute(query, params)
    return cur.fetchall()


def render_table(headers: Sequence[str], rows: Iterable[Sequence[Any]], max_width: int = 32) -> str:
    def shorten(val: Any) -> str:
        text = "" if val is None else str(val)
        if len(text) > max_width:
            return text[: max_width - 1] + "…"
        return text

    data = [[shorten(item) for item in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in data:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    header_line = " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    separator = "-+-".join("-" * widths[i] for i in range(len(headers)))
    body = [" | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) for row in data]
    return "\n".join([header_line, separator] + body)


def summarize(conn: sqlite3.Connection) -> Dict[str, Any]:
    cur = conn.cursor()
    summary: Dict[str, Any] = {}

    cur.execute("SELECT COUNT(*) FROM decisionINFO;")
    summary["frames"] = cur.fetchone()[0]

    cur.execute(
        "SELECT MIN(comfortScore), MAX(comfortScore), AVG(comfortScore) FROM decisionINFO;"
    )
    summary["comfort"] = cur.fetchone()

    cur.execute(
        "SELECT COUNT(*) FROM vehINFO WHERE id='ego' AND time_to_collision IS NOT NULL AND time_to_collision < 3.0;"
    )
    summary["ttc_under_3s"] = cur.fetchone()[0]

    cur.execute(
        "SELECT COUNT(*) FROM vehINFO WHERE id='ego' AND lead_gap IS NOT NULL AND lead_gap < 5.0;"
    )
    summary["gaps_under_5m"] = cur.fetchone()[0]

    cur.execute("SELECT AVG(speed), MAX(speed) FROM vehINFO WHERE id='ego';")
    summary["ego_speed"] = cur.fetchone()

    return summary


def export_table(conn: sqlite3.Connection, table: str, dest_dir: str) -> str:
    rows = fetch_rows(conn, table)
    cur = conn.cursor()
    cur.execute(f"PRAGMA table_info({table});")
    headers = [row[1] for row in cur.fetchall()]

    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, f"{table}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    return path


def show_tables(conn: sqlite3.Connection, frame_start: int, frame_count: int) -> str:
    sections: List[str] = []

    tables = list_tables(conn)
    sections.append("Found tables: " + ", ".join(tables))

    for table in tables:
        schema = describe_table(conn, table)
        schema_lines = [f"  - {name} ({col_type}){' [PK]' if pk else ''}" for name, col_type, pk in schema]
        sections.append("Schema for " + table + "\n" + "\n".join(schema_lines))

        cur = conn.cursor()
        cur.execute(f"PRAGMA table_info({table});")
        headers = [row[1] for row in cur.fetchall()]

        if frame_count <= 0:
            where_clause = ""
            params: Tuple[Any, ...] = ()
        else:
            if "frame" in headers:
                order_by = "frame, id" if "id" in headers else "frame"
                where_clause = f"WHERE frame BETWEEN ? AND ? ORDER BY {order_by}"
                params = (frame_start, frame_start + frame_count - 1)
            else:
                where_clause = ""
                params = ()

        rows = fetch_rows(conn, table, where_clause, params)
        preview_rows = rows if frame_count <= 0 else rows[: max(len(rows), 1)]
        sections.append(
            f"Sample rows from {table} (frame {frame_start} -> {frame_start + frame_count - 1 if frame_count else 'all'}):"
        )
        sections.append(render_table(headers, preview_rows) if preview_rows else "  (no rows)")

    return "\n\n".join(sections)


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    default_db = base_dir / "results-db" / "highwayv0.db"

    parser = argparse.ArgumentParser(
        description="Inspect and export Drive Like a Human SQLite logs (e.g., highwayv0.db).",
    )
    parser.add_argument(
        "db_path",
        nargs="?",
        default=str(default_db),
        help="Path to the SQLite database file (default: results-db/highwayv0.db)",
    )
    parser.add_argument(
        "--frame-start",
        type=int,
        default=0,
        help="First frame to include when showing sample rows (default: 0)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=5,
        help="How many frames to include from frame-start for previews; set to 0 to show all rows",
    )
    parser.add_argument(
        "--export-csv",
        type=str,
        default=None,
        help="Optional directory to export each table as CSV files",
    )

    args = parser.parse_args()

    db_path = Path(args.db_path)
    if not db_path.is_absolute():
        db_path = base_dir / db_path

    if not db_path.exists():
        raise SystemExit(
            f"Database not found at {db_path}. Ensure a run has created it or provide a path."
        )

    conn = sqlite3.connect(str(db_path))

    summary = summarize(conn)
    comfort = summary.get("comfort", (0, 0, 0))
    print(
        "\n".join(
            [
                "Run overview:",
                f"  Frames: {summary.get('frames', 0)}",
                "  Comfort score (0-1): min={:.2f}, max={:.2f}, avg={:.2f}".format(
                    comfort[0] or 0, comfort[1] or 0, comfort[2] or 0
                ),
                f"  Ego TTC <3s events: {summary.get('ttc_under_3s', 0)}",
                f"  Ego gaps <5m events: {summary.get('gaps_under_5m', 0)}",
                "  Ego speed: avg={:.2f} m/s, max={:.2f} m/s".format(
                    summary.get("ego_speed", (0, 0))[0] or 0,
                    summary.get("ego_speed", (0, 0))[1] or 0,
                ),
                "",
            ]
        )
    )

    print(show_tables(conn, args.frame_start, args.frames))

    if args.export_csv:
        paths = [export_table(conn, table, args.export_csv) for table in list_tables(conn)]
        print("\nExported CSV files:")
        for path in paths:
            print(f"  - {path}")

    conn.close()


if __name__ == "__main__":
    main()
