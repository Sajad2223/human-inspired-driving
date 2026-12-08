"""Utilities to summarize logged closed-loop runs stored in SQLite databases."""

import sqlite3
from pathlib import Path
from typing import Dict, Any


def summarize_database(db_path: str) -> Dict[str, Any]:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    summary: Dict[str, Any] = {}

    # frames recorded
    cur.execute("SELECT COUNT(*) FROM decisionINFO")
    summary["frames"] = cur.fetchone()[0]

    # comfort score statistics
    cur.execute("SELECT MIN(comfortScore), MAX(comfortScore), AVG(comfortScore) FROM decisionINFO")
    min_c, max_c, avg_c = cur.fetchone()
    summary["comfort_score"] = {
        "min": min_c,
        "max": max_c,
        "avg": avg_c,
    }

    # headway risk counts for ego vehicle
    cur.execute(
        """
        SELECT COUNT(*) FROM vehINFO
        WHERE id='ego' AND time_to_collision IS NOT NULL AND time_to_collision < 3.0;
        """
    )
    summary["ttc_under_3s"] = cur.fetchone()[0]

    cur.execute(
        """
        SELECT COUNT(*) FROM vehINFO
        WHERE id='ego' AND lead_gap IS NOT NULL AND lead_gap < 5.0;
        """
    )
    summary["gaps_under_5m"] = cur.fetchone()[0]

    cur.execute(
        """
        SELECT AVG(speed), MAX(speed) FROM vehINFO WHERE id='ego';
        """
    )
    avg_speed, max_speed = cur.fetchone()
    summary["ego_speed"] = {"avg": avg_speed, "max": max_speed}

    conn.close()
    return summary


def pretty_print(summary: Dict[str, Any]) -> str:
    lines = ["Run summary:"]
    lines.append(f"Frames: {summary.get('frames', 0)}")
    comfort = summary.get("comfort_score", {})
    lines.append(
        "Comfort score (0-1): min={:.2f}, max={:.2f}, avg={:.2f}".format(
            comfort.get("min", 0) or 0,
            comfort.get("max", 0) or 0,
            comfort.get("avg", 0) or 0,
        )
    )
    lines.append(f"Ego TTC <3s events: {summary.get('ttc_under_3s', 0)}")
    lines.append(f"Ego gaps <5m events: {summary.get('gaps_under_5m', 0)}")
    ego_speed = summary.get("ego_speed", {})
    lines.append(
        "Ego speed: avg={:.2f} m/s, max={:.2f} m/s".format(
            ego_speed.get("avg", 0) or 0,
            ego_speed.get("max", 0) or 0,
        )
    )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    base_dir = Path(__file__).resolve().parent.parent
    default_db = base_dir / "results-db" / "highwayv0.db"

    parser = argparse.ArgumentParser(description="Summarize Drive Like a Human run logs")
    parser.add_argument(
        "db_path",
        nargs="?",
        default=str(default_db),
        help=(
            "Path to the SQLite database created by HELLM.py (default: results-db/highwayv0.db)"
        ),
    )
    args = parser.parse_args()

    db_path = Path(args.db_path)
    if not db_path.is_absolute():
        db_path = base_dir / db_path

    if not db_path.exists():
        raise SystemExit(f"Database not found at {db_path}. Ensure a run has created it or provide a path.")

    summary = summarize_database(str(db_path))
    print(pretty_print(summary))
