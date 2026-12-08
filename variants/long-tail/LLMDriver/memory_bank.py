"""Failure memory bank and episode logging utilities."""
from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class EpisodeLogger:
    """Collect per-episode traces and persist them for analysis."""

    log_dir: str = "results-db/episodes"
    scenario_metadata: Dict[str, Any] = field(default_factory=dict)
    steps: List[Dict[str, Any]] = field(default_factory=list)

    def start_episode(self, scenario_metadata: Dict[str, Any]) -> None:
        self.scenario_metadata = scenario_metadata
        self.steps = []
        os.makedirs(self.log_dir, exist_ok=True)

    def log_step(
        self,
        frame: int,
        observation: Any,
        action: Dict[str, Any],
        reasoning: Optional[str],
        reflection: Optional[str],
        safety_applied: bool,
    ) -> None:
        self.steps.append(
            {
                "frame": frame,
                "observation": observation,
                "action": action,
                "reasoning": reasoning,
                "reflection": reflection,
                "safety_applied": safety_applied,
            }
        )

    def finalize(self, success: bool, failure_type: Optional[str], metrics: Dict[str, Any]) -> str:
        episode = {
            "scenario": self.scenario_metadata,
            "success": success,
            "failure_type": failure_type,
            "metrics": metrics,
            "steps": self.steps,
            "timestamp": datetime.utcnow().isoformat(),
        }
        run_id = (
            f"{self.scenario_metadata.get('scenario_type', 'unknown')}"
            f"_{self.scenario_metadata.get('seed', 'na')}"
            f"_{datetime.utcnow().strftime('%Y%m%dT%H%M%S')}"
        )
        path = os.path.join(self.log_dir, f"{run_id}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(episode, f, indent=2)
        return path


class FailureMemoryBank:
    """Store and retrieve notable failures for prompt augmentation."""

    def __init__(self, db_path: str = "results-db/failures.db") -> None:
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self._init_schema()

    def _init_schema(self) -> None:
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(
            """CREATE TABLE IF NOT EXISTS cases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scenario_type TEXT,
            summary TEXT,
            failure_type TEXT,
            prompt TEXT,
            response TEXT,
            features TEXT,
            timestamp TEXT
            );"""
        )
        conn.commit()
        conn.close()

    def add_failure(
        self,
        scenario_type: str,
        summary: str,
        failure_type: str,
        prompt: str,
        response: str,
        features: str,
    ) -> None:
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO cases (scenario_type, summary, failure_type, prompt, response, features, timestamp)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                scenario_type,
                summary,
                failure_type,
                prompt,
                response,
                features,
                datetime.utcnow().isoformat(),
            ),
        )
        conn.commit()
        conn.close()

    def retrieve_similar(self, scenario_type: str, k: int = 3) -> List[Dict[str, Any]]:
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(
            "SELECT id, summary, failure_type, prompt, response FROM cases"
            " WHERE scenario_type=? ORDER BY id DESC LIMIT ?",
            (scenario_type, k),
        )
        rows = cur.fetchall()
        conn.close()
        lessons = []
        for row in rows:
            lessons.append(
                {
                    "id": row[0],
                    "summary": row[1],
                    "failure_type": row[2],
                    "prompt": row[3],
                    "response": row[4],
                }
            )
        return lessons
