import json
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


class FailureMemoryBank:
    """Store failure and near-miss cases for later retrieval.

    The bank keeps a lightweight SQLite table with the minimal context
    needed to recall problematic scenarios, including a short summary and
    the LLM's reasoning around the failure point.
    """

    def __init__(self, db_path: str = "results-db/failure_memory.db") -> None:
        dirpath = os.path.dirname(db_path)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        self.db_path = db_path
        self.enabled = True
        try:
            self._init_db()
        except sqlite3.Error as exc:  # pragma: no cover - defensive path
            # If the database cannot be initialized, keep the simulation running
            # and disable future writes so we do not repeatedly throw.
            self.enabled = False
            print(f"[FailureMemoryBank] Disabled due to init error: {exc}")

    def _init_db(self) -> None:
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS cases(
                failure_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_name TEXT,
                scenario_type TEXT,
                scenario_params TEXT,
                features TEXT,
                summary TEXT,
                prompt TEXT,
                response TEXT,
                outcome TEXT,
                label TEXT,
                seed INTEGER,
                created_at TEXT,
                reason TEXT,
                lesson TEXT
            );
            """
        )
        cur.execute("PRAGMA table_info(cases);")
        existing_cols = {row[1] for row in cur.fetchall()}
        for column in ("reason", "lesson"):
            if column not in existing_cols:
                cur.execute(f"ALTER TABLE cases ADD COLUMN {column} TEXT;")
        conn.commit()
        conn.close()

    def record_case(
        self,
        *,
        run_name: str,
        scenario_type: str,
        scenario_params: Dict[str, Any],
        features: Dict[str, Any],
        summary: str,
        prompt: str,
        response: str,
        outcome: str,
        label: str,
        seed: Optional[int] = None,
        reason: str = "",
        lesson: str = "",
    ) -> None:
        if not self.enabled:
            return

        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO cases(run_name, scenario_type, scenario_params, features,
                                  summary, prompt, response, outcome, label, seed,
                                  created_at, reason, lesson)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?);
                """,
                (
                    run_name,
                    scenario_type,
                    json.dumps(scenario_params or {}),
                    json.dumps(features or {}),
                    summary,
                    prompt,
                    response,
                    outcome,
                    label,
                    seed,
                    datetime.utcnow().isoformat(),
                    reason,
                    lesson,
                ),
            )
            conn.commit()
        except sqlite3.Error as exc:  # pragma: no cover - defensive
            self.enabled = False
            print(f"[FailureMemoryBank] Disabled due to insert error: {exc}")
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def recent_cases(self, limit: int = 5) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []

        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute(
                "SELECT failure_id, run_name, scenario_type, summary, outcome, created_at, reason, lesson FROM cases"
                " ORDER BY failure_id DESC LIMIT ?;",
                (limit,),
            )
            rows = cur.fetchall()
            return [
                {
                    "failure_id": r[0],
                    "run_name": r[1],
                    "scenario_type": r[2],
                    "summary": r[3],
                    "outcome": r[4],
                    "created_at": r[5],
                    "reason": r[6],
                    "lesson": r[7],
                }
                for r in rows
            ]
        except sqlite3.Error as exc:  # pragma: no cover - defensive
            self.enabled = False
            print(f"[FailureMemoryBank] Disabled due to query error: {exc}")
            return []
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def retrieve_similar_cases(
        self,
        *,
        scenario_type: str,
        scenario_params: Dict[str, Any],
        env_config: Dict[str, Any],
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Retrieve similar past failure cases using lightweight rule matching.

        We avoid heavyweight embedding infrastructure and instead score cases
        by shared scenario metadata (lane count, ramp usage, density, labels).
        """

        if not self.enabled:
            return []

        query_lanes = scenario_params.get("lanes_count") or env_config.get("lanes_count")
        query_ramp = bool(scenario_params.get("has_on_ramp"))
        query_density = env_config.get("vehicles_density")
        results: List[Tuple[float, Dict[str, Any]]] = []

        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute(
                """
                SELECT failure_id, run_name, scenario_type, scenario_params, summary, reason, lesson, outcome, label, created_at
                FROM cases ORDER BY failure_id DESC LIMIT 50;
                """
            )
            rows = cur.fetchall()
        except sqlite3.Error as exc:  # pragma: no cover - defensive
            self.enabled = False
            print(f"[FailureMemoryBank] Disabled due to query error: {exc}")
            return []
        finally:
            try:
                conn.close()
            except Exception:
                pass

        for row in rows:
            _, run_name, stored_type, stored_params_json, summary, reason, lesson, outcome, label, created_at = row
            try:
                stored_params = json.loads(stored_params_json or "{}")
            except Exception:
                stored_params = {}

            score = 0.0
            if stored_type == scenario_type:
                score += 5.0
            else:
                score -= 1.0

            stored_lanes = stored_params.get("lanes_count")
            if query_lanes is not None and stored_lanes is not None:
                score += max(0, 2.0 - abs(float(stored_lanes) - float(query_lanes)))

            stored_ramp = bool(stored_params.get("has_on_ramp"))
            if query_ramp == stored_ramp:
                score += 1.5

            stored_density = stored_params.get("vehicles_density") or stored_params.get("traffic_density")
            if query_density is not None and stored_density is not None:
                if abs(float(stored_density) - float(query_density)) <= 1:
                    score += 1.0

            if label:
                score += 0.25

            results.append(
                (
                    score,
                    {
                        "failure_id": row[0],
                        "run_name": run_name,
                        "scenario_type": stored_type,
                        "summary": summary,
                        "reason": reason,
                        "lesson": lesson,
                        "outcome": outcome,
                        "label": label,
                        "created_at": created_at,
                    },
                )
            )

        results.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in results[:top_k] if item]


class EpisodeLogger:
    """Capture per-episode traces for later review or reuse."""

    def __init__(
        self,
        *,
        run_name: str,
        scenario_type: str,
        scenario_config: Dict[str, Any],
        env_config: Dict[str, Any],
        output_dir: str = "results-episodes",
        seed: Optional[int] = None,
        memory_bank: Optional[FailureMemoryBank] = None,
    ) -> None:
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.metadata = {
            "run_name": run_name,
            "scenario_type": scenario_type,
            "scenario_config": scenario_config,
            "env_config": env_config,
            "seed": seed,
            "started_at": datetime.utcnow().isoformat(),
        }
        self.memory_bank = memory_bank
        self.steps: List[Dict[str, Any]] = []
        self.min_headway: Optional[float] = None
        self.min_ttc: Optional[float] = None
        self._episode_path = os.path.join(
            self.output_dir, f"{run_name}_episode_{self.metadata['started_at'].replace(':', '-')}.json"
        )

    def log_step(
        self,
        *,
        frame: int,
        scenario_json: str,
        decision: Dict[str, Any],
        thoughts: str,
        answer: str,
        prompt: str,
        env_info: Optional[Dict[str, Any]],
        headway_metrics: Optional[Dict[str, Any]],
    ) -> None:
        headway_metrics = headway_metrics or {}
        env_info = env_info or {}
        try:
            state = json.loads(scenario_json)
        except Exception:
            state = {"raw": scenario_json}

        step_entry = {
            "frame": frame,
            "state": state,
            "decision": decision,
            "thoughts": thoughts,
            "answer": answer,
            "prompt": prompt,
            "env_info": env_info,
            "headway_metrics": headway_metrics,
        }
        self.steps.append(step_entry)

        for metrics in headway_metrics.values():
            gap = metrics.get("lead_gap")
            ttc = metrics.get("time_to_collision")
            if gap is not None:
                self.min_headway = gap if self.min_headway is None else min(self.min_headway, gap)
            if ttc is not None:
                self.min_ttc = ttc if self.min_ttc is None else min(self.min_ttc, ttc)

    def finalize(
        self,
        *,
        status: str,
        failure_type: Optional[str],
        outcome: Dict[str, Any],
    ) -> str:
        episode = {
            "metadata": self.metadata,
            "status": status,
            "failure_type": failure_type,
            "outcome": outcome,
            "min_headway": self.min_headway,
            "min_time_to_collision": self.min_ttc,
            "steps": self.steps,
            "ended_at": datetime.utcnow().isoformat(),
        }
        try:
            with open(self._episode_path, "w", encoding="utf-8") as fp:
                json.dump(episode, fp, indent=2)
        except OSError as exc:  # pragma: no cover - defensive
            print(f"[EpisodeLogger] Failed to write episode log: {exc}")
            # Keep going to still register a failure case if available.

        if self.memory_bank and status == "failure":
            self._record_failure_case(failure_type=failure_type, outcome=outcome)

        return self._episode_path

    def _record_failure_case(self, *, failure_type: Optional[str], outcome: Dict[str, Any]) -> None:
        if not self.memory_bank or not self.steps:
            return
        last_step = self.steps[-1]
        features = {
            "frame": last_step.get("frame"),
            "ego": last_step.get("state", {}).get("ego_info", {}),
            "headway": last_step.get("headway_metrics", {}),
            "min_headway": self.min_headway,
            "min_time_to_collision": self.min_ttc,
        }
        summary = failure_type or "failure"
        reason, lesson = self._build_reason_and_lesson(
            failure_type=failure_type,
            features=features,
            outcome=outcome,
        )
        self.memory_bank.record_case(
            run_name=self.metadata.get("run_name", ""),
            scenario_type=self.metadata.get("scenario_type", "highway-v0"),
            scenario_params=self._build_scenario_params(),
            features=features,
            summary=summary,
            prompt=last_step.get("prompt", ""),
            response=last_step.get("answer", ""),
            outcome=json.dumps(outcome or {}),
            label=failure_type or "failure",
            seed=self.metadata.get("seed"),
            reason=reason,
            lesson=lesson,
        )

    def _build_reason_and_lesson(
        self,
        *,
        failure_type: Optional[str],
        features: Dict[str, Any],
        outcome: Dict[str, Any],
    ) -> Tuple[str, str]:
        outcome_dict = outcome if isinstance(outcome, dict) else {}
        frame = features.get("frame")
        ego_state = features.get("ego", {}) or {}
        min_gap = features.get("min_headway")
        min_ttc = features.get("min_time_to_collision")
        outcome_info = outcome_dict.get("info", {}) if isinstance(outcome_dict, dict) else {}

        cause_bits = []
        if failure_type:
            cause_bits.append(failure_type.replace("_", " "))
        if ego_state:
            speed = ego_state.get("speed")
            lane = ego_state.get("lane_id")
            pos = ego_state.get("longitudinal")
            kinematics = []
            if speed is not None:
                kinematics.append(f"speed={speed:.2f} m/s")
            if lane is not None:
                kinematics.append(f"lane={lane}")
            if pos is not None:
                kinematics.append(f"position={pos:.2f} m")
            if kinematics:
                cause_bits.append("ego(" + ", ".join(kinematics) + ")")
        if min_gap is not None:
            cause_bits.append(f"min headway={min_gap:.2f} m")
        if min_ttc is not None:
            cause_bits.append(f"min TTC={min_ttc:.2f} s")
        if outcome_info.get("crashed"):
            cause_bits.append("crash flag set")
        if outcome_info.get("offroad"):
            cause_bits.append("off-road flag set")
        if isinstance(outcome_dict, dict) and outcome_dict.get("truncated"):
            cause_bits.append("episode truncated")

        cause_summary = "; ".join(cause_bits) if cause_bits else "unspecified failure"
        frame_hint = f" at frame {frame}" if frame is not None else ""
        reason = f"The run ended in {cause_summary}{frame_hint}."

        lesson_bits = [
            "Be proactive about gap keeping and braking when headway shrinks.",
            "Prefer early lane changes only after verifying adjacent-lane safety.",
        ]
        if failure_type == "timeout":
            lesson_bits.append(
                "Avoid dithering; choose decisive but safe maneuvers to reach goals earlier."
            )
        elif failure_type == "collision":
            lesson_bits.append(
                "Maintain safe time-to-collision thresholds when following or merging."
            )
        elif failure_type == "offroad":
            lesson_bits.append(
                "Ensure planned trajectories stay within lane boundaries before executing moves."
            )
        lesson = " ".join(lesson_bits)
        return reason, lesson

    def _build_scenario_params(self) -> Dict[str, Any]:
        scenario_params = dict(self.metadata.get("scenario_config", {}) or {})
        env_config = self.metadata.get("env_config", {}) or {}

        if isinstance(env_config, dict):
            if "lanes_count" not in scenario_params and env_config.get("lanes_count") is not None:
                scenario_params["lanes_count"] = env_config.get("lanes_count")
            if "has_on_ramp" not in scenario_params and env_config.get("has_on_ramp") is not None:
                scenario_params["has_on_ramp"] = env_config.get("has_on_ramp")
            if "vehicles_density" not in scenario_params and env_config.get("vehicles_density") is not None:
                scenario_params["vehicles_density"] = env_config.get("vehicles_density")
        return scenario_params
