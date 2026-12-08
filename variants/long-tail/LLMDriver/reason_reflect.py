"""Reason + Reflect helper inspired by DiLu."""
from __future__ import annotations

from langchain.chat_models.base import BaseChatModel

REFLECTION_PROMPT = (
    "You are a driving safety critic. Assess the proposed action below given the"
    " summarized state. If the maneuver violates safety rules, propose a safer"
    " alternative in one sentence."
)


def summarize_lessons(lessons) -> str:
    if not lessons:
        return "No prior failures stored."
    lines = []
    for case in lessons:
        lines.append(
            f"[Case #{case['id']}] {case['summary']} (failure: {case['failure_type']})"
        )
    return "\n".join(lines)


def reflect_on_action(
    llm: BaseChatModel,
    state_summary: str,
    proposed_action: str,
) -> str:
    message = (
        f"{REFLECTION_PROMPT}\n\n"
        f"State summary: {state_summary}\n"
        f"Proposed maneuver: {proposed_action}"
    )
    response = llm.predict(message)
    return response


def enhance_prompt_with_lessons(prompt: str, lessons) -> str:
    lesson_block = summarize_lessons(lessons)
    return f"{prompt}\n\nPast similar failures to avoid:\n{lesson_block}"
