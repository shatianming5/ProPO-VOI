from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

from ..core.types import Action, Observation, ProbingAction, TaskAction


class ReActParseError(ValueError):
    pass


@dataclass(slots=True, frozen=True)
class ToolSpec:
    name: str
    description: str = ""


DEFAULT_TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(name="peek", description="Probe: reveal hidden information."),
    ToolSpec(name="guess", description="Task: guess the hidden bit (0 or 1)."),
)


def format_react_prompt(
    *,
    observation: Observation,
    tools: Sequence[ToolSpec] = DEFAULT_TOOLS,
    history: Sequence[str] = (),
) -> str:
    tool_lines = "\n".join(f"- {t.name}: {t.description}".rstrip() for t in tools)
    hist = "\n".join(history)
    obs = observation.state
    return (
        "You are an agent. Use the available tools to complete the task.\n\n"
        "Tools:\n"
        f"{tool_lines}\n\n"
        "Format:\n"
        "Thought: ...\n"
        "Action: <tool>(<args>)\n\n"
        f"History:\n{hist}\n\n"
        f"Observation:\n{obs}\n"
    )


_ACTION_LINE_RE = re.compile(r"^\s*action\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def parse_react_action(text: str) -> Action:
    """Parse a ReAct-style model output into a structured Action."""

    match = _ACTION_LINE_RE.search(text)
    action_text = match.group(1).strip() if match else text.strip()

    # Accept: peek / peek() / guess 1 / guess(1) / guess[1]
    if re.fullmatch(r"peek(?:\(\s*\))?", action_text, flags=re.IGNORECASE):
        return ProbingAction(action_type="peek")

    guess_match = re.fullmatch(
        r"guess(?:\s*[\(\[\s]\s*(0|1)\s*[\)\]]?)?",
        action_text,
        flags=re.IGNORECASE,
    )
    if guess_match:
        bit = guess_match.group(1)
        if bit is None:
            raise ReActParseError("guess requires an argument: 0 or 1")
        return TaskAction(action_type="guess", task_detail=str(int(bit)))

    raise ReActParseError(f"Unrecognized action: {action_text!r}")


@dataclass(slots=True)
class ReActAgent:
    """Baseline agent: prompt the model and parse a ReAct action."""

    model: Callable[[str], str]
    tools: Sequence[ToolSpec] = field(default_factory=lambda: list(DEFAULT_TOOLS))
    history: list[str] = field(default_factory=list)

    def reset(self) -> None:
        self.history.clear()

    def observe(self, observation: Observation) -> None:
        # Keep history small and explicit for reproducibility.
        self.history.append(f"obs={observation.state!r}")
        if len(self.history) > 8:
            self.history[:] = self.history[-8:]

    def act(self, observation: Observation) -> Action:
        prompt = format_react_prompt(observation=observation, tools=self.tools, history=self.history)
        raw = self.model(prompt)
        action = parse_react_action(raw)
        self.history.append(f"action={getattr(action, 'action_type', '?')} {getattr(action, 'task_detail', '')}".rstrip())
        return action

