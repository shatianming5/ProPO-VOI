from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .tabular import TabularSoftmaxPolicy, TabularValueFunction


def policy_state_dict(policy: TabularSoftmaxPolicy) -> dict[str, Any]:
    return {
        "n_actions": int(policy.n_actions),
        "logits": {k: [float(x) for x in v] for k, v in policy.logits.items()},
    }


def value_state_dict(value_fn: TabularValueFunction) -> dict[str, Any]:
    return {
        "values": {k: float(v) for k, v in value_fn.values.items()},
    }


def save_checkpoint(
    *,
    path: str | Path,
    policy: TabularSoftmaxPolicy,
    value_fn: TabularValueFunction,
    metadata: dict[str, Any] | None = None,
) -> Path:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata or {},
        "policy": policy_state_dict(policy),
        "value_fn": value_state_dict(value_fn),
    }
    file_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return file_path

