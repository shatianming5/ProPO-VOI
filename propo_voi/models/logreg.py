from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, NamedTuple


def _sigmoid(x: float) -> float:
    # Numerically stable sigmoid.
    if x >= 0:
        z = math.exp(-x)
        return float(1.0 / (1.0 + z))
    z = math.exp(x)
    return float(z / (1.0 + z))


class TrainingSample(NamedTuple):
    features: list[float]
    label: int  # 0/1


@dataclass(slots=True)
class LogisticRegression:
    """Tiny binary classifier for belief/success probability (stdlib-only)."""

    weights: list[float]
    bias: float = 0.0

    @classmethod
    def init(cls, n_features: int) -> "LogisticRegression":
        if n_features <= 0:
            raise ValueError("n_features must be > 0")
        return cls(weights=[0.0 for _ in range(n_features)], bias=0.0)

    def predict_logit(self, x: list[float]) -> float:
        if len(x) != len(self.weights):
            raise ValueError(f"feature length mismatch: {len(x)} != {len(self.weights)}")
        s = self.bias
        for w, xi in zip(self.weights, x, strict=True):
            s += float(w) * float(xi)
        return float(s)

    def predict_proba(self, x: list[float]) -> float:
        return float(_sigmoid(self.predict_logit(x)))

    def fit(
        self,
        samples: Iterable[TrainingSample],
        *,
        epochs: int = 50,
        lr: float = 0.1,
        l2: float = 0.0,
    ) -> list[float]:
        samples_list = list(samples)
        if not samples_list:
            raise ValueError("No training samples provided")

        losses: list[float] = []
        for _ in range(int(epochs)):
            grad_w = [0.0 for _ in self.weights]
            grad_b = 0.0
            loss = 0.0
            n = 0
            for x, y in samples_list:
                n += 1
                p = self.predict_proba(x)
                y_f = float(int(y))
                # Binary cross entropy.
                eps = 1e-12
                loss -= y_f * math.log(max(p, eps)) + (1.0 - y_f) * math.log(max(1.0 - p, eps))
                err = p - y_f  # dL/dlogit
                for j, xi in enumerate(x):
                    grad_w[j] += err * float(xi)
                grad_b += err

            inv_n = 1.0 / float(n)
            # L2
            if l2 > 0.0:
                for j, w in enumerate(self.weights):
                    loss += 0.5 * float(l2) * float(w) * float(w)
                    grad_w[j] += float(l2) * float(w) * float(n)

            losses.append(float(loss * inv_n))

            step = float(lr * inv_n)
            for j in range(len(self.weights)):
                self.weights[j] -= step * grad_w[j]
            self.bias -= step * grad_b

        return losses

    def to_dict(self) -> dict[str, object]:
        return {"weights": [float(w) for w in self.weights], "bias": float(self.bias)}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "LogisticRegression":
        weights = data.get("weights")
        bias = data.get("bias", 0.0)
        if not isinstance(weights, list) or not all(isinstance(w, (int, float)) for w in weights):
            raise ValueError("Invalid weights in model dict")
        if not isinstance(bias, (int, float)):
            raise ValueError("Invalid bias in model dict")
        return cls(weights=[float(w) for w in weights], bias=float(bias))

    def save(self, path: str | Path) -> Path:
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return file_path

    @classmethod
    def load(cls, path: str | Path) -> "LogisticRegression":
        file_path = Path(path)
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Invalid model file")
        return cls.from_dict(data)

