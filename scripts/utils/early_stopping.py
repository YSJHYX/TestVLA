"""Early stopping on the full-validation metric, best-checkpoint bookkeeping and checkpoint retention.

Pure Python and deterministic: every rank feeds the same reduced metric value, so the
stop decision is identical across DDP ranks without extra communication.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path


class EarlyStopping:
    """Track the best value of ``metric``; stop after ``patience`` evaluations without improvement.

    ``min_delta_rel`` is relative to |best|, so an improvement must beat the best value by
    more than that fraction. Non-finite values never count as an improvement.
    """

    def __init__(self, metric, mode="min", min_delta_rel=0.002, patience=4):
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        if int(patience) < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        self.metric = str(metric)
        self.mode = mode
        self.min_delta_rel = float(min_delta_rel)
        self.patience = int(patience)
        self.best_value = None
        self.best_step = None
        self.bad_evals = 0
        self.history = []

    def _improved(self, value):
        if not math.isfinite(value):
            return False
        if self.best_value is None:
            return True
        delta = self.min_delta_rel * abs(self.best_value)
        return value < self.best_value - delta if self.mode == "min" else value > self.best_value + delta

    def update(self, step, value):
        """Record one evaluation. Returns ``(improved, should_stop)``."""
        value = float(value)
        improved = self._improved(value)
        if improved:
            self.best_value, self.best_step, self.bad_evals = value, int(step), 0
        else:
            self.bad_evals += 1
        self.history.append({"step": int(step), "value": value, "is_best": improved})
        return improved, self.bad_evals >= self.patience

    def summary(self):
        return {
            "metric": self.metric,
            "mode": self.mode,
            "min_delta_rel": self.min_delta_rel,
            "patience": self.patience,
            "best_value": self.best_value,
            "best_step": self.best_step,
            "bad_evals": self.bad_evals,
            "history": list(self.history),
        }

    def state_dict(self):
        return self.summary()

    def load_state_dict(self, state):
        if not state:
            return
        for key in ("metric", "mode"):
            if state.get(key) not in (None, self.__dict__[key]):
                raise ValueError(f"early_stopping.{key} changed since the checkpoint: {state.get(key)!r} vs {self.__dict__[key]!r}")
        self.min_delta_rel = float(state.get("min_delta_rel", self.min_delta_rel))
        self.patience = int(state.get("patience", self.patience))
        self.best_value = state.get("best_value")
        self.best_step = state.get("best_step")
        self.bad_evals = int(state.get("bad_evals", 0))
        self.history = [dict(h) for h in state.get("history", [])]


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def write_json(path, payload):
    """Write ``payload`` as JSON; non-finite floats become null so the file always parses."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n")


def update_best_symlink(output_dir, best_step, summary):
    """Point ``best.pt`` at ``checkpoints/step_<best>.pt`` (relative, like ``last.pt``)."""
    output_dir = Path(output_dir)
    target = output_dir / "checkpoints" / f"step_{int(best_step)}.pt"
    best = output_dir / "best.pt"
    if best.is_symlink() or best.exists():
        best.unlink()
    best.symlink_to(target.relative_to(output_dir))
    write_json(output_dir / "best.json", summary)


def checkpoint_steps(output_dir):
    ckpt_dir = Path(output_dir) / "checkpoints"
    steps = []
    for p in ckpt_dir.glob("step_*.pt") if ckpt_dir.is_dir() else []:
        m = re.fullmatch(r"step_(\d+)\.pt", p.name)
        if m:
            steps.append(int(m.group(1)))
    return sorted(steps)


def symlink_target_step(output_dir, name):
    """Step number a checkpoint symlink (``last.pt``/``best.pt``) points at, or None."""
    link = Path(output_dir) / name
    if not link.is_symlink():
        return None
    m = re.fullmatch(r"step_(\d+)\.pt", link.resolve().name)
    return int(m.group(1)) if m else None


def prune_checkpoints(output_dir, keep_last, protect_steps=()):
    """Delete ``step_*.pt`` older than the newest ``keep_last``; never touch protected steps or
    what ``last.pt``/``best.pt`` point at. Returns the removed steps. ``keep_last <= 0`` keeps all."""
    if int(keep_last) <= 0:
        return []
    steps = checkpoint_steps(output_dir)
    keep = set(steps[-int(keep_last):]) | {int(s) for s in protect_steps if s is not None}
    for name in ("last.pt", "best.pt"):
        target = symlink_target_step(output_dir, name)
        if target is not None:
            keep.add(target)
    removed = [s for s in steps if s not in keep]
    ckpt_dir = Path(output_dir) / "checkpoints"
    for s in removed:
        (ckpt_dir / f"step_{s}.pt").unlink()
    return removed
