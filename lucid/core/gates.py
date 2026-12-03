"""Perceptual gate specs, loading, and the batched cascade."""
from __future__ import annotations

import logging

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Perceptual gates run on small sub-batches: 512px tiles x several models
# (ICNet + up to 4 IQA nets) at the ICNet batch size overflowed 12 GB GPUs.
_IQA_MAX_BATCH = 8


def build_gate_list(
    iqa_gates: list[tuple[str, float]] | None, clipiqa_threshold: float
) -> list[tuple[str, float]]:
    """Merge CLI gate specs: legacy --clipiqa first, then --iqa-gate pairs.
    Order matters: cheapest runs first (mini>0 and lower_better probe
    handled by the metric itself). Zero-threshold entries = disabled."""
    gates: list[tuple[str, float]] = []
    if clipiqa_threshold and clipiqa_threshold > 0:
        gates.append(("clipiqa", float(clipiqa_threshold)))
    for name, thr in (iqa_gates or []):
        if thr and thr > 0:
            gates.append((name, float(thr)))
    return gates


def _load_iqa_metric(name: str, device: str):
    """Load one pyiqa metric; returns (model, lower_better) or None."""
    try:
        import pyiqa
    except ImportError:
        raise RuntimeError(
            f"IQA gate {name} requested but pyiqa is not installed. "
            "Install the perceptual tier: pip install -e '.[iqa]' "
            "(pyiqa + transformers>=5). Or run with --no-iqa to filter on "
            "signal gates only."
        )
    metric = pyiqa.create_metric(name, device=device)
    return metric, bool(getattr(metric, "lower_better", False))



def _score_gate_subbatch(g: dict, gate_input) -> "np.ndarray":
    """Score ``gate_input`` through one gate, chunked to the VRAM-safe
    sub-batch size."""
    parts = []
    for k in range(0, len(gate_input), _IQA_MAX_BATCH):
        parts.append(
            g["model"](gate_input[k : k + _IQA_MAX_BATCH])
            .flatten().cpu().float().numpy()
        )
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _apply_gate_verdict(
    alive: list[int],
    gate_scores: dict[str, list[float]],
    g: dict,
    scores: "np.ndarray",
) -> list[int]:
    """Record one gate's scores per tile and drop tiles that fail it
    (direction-aware)."""
    for pos, val in zip(alive, scores):
        gate_scores[g["name"]][pos] = float(val)
        ok = (
            float(val) <= g["threshold"]
            if g["lower_better"]
            else float(val) >= g["threshold"]
        )
        if not ok:
            alive = [a for a in alive if a != pos]
    return alive


def run_gate_cascade(
    gates: list[dict], stacked, n_tiles: int
) -> tuple[set[int], dict[str, list[float]]]:
    """Run perceptual gates in cascade order over a stacked tile batch.

    Gates expect [0,1] float tensors; a tile that fails a gate is masked
    out of the later (more expensive) gates' batches, and any gate error
    fails closed (all still-alive tiles are rejected rather than admitted
    unverified).

    Returns:
        (alive_indices, gate_scores) — gate_scores carries a value per
        tile for every gate that ran.
    """
    alive = list(range(n_tiles))
    gate_scores: dict[str, list[float]] = {g["name"]: [0.0] * n_tiles for g in gates}
    if gates and alive:
        with torch.no_grad():
            gate_input = stacked.float() / 255.0
            for g in gates:
                if not alive:
                    break
                sub = gate_input[torch.tensor(alive)]
                try:
                    s = _score_gate_subbatch(g, sub)
                except Exception as exc:
                    logger.warning(
                        "IQA gate %s failed (%s); rejecting %d unverified tiles",
                        g["name"], exc, len(alive),
                    )
                    alive = []
                    break
                alive = _apply_gate_verdict(alive, gate_scores, g, s)
    return set(alive), gate_scores
