"""Calibration phase 3 for W3: everything that is computed from the fit split, once.

The B3 temperature and its threshold candidates, one B3b gate for each depth with its candidates,
and the system's distance thresholds for every cell. No threshold is selected here: selection is on
the risk-control split, in phase 4.

Rules: protocol 05 (B3, B3b), 06 (what each split may be used for), 07 (the 12 quantile pairs).
"""

from __future__ import annotations

import math

import numpy as np

from quotient.familiarity.config import B3_QUANTILES, MASTER_SEED, PAIRS, W3_LAYERS, W3_STORE_SIZES
from quotient.familiarity.replay import distance_series, threshold_pair

FIT = 0  # the split code of the fit split in the phase 2 cache

# Protocol 05, B3: L-BFGS on log T from T = 1.
TEMPERATURE_STEPS = 50
TEMPERATURE_GRAD_TOL = 1e-6

# Protocol 05, B3b. The protocol names no weight decay, so AdamW keeps the PyTorch default.
B3B_HIDDEN = 128
B3B_LR = 1e-3
B3B_BATCH = 256
B3B_EPOCHS = 20
B3B_WEIGHT_DECAY = 0.01


def fit_view(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Only the fit rows, in cached order. Nothing below this ever sees a risk-control row."""
    mask = arrays["split"] == FIT
    return {name: value[mask] for name, value in arrays.items()}


def fit_temperature(logits: np.ndarray, gold: np.ndarray) -> float:
    """The ``T`` that minimizes the negative log-likelihood of the gold label."""
    import torch

    x = torch.tensor(np.asarray(logits), dtype=torch.float64)
    y = torch.tensor(np.asarray(gold), dtype=torch.long)
    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_t],
        max_iter=TEMPERATURE_STEPS,
        tolerance_grad=TEMPERATURE_GRAD_TOL,
        tolerance_change=0.0,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(x / log_t.exp(), y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp())


def b3_score(light_logits: np.ndarray, temperature: float) -> np.ndarray:
    """Top-class probability of the light path after dividing its logits by ``T``."""
    z = np.asarray(light_logits, dtype=np.float64) / temperature
    return np.exp(z.max(axis=1) - np.logaddexp.reduce(z, axis=1))


def score_candidates(fit_scores: np.ndarray) -> list[dict]:
    """The nine declared candidates: take the light path when ``score >= threshold``.

    A threshold of ``None`` is "never light".
    """
    quantiles = [{"name": f"q{q:.2f}", "threshold": float(np.quantile(fit_scores, q))} for q in B3_QUANTILES]
    return [
        {"name": "always_light", "threshold": 0.0},
        *quantiles,
        {"name": "never_light", "threshold": None},
    ]


def _b3b_network(dim: int):
    from torch import nn

    return nn.Sequential(nn.Linear(dim, B3B_HIDDEN), nn.GELU(), nn.Linear(B3B_HIDDEN, 1))


def train_b3b(sigs: np.ndarray, target: np.ndarray, seed: int = MASTER_SEED) -> dict[str, np.ndarray]:
    """Train one competence gate: does the light path give the B0 label? Returns its weights.

    Every epoch is used. There is no validation set and no early stop.
    """
    import torch

    torch.manual_seed(seed)
    x = torch.tensor(np.asarray(sigs), dtype=torch.float32)
    y = torch.tensor(np.asarray(target), dtype=torch.float32)
    net = _b3b_network(x.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=B3B_LR, weight_decay=B3B_WEIGHT_DECAY)
    shuffle = torch.Generator().manual_seed(seed)
    for _ in range(B3B_EPOCHS):
        for batch in torch.randperm(len(x), generator=shuffle).split(B3B_BATCH):
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x[batch]).squeeze(-1), y[batch])
            loss.backward()
            optimizer.step()
    return {name: value.detach().numpy().copy() for name, value in net.state_dict().items()}


def b3b_score(weights: dict[str, np.ndarray], sigs: np.ndarray) -> np.ndarray:
    """The gate's probability that the light path gives the B0 label."""
    import torch

    net = _b3b_network(sigs.shape[1])
    net.load_state_dict({name: torch.tensor(value) for name, value in weights.items()})
    with torch.inference_mode():
        logits = net.eval()(torch.tensor(np.asarray(sigs), dtype=torch.float32)).squeeze(-1)
    return torch.sigmoid(logits.double()).numpy()


def system_thresholds(sigs: np.ndarray, capacity: int | None) -> dict:
    """The 12 (tau_reuse, tau_light) pairs of one cell, from a replay of the fit split.

    In this replay every input enters the store, because no threshold exists yet to route with.
    """
    d = distance_series(sigs, capacity)
    finite = d[np.isfinite(d)]
    pairs = []
    for reuse_q, light_q in PAIRS:
        policy = threshold_pair(d, reuse_q, light_q)
        pairs.append(
            {
                "reuse_q": reuse_q,
                "light_q": light_q,
                "tau_reuse": policy.tau_reuse,
                "tau_light": policy.tau_light,
            }
        )
    return {
        "n_distances": int(len(finite)),
        "d_min": float(finite.min()),
        "d_median": float(np.median(finite)),
        "d_max": float(finite.max()),
        "pairs": pairs,
    }


def fit_all(arrays: dict[str, np.ndarray]) -> tuple[dict, dict[str, np.ndarray]]:
    """Run phase 3 on the cache. Returns the JSON-ready results and the B3b weights."""
    fit = fit_view(arrays)
    gold, light_logits = fit["gold"], fit["light_logits"]
    temperature = fit_temperature(light_logits, gold)
    scores = b3_score(light_logits, temperature)
    light_right = fit["y_light"] == gold

    def nll(t: float) -> float:
        z = light_logits.astype(np.float64) / t
        return float(np.mean(np.logaddexp.reduce(z, axis=1) - z[np.arange(len(gold)), gold]))

    agrees = (fit["y_light"] == fit["y_full"]).astype(np.float32)
    weights: dict[str, np.ndarray] = {}
    b3b = {}
    for k in W3_LAYERS:
        trained = train_b3b(fit[f"sig_l{k}"], agrees)
        weights.update({f"l{k}.{name}": value for name, value in trained.items()})
        p = b3b_score(trained, fit[f"sig_l{k}"])
        b3b[str(k)] = {
            "candidates": score_candidates(p),
            "mean_probability_when_light_agrees": float(p[agrees == 1].mean()),
            "mean_probability_when_light_disagrees": float(p[agrees == 0].mean())
            if (agrees == 0).any()
            else None,
        }

    system = {
        f"k={k},N={'all' if n is None else n}": system_thresholds(fit[f"sig_l{k}"], n)
        for k in W3_LAYERS
        for n in W3_STORE_SIZES
    }
    results = {
        "n_fit": int(len(gold)),
        "b3": {
            "temperature": temperature,
            "nll_at_t1": nll(1.0),
            "nll_at_t": nll(temperature),
            "mean_confidence_at_t1": float(b3_score(light_logits, 1.0).mean()),
            "mean_confidence_at_t": float(scores.mean()),
            "light_accuracy": float(light_right.mean()),
            "candidates": score_candidates(scores),
        },
        "b3b": {"light_agreement_rate": float(agrees.mean()), "depths": b3b},
        "system": system,
    }
    if not math.isfinite(temperature):
        raise ValueError("the temperature fit did not converge")
    return results, weights
