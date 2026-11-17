"""CPU contracts for a paired eight-ownership-map local-latency diagnostic.

This is not a collective simulator. Synthetic routing scenarios establish
coverage; their occurrence frequencies in the serving workload are unknown.
"""
import math
import random
import statistics

import numpy as np


CASES = [
    {"name": "m1-max%d" % max(p), "tokens": 1, "mode": "partition", "partition": p}
    for p in ([1] * 8, [2] * 4, [3, 3, 2], [4, 4], [5, 3], [6, 2], [7, 1], [8])
] + [
    {"name": "m%d-%s" % (m, mode), "tokens": m, "mode": mode}
    for m in (8, 128) for mode in ("uniform", "skew", "shared")
]


def make_routes(case, seed, iteration):
    """Create distinct top-eight experts per token, with known EP8 ownership."""
    m, mode = case["tokens"], case["mode"]
    if type(m) is not int or m < 1:
        raise ValueError("Token count must be a positive integer")
    rng = np.random.default_rng(np.random.SeedSequence([seed, iteration]))
    if mode == "partition":
        parts = case["partition"]
        if m != 1 or len(parts) > 8 or any(type(x) is not int or x <= 0 for x in parts) or sum(parts) != 8:
            raise ValueError("M1 partition must allocate exactly eight distinct experts")
        ranks = rng.permutation(8)
        values = np.concatenate([rank * 32 + rng.choice(32, size=count, replace=False)
                                 for rank, count in zip(ranks, parts)])
        routes = rng.permutation(values).reshape(1, 8)
    elif mode == "uniform":
        routes = np.stack([rng.choice(256, size=8, replace=False) for _ in range(m)])
    elif mode == "skew":
        rank = int(rng.integers(8))
        outside = np.concatenate((np.arange(rank * 32), np.arange((rank + 1) * 32, 256)))
        routes = np.stack([rng.permutation(np.concatenate((rank * 32 + rng.choice(32, 6, replace=False),
                                                           rng.choice(outside, 2, replace=False))))
                           for _ in range(m)])
    elif mode == "shared":
        selected = rng.choice(256, size=8, replace=False)
        routes = np.stack([rng.permutation(selected) for _ in range(m)])
    else:
        raise ValueError("Unknown routing scenario: " + mode)
    result = routes.astype(np.int32)
    rank_route_counts(result)
    return result


def rank_route_counts(ids):
    values = np.asarray(ids)
    if values.ndim != 2 or values.shape[1] != 8 or values.shape[0] < 1:
        raise ValueError("Routes must have shape [tokens, 8]")
    if values.dtype.kind not in "iu" or np.any(values < 0) or np.any(values >= 256):
        raise ValueError("Global expert IDs must be integers in [0, 256)")
    if np.any(np.diff(np.sort(values, axis=1), axis=1) == 0):
        raise ValueError("Production top-k cannot repeat an expert within a token")
    counts = np.bincount((values // 32).ravel(), minlength=8).tolist()
    assert sum(counts) == values.size
    return counts


def paired_rank_maxima(samples):
    """Take each arm's maximum inside each pair, before summary or bootstrap."""
    if not samples:
        raise ValueError("At least one complete eight-rank pair is required")
    pairs = []
    for sample in samples:
        arms = {}
        for arm in ("stock", "candidate"):
            values = sample[arm]
            if len(values) != 8 or any(not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError("Each arm needs eight finite positive rank latencies")
            arms[arm] = float(max(values))
        pairs.append({**arms,
                      "stock_critical_ranks": [i for i, v in enumerate(sample["stock"]) if v == arms["stock"]],
                      "candidate_critical_ranks": [i for i, v in enumerate(sample["candidate"]) if v == arms["candidate"]],
                      "speedup_percent": 100 * (arms["stock"] / arms["candidate"] - 1)})
    gains = [pair["speedup_percent"] for pair in pairs]
    rng = random.Random(913)
    resamples = sorted(statistics.median(rng.choices(gains, k=len(gains))) for _ in range(2000))
    return {"stock_us": statistics.median(p["stock"] for p in pairs),
            "candidate_us": statistics.median(p["candidate"] for p in pairs),
            "median_paired_saved_us": statistics.median(p["stock"] - p["candidate"] for p in pairs),
            "speedup_percent": statistics.median(gains),
            "paired_bootstrap_95_percent": [resamples[49], resamples[1949]],
            "pairs": pairs,
            "scope": "maximum of sequential isolated-rank timings; excludes collective and concurrent GPU effects"}
