"""Equal-capacity placement and independent, synthetic positive/control route fixtures."""
import numpy as np


def balanced_layout(routes):
    counts = np.bincount(routes.ravel(), minlength=256)
    slots = [[] for _ in range(8)]
    loads = [0] * 8
    for expert in sorted(range(256), key=lambda e: (-int(counts[e]), e)):
        rank = min((r for r in range(8) if len(slots[r]) < 32),
                   key=lambda r: (loads[r], len(slots[r]), r))
        slots[rank].append(expert)
        loads[rank] += int(counts[expert])
    result = np.asarray(slots, dtype=np.int32)
    assert result.shape == (8, 32) and np.array_equal(np.sort(result.ravel()), np.arange(256))
    return result


def control_routes(seed, clustered):
    rng = np.random.default_rng(seed)
    logits = rng.gumbel(size=(16384, 256)).astype("float32")
    if clustered:
        # Persistent hot IDs clustered on the original physical rank 0.
        logits[:, :32] += np.log(16)
    return np.argsort(-logits, axis=1)[:, :8].astype("uint8")
