"""Fixed S039 cache budgets; decimal host GB, unchanged native KV cell sizes.

This arithmetic describes capacities, never predicts throughput or TTFT.
The one-rank lifecycle fixture scales device and target-host budgets by 1/8;
window length and each token's FULL/SWA/draft representation stay unchanged.
"""
from dataclasses import asdict, dataclass
from fractions import Fraction

FULL_BYTES = 4096
SWA_BYTES = 11776
DRAFT_BYTES = 2560
REFERENCE_FULL_TOKENS = 1087974
REFERENCE_RATIO = Fraction(4, 5)
SCALE = 8


@dataclass(frozen=True)
class CachePlan:
    ratio: float
    host_gb: int
    free_window: bool

    def __post_init__(self):
        if self.ratio not in (0.8, 0.4, 0.2):
            raise ValueError("Only the three preregistered ratios are allowed")
        if self.host_gb not in (160, 144, 128):
            raise ValueError("Only the preregistered decimal host GB budgets are allowed")
        if self.host_gb != {0.8: 160, 0.4: 144, 0.2: 128}[self.ratio]:
            raise ValueError("Ratio and host budget must be paired")

    @property
    def cell_bytes(self):
        return FULL_BYTES + SWA_BYTES * Fraction(str(self.ratio)) + DRAFT_BYTES

    @property
    def production_full_capacity(self):
        budget = REFERENCE_FULL_TOKENS * (FULL_BYTES + SWA_BYTES * REFERENCE_RATIO + DRAFT_BYTES)
        return int(budget // self.cell_bytes)

    @property
    def local_full_capacity(self):
        budget = REFERENCE_FULL_TOKENS * (FULL_BYTES + SWA_BYTES * REFERENCE_RATIO + DRAFT_BYTES) / SCALE
        return int(budget // self.cell_bytes)

    @property
    def local_host_gb(self):
        return self.host_gb // SCALE

    def allocation(self, scale=1):
        """Ideal pool accounting, excluding sentinel/page rounding and metadata."""
        if scale not in (1, SCALE):
            raise ValueError("Unsupported scale")
        ratio = Fraction(str(self.ratio))
        full = self.production_full_capacity if scale == 1 else self.local_full_capacity
        swa = int(full * ratio)
        host_bytes = self.host_gb * 10**9 // scale
        # The production assembler splits target-host bytes proportionally to
        # device FULL/SWA bytes, then gives draft the FULL host token count.
        target_device = FULL_BYTES * full + SWA_BYTES * swa
        host_full = host_bytes * FULL_BYTES * full // target_device // FULL_BYTES
        host_swa = host_bytes * SWA_BYTES * swa // target_device // SWA_BYTES
        host_draft_bytes = host_full * DRAFT_BYTES
        return {"full_tokens": full, "swa_tokens": swa,
                "device_bytes": target_device + DRAFT_BYTES * full,
                "target_host_bytes": host_bytes, "host_full_tokens": host_full,
                "host_swa_tokens": host_swa, "draft_host_bytes": host_draft_bytes,
                "combined_host_bytes": host_bytes + host_draft_bytes,
                "scale": scale, "host_unit": "decimal_GB"}

    def record(self):
        return {**asdict(self), "local_host_gb": self.local_host_gb,
                "production_model": self.allocation(), "local_model": self.allocation(SCALE)}


BASELINE = CachePlan(0.8, 160, False)
STAGES = {
    "08": (BASELINE, CachePlan(0.8, 160, True)),
    "04": (CachePlan(0.8, 160, True), CachePlan(0.4, 144, True)),
    "02": (CachePlan(0.4, 144, True), CachePlan(0.2, 128, True)),
}


def stage_plan(stage):
    if stage not in STAGES:
        raise ValueError("Unknown preregistered stage")
    parent, candidate = STAGES[stage]
    return {"stage": stage, "parent": parent.record(), "candidate": candidate.record(),
            "reference_full_tokens": REFERENCE_FULL_TOKENS,
            "reference_capacity_is_measured_occupancy": False,
            "local_scale": SCALE, "window_tokens": 2048,
            "production_headroom_certified": False,
            "qualification_requires_preceding_stage": {"08": None, "04": "08", "02": "04"}[stage]}
