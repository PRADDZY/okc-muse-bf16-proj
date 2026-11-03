"""Build a readable candidate that changes only the pooler M=8 gv geometry."""

from __future__ import annotations

import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE = ROOT / "submission.keell0renz_standalone.py"
DESTINATION = ROOT / "submission.pooler8_cta_split.py"


def replace_exactly(source: str, old: str, new: str, count: int = 1) -> str:
    found = source.count(old)
    if found != count:
        raise RuntimeError(f"expected {count} matches, found {found}: {old[:120]!r}")
    return source.replace(old, new, count)


def build(source: str) -> str:
    source = replace_exactly(
        source,
        "# okc: problem=muse_bf16_proj\n"
        "# + per-thread primary CUDA context bind around kernel_fn (team keell0renz, 2026-10-31: a state first called from a fresh OS thread failed cuTensorMapEncodeTiled 201 at m 16/32; pattern from alygg77 / Matsvei)\n",
        "# okc: problem=muse_bf16_proj\n"
        "# Experiment: pooler M=8 only, WR1/WK16/KU8/ST2 (512 threads, 256 CTAs).\n"
        "# + per-thread primary CUDA context bind around kernel_fn (team keell0renz, 2026-10-31: a state first called from a fresh OS thread failed cuTensorMapEncodeTiled 201 at m 16/32; pattern from alygg77 / Matsvei)\n",
    )

    # Register a new row/K decomposition. Existing pooler M=1 candidates share
    # this geometry family, so _gvprep explicitly skips it for M=1 below.
    source = replace_exactly(
        source,
        "    # pw52: the proven pick per bake group = the entry pw49s's judge run",
        "    P8_SPLIT_GEO = (1, 16, 8, 1, 1, 0)\n"
        "    P8_SPLIT_NAME = \"1.1.2.1.16.8.1.1.0.1\"\n"
        "    GVC[(\"pooler\", 1)].append((P8_SPLIT_GEO, _1))\n\n"
        "    # pw52: the proven pick per bake group = the entry pw49s's judge run",
    )

    # This specialization is FMT=1, MT=1, ST=2, WR=1, WK=16, KU=8,
    # S=1, RT=1, XS=0, V=1. Add it to the predicated repair kernel and its
    # launch selector; the generic gv kernel remains unchanged.
    old_template = (
        "(FMT == 1 && MT == 1 && ST == 2 && WR == 1 && WK == 8 && KU == 16 "
        "&& S == 1 && RT == 1 && XS == 0 && V == 1)"
    )
    new_template = old_template + (
        " ||\n      (FMT == 1 && MT == 1 && ST == 2 && WR == 1 && WK == 16 && KU == 8 "
        "&& S == 1 && RT == 1 && XS == 0 && V == 1)"
    )
    source = replace_exactly(source, old_template, new_template, count=2)

    source = replace_exactly(
        source,
        "                for k, (geo, vs) in enumerate(GVC.get((key, mt), [])):\n"
        "                    if not c12 and k and not hl:\n",
        "                for k, (geo, vs) in enumerate(GVC.get((key, mt), [])):\n"
        "                    if layer == \"pooler\" and bm == 1 and geo == P8_SPLIT_GEO:\n"
        "                        continue\n"
        "                    if not c12 and k and not hl:\n",
    )

    source = replace_exactly(
        source,
        "                bp = _pickrule((refn, refp, refmed), cands2, GVMARGIN)\n"
        "                best = (bp[2], bp[1])\n",
        "                bp = _pickrule((refn, refp, refmed), cands2, GVMARGIN)\n"
        "                best = (bp[2], bp[1])\n"
        "                if layer == \"pooler\" and bm == 8:\n"
        "                    forced = next((p for p in cands if _name(p[0]) == P8_SPLIT_NAME), None)\n"
        "                    forced_time = next((r[3] for r in res if r[2] == P8_SPLIT_NAME), None)\n"
        "                    if forced is None or forced_time is None:\n"
        "                        raise RuntimeError(\"pooler M=8 split-row geometry was not prepared\")\n"
        "                    best = (forced_time, forced)\n"
        "                    st[\"gv8_cta_split\"] = forced\n",
    )

    # Force only M=8 through the named plan, and emit one runtime attestation
    # into Daytona's log so a silent fallback cannot pass the screen.
    source = replace_exactly(
        source,
        "    def kernel_fn(data, state):\n"
        "        cfg = data[\"config\"]\n"
        "        layer, n = cfg[\"layer\"], cfg[\"n\"]\n"
        "        x = data[\"x\"]\n",
        "    _P8_SPLIT_TRACE = False\n\n"
        "    def kernel_fn(data, state):\n"
        "        nonlocal _P8_SPLIT_TRACE\n"
        "        cfg = data[\"config\"]\n"
        "        layer, n = cfg[\"layer\"], cfg[\"n\"]\n"
        "        x = data[\"x\"]\n",
    )
    source = replace_exactly(
        source,
        "        p = state[\"sel\"].get((layer, _bk(x.shape[0])))\n"
        "        if p is not None and p[4] == n:\n",
        "        if layer == \"pooler\" and x.shape[0] == 8:\n"
        "            p8 = state.get(\"gv8_cta_split\")\n"
        "            if p8 is None or p8[4] != n or _name(p8[0]) != P8_SPLIT_NAME:\n"
        "                raise RuntimeError(\"pooler M=8 split-row route is unavailable\")\n"
        "            out = torch.empty((8, n), dtype=torch.bfloat16, device=x.device)\n"
        "            rc = _gvcall(state, p8, x.contiguous(), out)\n"
        "            if rc != 0:\n"
        "                raise RuntimeError(f\"pooler M=8 split-row launch failed: {rc}\")\n"
        "            if not _P8_SPLIT_TRACE:\n"
        "                print(\"POOLER8_CTA_SPLIT_ROUTE name=%s block_threads=512 grid_ctas=256\" % _name(p8[0]), flush=True)\n"
        "                _P8_SPLIT_TRACE = True\n"
        "            return out\n"
        "        p = state[\"sel\"].get((layer, _bk(x.shape[0])))\n"
        "        if p is not None and p[4] == n:\n",
    )
    return source


def main() -> None:
    output = build(SOURCE.read_text(encoding="utf-8"))
    DESTINATION.write_text(output, encoding="utf-8")
    print(f"wrote {DESTINATION.relative_to(ROOT)} ({len(output)} chars)")


if __name__ == "__main__":
    main()
