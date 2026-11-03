"""Build a readable candidate that changes only the pooler M=8 load-ring depth."""

from __future__ import annotations

import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE = ROOT / "submission.keell0renz_standalone.py"
DESTINATION = ROOT / "submission.pooler8_stage2.py"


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
        "# Experiment: pooler M=8 only, WR2/WK16/KU8/ST2 (1024-thread CTA, 128 CTAs).\n"
        "# + per-thread primary CUDA context bind around kernel_fn (team keell0renz, 2026-10-31: a state first called from a fresh OS thread failed cuTensorMapEncodeTiled 201 at m 16/32; pattern from alygg77 / Matsvei)\n",
    )

    # Keep WR/WK/KU and output-row tiling at the proven geometry. The seventh
    # geometry field overrides ST from 1 to 2, doubling the register load ring.
    source = replace_exactly(
        source,
        "    # pw52: the proven pick per bake group = the entry pw49s's judge run",
        "    P8_STAGE2_GEO = (2, 16, 8, 1, 1, 0, 2)\n"
        "    P8_STAGE2_NAME = \"1.1.2.2.16.8.1.1.0.3\"\n"
        "    GVC[(\"pooler\", 1)].append((P8_STAGE2_GEO, (3,)))\n\n"
        "    # pw52: the proven pick per bake group = the entry pw49s's judge run",
    )

    old_template = (
        "(FMT == 1 && MT == 1 && ST == 1 && WR == 2 && WK == 16 && KU == 8 "
        "&& S == 1 && RT == 1 && XS == 0 && V == 3)"
    )
    new_template = old_template + (
        " ||\n      (FMT == 1 && MT == 1 && ST == 2 && WR == 2 && WK == 16 && KU == 8 "
        "&& S == 1 && RT == 1 && XS == 0 && V == 3)"
    )
    source = replace_exactly(source, old_template, new_template, count=2)
    source = replace_exactly(
        source,
        '"GVpredxor only seven reviewed format1 templates"',
        '"GVpredxor only eight reviewed format1 templates"',
    )

    source = replace_exactly(
        source,
        "                for k, (geo, vs) in enumerate(GVC.get((key, mt), [])):\n"
        "                    if not c12 and k and not hl:\n",
        "                for k, (geo, vs) in enumerate(GVC.get((key, mt), [])):\n"
        "                    if layer == \"pooler\" and bm == 1 and geo == P8_STAGE2_GEO:\n"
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
        "                    forced = next((p for p in cands if _name(p[0]) == P8_STAGE2_NAME), None)\n"
        "                    forced_time = next((r[3] for r in res if r[2] == P8_STAGE2_NAME), None)\n"
        "                    if forced is None or forced_time is None:\n"
        "                        raise RuntimeError(\"pooler M=8 stage-2 geometry was not prepared\")\n"
        "                    best = (forced_time, forced)\n"
        "                    st[\"gv8_stage2\"] = forced\n",
    )

    source = replace_exactly(
        source,
        "    def kernel_fn(data, state):\n"
        "        cfg = data[\"config\"]\n"
        "        layer, n = cfg[\"layer\"], cfg[\"n\"]\n"
        "        x = data[\"x\"]\n",
        "    _P8_STAGE2_TRACE = False\n\n"
        "    def kernel_fn(data, state):\n"
        "        nonlocal _P8_STAGE2_TRACE\n"
        "        cfg = data[\"config\"]\n"
        "        layer, n = cfg[\"layer\"], cfg[\"n\"]\n"
        "        x = data[\"x\"]\n",
    )
    source = replace_exactly(
        source,
        "        p = state[\"sel\"].get((layer, _bk(x.shape[0])))\n"
        "        if p is not None and p[4] == n:\n",
        "        if layer == \"pooler\" and x.shape[0] == 8:\n"
        "            p8 = state.get(\"gv8_stage2\")\n"
        "            if p8 is None or p8[4] != n or _name(p8[0]) != P8_STAGE2_NAME:\n"
        "                raise RuntimeError(\"pooler M=8 stage-2 route is unavailable\")\n"
        "            out = torch.empty((8, n), dtype=torch.bfloat16, device=x.device)\n"
        "            rc = _gvcall(state, p8, x.contiguous(), out)\n"
        "            if rc != 0:\n"
        "                raise RuntimeError(f\"pooler M=8 stage-2 launch failed: {rc}\")\n"
        "            if not _P8_STAGE2_TRACE:\n"
        "                print(\"POOLER8_STAGE2_ROUTE name=%s block_threads=1024 grid_ctas=128\" % _name(p8[0]), flush=True)\n"
        "                _P8_STAGE2_TRACE = True\n"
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
