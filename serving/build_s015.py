"""Build S007 plus the isolated FA4 unused final-LSE candidate."""
import argparse
from pathlib import Path

from serving import build_candidates as build
from serving.foundation_candidates import parent_source, export_foundation

WRAPPER = "python/sglang/kernels/ops/attention/flash_attention_v4.py"


def updates():
    source = parent_source(WRAPPER)
    source = build.replace_once(source, '''    result = flash_attn_varlen_func(
        q=q,
        k=k_cache,''', '''    # Preserve requested LSE and all unvalidated layouts/features. Internal
    # split-KV partial LSE remains owned by the FA4 implementation.
    omit_final_lse = (
        not return_softmax_lse
        and not torch.is_grad_enabled()
        and q.is_cuda
        and q.dtype == k_cache.dtype == v_cache.dtype == torch.bfloat16
        and q.shape[-1] == k_cache.shape[-1] == v_cache.shape[-1] == 128
        and not any(t.requires_grad for t in (q, k_cache, v_cache))
        and qv is None
        and page_table is not None
        and cu_seqlens_q is not None
        and sinks is None
        and score_mod is None
        and aux_tensors is None
        and mask_mod is None
        and rel_bias is None
        and rel_bias_prep_cache is None
        and q_descale is None and k_descale is None and v_descale is None
        and sfq is None and sfk is None and sfv is None
    )
    result = flash_attn_varlen_func(
        q=q,
        k=k_cache,''')
    source = build.replace_once(source, "        return_softmax_lse=True,\n        out=out,", "        return_softmax_lse=not omit_final_lse,\n        out=out,")
    return {WRAPPER: source}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=build.SOURCE)
    args = parser.parse_args()
    build.SOURCE = args.source
    export_foundation("S015-fa4-no-final-lse", "fa4_lse", updates())


if __name__ == "__main__":
    main()
