"""Build S007 plus the isolated DFlash FA4 strided-query candidate."""
import argparse
from pathlib import Path

from serving import build_candidates as build
from serving.foundation_candidates import parent_source, export_foundation

BACKEND = "python/sglang/srt/layers/attention/flashattention_backend.py"


def updates():
    source = parent_source(BACKEND)
    helper = '''def _prepare_fa4_draft_query(q, num_heads, head_dim, *, allow_strided=False):
    """Keep the aligned BF16 hd128 QKV slice's token stride for FA4."""
    if (
        allow_strided
        and q.is_cuda
        and not q.requires_grad
        and q.dtype == torch.bfloat16
        and head_dim == 128
        and q.ndim == 2
        and q.shape[1] == num_heads * head_dim
        and q.stride(1) == 1
        and q.stride(0) >= q.shape[1]
        and q.stride(0) * q.element_size() % 16 == 0
        and q.data_ptr() % 16 == 0
    ):
        return q.view(-1, num_heads, head_dim)
    return q.contiguous().view(-1, num_heads, head_dim)


'''
    source = build.replace_once(source, "def _should_disable_scheduler_metadata_precompute()", helper + "def _should_disable_scheduler_metadata_precompute()")
    source = build.replace_once(source, '''            else:
                result = flash_attn_with_kvcache(
                    q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),''', '''            else:
                result = flash_attn_with_kvcache(
                    q=_prepare_fa4_draft_query(
                        q, layer.tp_q_head_num, layer.head_dim,
                        allow_strided=(
                            self.fa_impl_ver == 4
                            and self.is_draft_runner
                            and forward_batch.spec_algorithm.is_dflash()
                            and forward_batch.forward_mode.is_target_verify()
                            and not use_local_attn
                            and not use_cascade_attn
                            and not layer.is_cross_attention
                            and layer.v_head_dim == 128
                        ),
                    ),''')
    return {BACKEND: source}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=build.SOURCE)
    args = parser.parse_args()
    build.SOURCE = args.source
    export_foundation("S012-fa4-strided-q", "fa4_q", updates())


if __name__ == "__main__":
    main()
