"""Build isolated source candidates from the pinned upstream commit."""
import difflib
import argparse
import hashlib
import json
import subprocess

from serving.common import ROOT, now, settings, write_json
from serving.validate import validate_patch

SOURCE = ROOT / "sglang"
BASE = settings()["base_commit"]
MUSE = "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py"
MODEL = "python/sglang/srt/models/muse_spark.py"
WRAPPER = "python/sglang/kernels/ops/moe/moe_wna16_marlin.py"
CXX = "python/sglang/kernels/jit/csrc/gemm/marlin_moe/"
DFLASH = "python/sglang/srt/models/dflash.py"


def stock(path):
    return subprocess.check_output(["git", "-C", str(SOURCE), "show", BASE + ":" + path]).decode()


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError("Pinned source replacement is not unique: " + before[:80])
    return text.replace(before, after)


def export(name, family, updates):
    patch, entries = [], []
    for path, updated in sorted(updates.items()):
        exists = subprocess.run(["git", "-C", str(SOURCE), "cat-file", "-e", BASE + ":" + path],
                                capture_output=True).returncode == 0
        original = stock(path) if exists else ""
        if original == updated:
            raise ValueError("Empty candidate edit: " + path)
        patch.append("diff --git a/" + path + " b/" + path + "\n")
        if not exists:
            patch.append("new file mode 100644\n")
        patch.extend(difflib.unified_diff(original.splitlines(True), updated.splitlines(True),
                                         fromfile="a/" + path if exists else "/dev/null", tofile="b/" + path))
        entries.append({"path": path, "stock_sha256": hashlib.sha256(original.encode()).hexdigest() if exists else None,
                        "candidate_sha256": hashlib.sha256(updated.encode()).hexdigest()})
    data = "".join(patch).encode()
    rules = json.loads((ROOT / "snapshots/contract.json").read_text())["contract"]["rules"]
    errors = validate_patch(data, rules)
    if errors:
        raise ValueError(errors)
    target = ROOT / "candidates" / name
    target.mkdir(parents=True, exist_ok=True)
    (target / "patch.diff").write_bytes(data)
    (target / "flags").write_text("# No launch overrides.\n", encoding="utf-8")
    manifest = {"name": name, "family": family, "created_at": now(), "base": BASE,
                "patch_sha256": hashlib.sha256(data).hexdigest(), "patch_bytes": len(data),
                "files": entries, "status": "UNTESTED", "official_score": None}
    write_json(target / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("name", "family", "patch_sha256", "patch_bytes")}))


def alignment():
    original = stock(MUSE)
    updated = replace_once(original, """            align_num_experts = (
                self.global_num_experts
                if expert_map is not None
                else self.num_local_experts
            )""", """            # Mapping above has already produced local IDs or the -1 sentinel.
            align_num_experts = self.num_local_experts""")
    export("S002-local-align", "alignment", {MUSE: updated})


def prefix_updates():
    original = stock(MUSE)
    start, end = original.index("    def _marlin_expert_outputs("), original.index("    def _forward_marlin(")
    method = original[start:end]
    assert method.count("=expert_map is None") == 3
    method = method.replace("=expert_map is None", "=True")
    updated = original[:start] + method + original[end:]
    wrapper = stock(WRAPPER)
    wrapper = wrapper.replace("The sorted specialization is only used without expert parallelism.",
                              "EP uses sorted specialization only with certified prefix metadata.")
    wrapper = wrapper.replace("for these tables and this block size. It is ignored outside sorted non-EP.",
                              "for these tables and this block size. Uncertified EP stays generic.")
    wrapper = replace_once(wrapper, "    module = _jit_moe_wna16_marlin_module(\n",
                           "    sorted_path = expert_ids_are_sorted and (not is_ep or has_inactive_prefix_count)\n"
                           "    module = _jit_moe_wna16_marlin_module(\n")
    wrapper = wrapper.replace("expert_ids_are_sorted and not is_ep,", "sorted_path,")
    wrapper = wrapper.replace("has_inactive_prefix_count and sorted_path,", "has_inactive_prefix_count and sorted_path,")
    # The longer expression was also shortened by the replacement above.
    assert "has_inactive_prefix_count and sorted_path" in wrapper
    updates = {MUSE: updated, WRAPPER: wrapper}
    for path in (CXX + "moe_wna16_marlin.cuh", CXX + "marlin_template.h"):
        text = stock(path)
        text = text.replace("static_assert(!kHasInactivePrefixCount || (kExpertIdsAreSorted && !kIsEP));",
                            "static_assert(!kHasInactivePrefixCount || kExpertIdsAreSorted);")
        text = text.replace('static_assert(!kIsEP || !kExpertIdsAreSorted, "Sorted block IDs are specialized only without EP");',
                            'static_assert(!kIsEP || !kExpertIdsAreSorted || kHasInactivePrefixCount,\n'
                            '                "Sorted EP requires certified inactive-prefix metadata");')
        updates[path] = text
    return updates


def prefix():
    export("S003-ep-prefix", "prefix", prefix_updates())


def prefix_stable():
    updates = prefix_updates()
    path = CXX + "moe_wna16_marlin.cuh"
    text = updates[path]
    start = text.index("exec_config_t determine_exec_config(")
    end = text.index("  return exec_cfg;", start)
    body = text[start:end]
    body = replace_once(body,
        "get_marlin_kernel<scalar_t, kIsEP, kHasBias, kExpertIdsAreSorted, kZeroInactiveOutput, kHasInactivePrefixCount>(",
        "get_marlin_kernel<scalar_t, kIsEP, kHasBias, kExpertIdsAreSorted && !kIsEP,\n"
        "                          kZeroInactiveOutput, kHasInactivePrefixCount && !kIsEP>(")
    body = replace_once(body, "    auto kernel =\n",
        "    // Keep EP reduction partitioning stable when adding sorted metadata.\n"
        "    // Kernel register counts otherwise change the persistent grid and FP32 sums.\n"
        "    auto kernel =\n")
    updates[path] = text[:start] + body + text[end:]
    export("S003b-ep-prefix-stable", "prefix", updates)


def norm():
    original = stock(MODEL)
    before = """        if use_side_stream:
            main_stream.wait_stream(side_stream)
        if use_side_stream and not torch.cuda.is_current_stream_capturing():"""
    after = """        expert_pre_norm = self.pre_expert_norm
        if (
            use_side_stream
            and self.nvfp4_checkpoint
            and not sp_active
            and getattr(self.experts, "use_marlin", False)
            and expert_pre_norm is not None
        ):
            # Same BF16 norm, on main while routing runs on the side stream.
            # Router inputs above remain the original hidden states.
            expert_input = expert_pre_norm(expert_input)
            expert_pre_norm = None
        if use_side_stream:
            main_stream.wait_stream(side_stream)
        if use_side_stream and not torch.cuda.is_current_stream_capturing():"""
    updated = replace_once(original, before, after)
    updated = replace_once(updated, """                pre_expert_norm=self.pre_expert_norm,
                prepared_input=prepared_input,""", """                pre_expert_norm=expert_pre_norm,
                prepared_input=prepared_input,""")
    export("S004-norm-overlap", "norm", {MODEL: updated})


def dflash_updates():
    original = stock(DFLASH)
    updated = replace_once(original, """    gathered_vals = tensor_model_parallel_all_gather(vals.float(), dim=-1)
    gathered_ids = tensor_model_parallel_all_gather(global_ids, dim=-1)""", """    if int(lm_head.org_vocab_size) <= 2**24:
        # All legal IDs are exactly representable as FP32; logits remain FP32.
        # Rank-major packing preserves the existing top-k input and tie order.
        payload = torch.cat((vals.float(), global_ids.float()), dim=-1)
        gathered = tensor_model_parallel_all_gather(payload, dim=-1)
        gathered = gathered.reshape(*vals.shape[:-1], -1, 2, k)
        gathered_vals = gathered[..., 0, :].flatten(-2)
        gathered_ids = gathered[..., 1, :].flatten(-2)
    else:
        gathered_vals = tensor_model_parallel_all_gather(vals.float(), dim=-1)
        gathered_ids = tensor_model_parallel_all_gather(global_ids, dim=-1)""")
    return {DFLASH: updated}


def dflash():
    export("S005-dflash-pair", "dflash", dflash_updates())


def dflash_safe():
    updates = dflash_updates()
    updates[DFLASH] = replace_once(updates[DFLASH],
        "    if int(lm_head.org_vocab_size) <= 2**24:\n",
        "    # Quantized heads may retain padded -inf columns. Use a global bound\n"
        "    # so all TP ranks choose the same collective shape and dtype.\n"
        "    id_bound = (\n"
        "        getattr(lm_head, \"num_embeddings_padded\", None)\n"
        "        if use_quant_head\n"
        "        else lm_head.org_vocab_size\n"
        "    )\n"
        "    if id_bound is not None and int(id_bound) <= 2**24:\n")
    export("S005b-dflash-safe", "dflash", updates)


if __name__ == "__main__":
    choices = {"alignment": alignment, "prefix": prefix, "prefix-stable": prefix_stable,
               "norm": norm, "dflash": dflash, "dflash-safe": dflash_safe}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=choices)
    args = parser.parse_args()
    if args.only:
        choices[args.only]()
    else:
        for build in (alignment, prefix, norm, dflash):
            build()
