# S029: grouped Hopper MoE with pinned Marlin arithmetic

Status: source and CPU contracts pass; CUDA compilation, numerical validation,
memory peak, and speed are untested. This is an isolated descendant of S018.
It has not been submitted officially. S018 is unchanged.

## Provenance and scope

- SGLang PR50801 integration head:
  `2d4eeef6a4b9692dd2c24ccc379bce31ac56cc86`.
- PR50800 core head: `81502f72823876ef01c1f273d7061e1705361735`.
  The 87,805-byte kernel at both heads has SHA256
  `92219b6456049529db50af189887b7a17132b3ce53a4375bf87912ea0f19f572`.
- PR50799 dependency head: `8f74684f68fda80df317a923a6bbcec5284b1c18`.
  Its RS-WGMMA SASS hazard checker is retained and runs on a fresh build before
  the library is loaded or cached. A unique JIT name separates this adaptation.
- All upstream retrieval used authenticated `gh`; source hashes are pinned in
  `serving/build_s029.py`. Apache/MIT notices are retained. No binaries are
  embedded; compilation occurs from readable source on the destination.
- Only the kernel, its Python operator/packer, its build checker and minimal
  JIT loader hook are imported. Muse wiring uses the existing quant method and
  expert output interface. Generic runner/backend changes from PR50801 are not
  imported. Exported patch: 129,635 bytes, below the 400KB limit.

## Numerical design

The upstream route planning, TMA transfers, persistent scheduling of both GEMMs,
small-tile MMA, and larger-tile WGMMA remain intact. The following compatibility
changes apply to both GEMMs and all tile widths:

1. Store logical processed Marlin scale bytes in the new physical layout. The
   decoder constructs raw BF16 weight and scale bit fields and performs native
   BF16 multiplication. Zero-scale blocks retain original signed code bits.
2. Store exactly `BF16(checkpoint_global) * 2**119`, rounded in BF16, in an FP32
   container. Use the gate global for both FC1 halves, matching pinned Muse
   Marlin; do not fold the up/gate ratio into FC2.
3. Round each FP32 accumulator to BF16 before native BF16 multiplication by
   that global scale. Do not replace this with one FP32-scaled conversion.
4. Compute SiLU and its multiplication by the up value in FP32, then round once
   to BF16. Remove upstream's intermediate BF16 SiLU conversion.
5. Return uncombined per-route BF16 outputs. Preserve existing Muse post-expert
   RMSNorm, route weighting/combine, and subsequent EP all-reduce unchanged.

FP32 summation order differs from Marlin. The CPU gates do not certify WGMMA
underflow behavior, activation approximation, full-model agreement, or speed.
The independent Marlin operand oracle and full-K underflow fixtures remain
mandatory GPU correctness gates before timing.

## One-copy storage and dispatch

Eligibility is decided before loading: SM90, BF16 activations, group16,
H divisible by256, I divisible by128, and1..1024local experts. Other cases retain
the original Marlin loader and operator. Once converted, an eligible layer never
calls Marlin, including for small row counts; upstream chooses tile widths from
the actual expert routing counts. There are no challenge load-level cutoffs.

The first load repacks one layer from checkpoint allocations into one replacement
packed representation, then releases all four old weight/scale allocations. A
Muse layer has864MiB of codes plus scales; the destination has the same size.
There is no persistent second representation and no full BF16 weight tensor.
Per-expert packing bounds intermediate lifetimes. The conversion peak is not yet
measured and must pass the +2GB/GPU gate.

Reload rebinds checkpoint-format parameter views into the existing packed
buffers, clones one layer, and repacks into the same destination pointers.
The restore hook is reached through the pinned DefaultModelLoader at
`model_loader/loader.py:1092` and `weight_updater.py:218,313`. No model loader
source is modified. Reload must be executed and graph pointers checked on GPU.

At M16384, top8, H=I4096, grouped gathered/intermediate/output buffers together
occupy3GiB, approximately the size of the current principal Marlin caches.
This is an allocation inventory, not proof of an acceptable measured peak.

## Interface for independent benchmarks

`pack_marlin_nvfp4_sm90_experts(w13, s13, g13, w2, s2, g2, out=None)` accepts
checkpoint-format uint8 weights, E4M3 block scales and float globals. It returns
`Nvfp4Sm90Experts`, with packed `w13/w2`, `gs13/gs2`, `hidden/intermediate`.

`nvfp4_w4a16_sm90_moe(x, local_topk_ids, experts, topk_weights=None)` returns
`[T*topk,H]` BF16 in natural route order, with nonlocal outputs zeroed. The
wrapper's optional combined output is not used by Muse.

For diagnostics using `_module().run`, `order[s]` is the natural flattened route
index for sorted workspace row s. Valid local rows are the first
`sum(meta[:E])` rows. Intermediate columns are in `kperm_index(I)` order:
`natural[order[s], kperm_index(I)[p]] = inter[s,p]`. Other intermediate rows are
undefined. Atomic scatter need not preserve order within an expert.

## CPU validation and remaining gates

`python -m unittest serving.test_s029_source -v`: five tests pass. They execute
the actual pack functions through a narrowly scoped NumPy tensor shim and check
them against independently derived addresses and the existing Marlin oracle:
all127finite nonnegative E4M3 scales, each512x256weight location, all signed codes
under zero scales, K-permutation bijection, shared small/large tile epilogues,
protected parent files, and pre-load build checking. All exported Python source
also compiles. The NumPy shim is not a Torch/CUDA execution claim.

Next: actual Torch packing roundtrip; full-K FC1/FC2 and RMSNorm validation;
changed-routing graph replay; reload alias/pointer validation; complete enclosing
operator A/A and paired A/B timings; fresh-process replication; peak allocation
measurement. Allow one diagnosed repair after a failed GPU gate, not a precision
or tolerance search. No official submission until a separately authorized
full-serving correctness check.

Published2.43x is a different-model MoE component result (DeepSeekH7168/I2048),
not a prediction for MuseH4096/I4096 or the serving ladder. S019 instead staged
full BF16 weights through global memory and does not test this on-chip family.
