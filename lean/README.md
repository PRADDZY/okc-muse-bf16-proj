# Exception-free decode model

This small Lean 4 project formalizes the integer and indexing model for the
exception-free BF16 decode pilot. It uses only Lean Std and pins
`leanprover/lean4:v4.35.0` in `lean-toolchain`.

## Proved here

- `encodeBF16_12_fits` proves the code and retained low byte fit in four and
eight bits.
- `decodeBF16_12_exact`: a BF16 bit pattern below 2^16 is recovered exactly
when BF16 bits 14..8, the upper seven exponent bits, lie in a base-plus-eight
window. Bit 7, the least-significant exponent bit, and bits 6..0 are retained
in the low byte; the four-bit code stores the sign and three-bit offset.
- `compactPair_at_rank`: each record's 32-bit bitmap rank is the population
count of escaped bits below a BF16-pair index. `PairMask` is a 32-bit predicate
model; `lowMask i` sets precisely the bits below `i`, `bitmapAnd` is pointwise
AND, and `popcount` counts set bits. These definitions implement the finite-bit
semantics of `popcount(mask & ((1 << pair_index) - 1))`. Escaped slots are
appended in increasing order, and the theorem shows the rank selects the exact
slot and its stored `UInt32` pair.
- `replaceEscapedPair_exact`: substituting that record's compact-table value
restores the original 32-bit pair exactly.
- `pairSwizzle_lt_2048` and `pairSwizzle_injective`: for rows `0..63` and
BF16-pair indices `0..31`, Lean models the CUDA mapping
`r*32 + (((r & 7) ^ (p >> 2))*4 + (p & 3))`. The `%`/`/` expressions give
the low three row bits, pair group, and pair offset; `xor3` is three-bit XOR.
The mapping stays below 2,048 and maps distinct logical coordinates to
 distinct uint32 slots.

## Model assumptions and limits

The replacement metadata is modeled per `(K/64 unit, row)` record: one 32-bit
mask and one sorted compact list of that record's escaped `(slot, UInt32)`
pairs. The table theorem is record-generic, so it applies to every record.
The swizzle coordinates cover 64 rows by 32 BF16-pair indices, or 2,048 uint32
pair slots. This matches the per-record metadata layout.

The bitmap operations use a finite predicate representation instead of CUDA
machine words. `lowMask`, AND, and population count implement the corresponding
32-bit bit-vector semantics directly.

This package does not verify CUDA compilation, inline PTX operations such as
`prmt`/`lop3`, actual escape-table construction or memory accesses, WGMMA or
FP32 correction arithmetic, synchronization, or performance. The swizzle
proof establishes the index formula's bounds and uniqueness; CUDA execution
remains outside this model.

## Off-board H200 result

On 2026-10-31, one Daytona H200 session compared this bitmap candidate with the
earlier `submission.pilot_wide.py` control and the SGLang contract adapter. All
three implementations passed 39/39 correctness cases. The six-load geometric
mean was 1.557715x for this candidate (bootstrap 95% interval
[1.551705, 1.564814]) and 1.570727x for the control ([1.562488, 1.575995]);
the candidate measured about 0.83% slower, and the intervals overlap. This is
development-only evidence, not an OKC score. Keep the official submission
unchanged and do not promote this bitmap path on the basis of this run. Raw
results are in `profiles/daytona_full_20261031T080444Z.json` in the private
repository.

## Build and audit

From this directory:

```powershell
lake build
lake env lean AxiomAudit.lean
```

Verification completed with `lake build` (3 jobs) and `lake env lean`
`AxiomAudit.lean`. The audit reports only Lean's standard `propext` and
`Quot.sound` dependencies; `Lean.trustCompiler` does not appear. No
`bv_decide`, custom axioms, `sorry`, or `unsafe` declarations are used.