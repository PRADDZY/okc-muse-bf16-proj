# S028: source composition, not a GPU-qualified submission

This artifact combines S023's BF16 finalize change and S027's FA3 scheduler
reuse over the protected S007 source. The two constituent changes occupy
different files. Each resulting file is byte-identical to its independently
tested constituent, and every original S007 file is unchanged.

Patch SHA256: `ce052cbe1bfd6ad4650e1654a9cac379d58d81f4c71984fe70d1885879a5d118`.
Size: 20,491 bytes. Flags are identical to S007.

[Source validation](source-validation.json) records isolated pinned-base Git
apply/check, all exported file hashes, Python compilation and constituent
identity. [The manifest](manifest.json) records both validation families and
constituent hashes. No GPU run or full-model check has evaluated this combined
artifact. Its component results must not be relabeled as S028 measurements.

The current official-check recommendation is **S027 alone**, whose exact source
artifact passed both H200 processes, including actual backend lifecycle tests.
S023 also has repeated local gains, but changes a small number of BF16 rounded
outputs and still needs service correctness validation. Combining the source
does not prove joint greedy-token agreement or a combined score.

No official quota was consumed. No submission or polling is authorized by this
composition. The protected official score remains S007 at 1.0477x.
