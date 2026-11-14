# S008 selector output publication

Untested candidate against SGLang commit `297e54fd105e974cdf401e5b4d20253a22c16f90`.
The selector walk writes tokens, proposal probabilities and candidate IDs directly
into the existing sampler output buffers. This removes the three following
`copy_` calls. The same RNG draw, greedy/NaN/tie selection, sampling arithmetic,
candidate ordering and output dtypes remain in place. Default callers still
allocate their outputs. CPU callers retain the existing path with optional copies.

Optional outputs must have the exact shape, dtype and device, be contiguous, and
not share storage with inputs or each other. The sampler supplies independent
buffers already allocated before graph capture.

`bench_selector.py` compares the actual pinned walk plus its three copies, and
separately the real TP1 LM head, top-k, lattice and sampler using synthetic BF16
parameters at the released dimensions. The latter is the primary `cases` report;
the former is retained in `walk_cases`. Both use 30 paired blocks of at least
20 ms. Checks include strided inputs, ragged batches, sentinel output tails,
mixed sampling, ties, NaNs, integer IDs above 2^40, CPU/default callers and graph
RNG state progression. Separate trace ranges identify stock/candidate paths.

This does not validate the full draft transformer, TP8 collectives, model tokens,
TTFT, peak memory or the official score. No GPU experiment or OKC run was launched
when this artifact was created. Static application, source hashes and Python
compilation passed.
