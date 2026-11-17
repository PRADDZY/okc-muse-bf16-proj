# S037: initial grouped-loading residency repair

Exact S034 plus device-aware synchronization and allocator cleanup at the start of initial packing only. The prior layer's native weight storage is dead after its loader callback returns. Without cleanup, the next 288MiB packed allocation splits a cached512MiB native segment, trapping224MiB. D037 reproduced59 such segments across60 layers. Reload, packed bytes, numerical kernels, graphs and launch flags are unchanged.

S018 is the matched memory comparator, not the source parent. Two fresh processes must recover at least90% of D037 excess, remain within0.5GiB of S018 clean reserved memory, and pass actual load/reload/graph checks. No serving gain is claimed until an official check completes.
