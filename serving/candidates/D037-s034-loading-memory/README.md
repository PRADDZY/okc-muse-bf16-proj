# D037: loading memory across sixty retained expert layers

Unchanged S034 versus exact S018, each in a fresh process. Allocate every checkpoint layer before invoking the real loader postprocess callback. Do not empty the allocator between layers. Measure allocated, reserved, inactive split and driver memory before/after final cleanup; inventory registered tensors and unregistered grouped packed tensors. Synthetic weights and expert layers only: this is a cause diagnostic, not a score.
