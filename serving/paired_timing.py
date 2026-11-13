"""Enforce the duration of both members of a paired timing block."""
import math


def timed_pair(order, initial_repeats, minimum_ms, elapsed_ms, sync_min=lambda x: x,
               max_attempts=8):
    repeats = initial_repeats
    for attempt in range(1, max_attempts + 1):
        durations = {name: elapsed_ms(graph, repeats) for name, graph in order}
        valid = all(math.isfinite(x) and x > 0 for x in durations.values())
        shortest = sync_min(min(durations.values()) if valid else 0.0)
        if not math.isfinite(shortest) or shortest <= 0:
            raise RuntimeError("Invalid synchronized timing duration")
        if shortest >= minimum_ms:
            return ({name: ms * 1000 / repeats for name, ms in durations.items()},
                    {"repeats": repeats, "elapsed_ms": durations,
                     "synchronized_minimum_ms": shortest, "attempts": attempt})
        # Keep the same input and AB/BA order. Retry both sides, using duration
        # alone; never accept/reject a sample based on the candidate's speedup.
        repeats = max(repeats + 1, math.ceil(repeats * minimum_ms / shortest * 1.1))
    raise RuntimeError("Paired block failed to reach its minimum duration")
