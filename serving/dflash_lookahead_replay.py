"""Compare DFlash2 policies on recorded target-greedy completions.

Each JSONL row describes one verification anchor. Offset zero is the token
already emitted by prefill. The row's target token is the next emitted token.
All subsequent emitted tokens, including a terminal token if present, have a
row at their preceding anchor. A live stock response can certify both the
completion and verification count before the policy comparison is used.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random


SLOTS = 7
TOP_K = 16


def nonnegative_int(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def fixed_list(value, size, name):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"{name} must be a list of length {size}")
    return value


def select_paths(candidate_ids, scores):
    """Return stock and expected-prefix-maximizing proposals for one anchor."""
    fixed_list(candidate_ids, SLOTS, "candidate_ids")
    fixed_list(scores, SLOTS, "scores")
    for slot_ids, slot_scores in zip(candidate_ids, scores):
        fixed_list(slot_ids, TOP_K, "candidate ID row")
        for token in slot_ids:
            nonnegative_int(token, "candidate token")
        if len(set(slot_ids)) != TOP_K:
            raise ValueError("duplicate candidate token within a slot")
        for row in fixed_list(slot_scores, TOP_K, "score plane"):
            fixed_list(row, TOP_K, "score row")
            if not all(type(score) in (int, float) and math.isfinite(score)
                       for score in row):
                raise ValueError("scores must be finite numbers")

    stock_path = []
    previous = 0
    for slot_ids, slot_scores in zip(candidate_ids, scores):
        row = slot_scores[previous]
        previous = max(range(TOP_K), key=row.__getitem__)
        stock_path.append(slot_ids[previous])

    # Store the best child at every slot and predecessor. The suffix value
    # contributes only when this child matches. Normalize over the full row.
    suffix = [0.0] * TOP_K
    choices = [[] for _ in range(SLOTS)]
    for slot in reversed(range(SLOTS)):
        values = []
        for row in scores[slot][:1] if slot == 0 else scores[slot]:
            largest_score = max(row)
            weights = [math.exp(score - largest_score) for score in row]
            rewards = [weight * (1.0 + rest) for weight, rest in zip(weights, suffix)]
            child = max(range(TOP_K), key=rewards.__getitem__)
            choices[slot].append(child)
            values.append(rewards[child] / math.fsum(weights))
        suffix = values

    lookahead_path = []
    previous = 0
    for slot_ids, slot_choices in zip(candidate_ids, choices):
        previous = slot_choices[previous]
        lookahead_path.append(slot_ids[previous])
    return stock_path, lookahead_path


def prefix_matches(proposals, gold, offset):
    matches = 0
    for proposed, expected in zip(proposals, gold[offset:offset + SLOTS]):
        if isinstance(proposed, list):
            if expected not in proposed:
                break
        elif proposed != expected:
            break
        matches += 1
    return matches


def policy_rounds(commits):
    offset = 0
    rounds = 0
    while offset < len(commits):
        offset += commits[offset]
        rounds += 1
    return rounds


def oracle_rounds(max_commits):
    """Minimize rounds while allowing every positive commit up to each cap."""
    finish = len(max_commits)
    remaining_rounds = [0] * (finish + 1)
    for offset in range(finish - 1, -1, -1):
        next_positions = remaining_rounds[offset + 1:min(finish, offset + max_commits[offset]) + 1]
        if not next_positions:
            raise ValueError(f"invalid oracle commit cap at offset {offset}")
        remaining_rounds[offset] = 1 + min(next_positions)
    return remaining_rounds[0]


def load_trace(path):
    with path.open(encoding="utf-8") as stream:
        records = []
        for number, line in enumerate(stream, start=1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"trace line {number}: {error}") from error
    return records


def load_stock_cases(stock):
    cases = {}
    if not isinstance(stock, dict) or not isinstance(stock.get("cases"), list):
        raise ValueError("stock reference must provide a cases list")
    for case in stock["cases"]:
        prompt = nonnegative_int(case["prompt_index"], "stock prompt_index")
        if prompt in cases:
            raise ValueError(f"duplicate stock reference for prompt {prompt}")
        tokens = case["output_ids"]
        if not isinstance(tokens, list) or not tokens:
            raise ValueError(f"missing stock output IDs for prompt {prompt}")
        for token in tokens:
            nonnegative_int(token, "stock output token")
        cases[prompt] = (tokens, nonnegative_int(case["verify_ct"], "stock verify_ct"))
    return cases


def compare_prompt(prompt, rows, stock_case):
    rows.sort(key=lambda row: row["offset"])
    for offset, row in enumerate(rows):
        if row["offset"] != offset:
            raise ValueError(f"prompt {prompt}: missing or duplicate offset {offset}")
        if offset and row["anchor"] != rows[offset - 1]["target_token"]:
            raise ValueError(f"prompt {prompt}: anchor disagrees with preceding target token at offset {offset}")

    gold = [row["target_token"] for row in rows]
    if rows:
        output_ids = [rows[0]["anchor"], *gold]
    else:
        output_ids = stock_case[0][:1]
    if stock_case is not None and output_ids != stock_case[0]:
        raise ValueError(f"prompt {prompt}: trace output IDs disagree with stock reference")

    counts = Counter()
    stock_commits, lookahead_commits, oracle_caps = [], [], []
    for offset, row in enumerate(rows):
        stock, lookahead = select_paths(row["candidate_ids"], row["scores"])
        logged_stock = fixed_list(row["stock_tokens"], SLOTS, "stock path")
        for token in logged_stock:
            nonnegative_int(token, "stock path token")
        if stock != logged_stock:
            raise ValueError(f"prompt {prompt}, offset {offset}: logged stock path disagrees with score replay")
        left = len(gold) - offset
        stock_commits.append(min(left, prefix_matches(stock, gold, offset) + 1))
        lookahead_commits.append(min(left, prefix_matches(lookahead, gold, offset) + 1))
        oracle_caps.append(min(left, prefix_matches(row["candidate_ids"], gold, offset) + 1))
        for depth, (stock_token, lookahead_token) in enumerate(zip(stock, lookahead)):
            if depth == left:
                break
            reference_token = gold[offset + depth]
            if stock_token != lookahead_token:
                if lookahead_token == reference_token:
                    counts["lookahead"] += 1
                elif stock_token == reference_token:
                    counts["stock"] += 1
                else:
                    counts["neither"] += 1
                break
            if stock_token != reference_token:
                break

    stock_rounds = policy_rounds(stock_commits)
    if stock_case is not None and stock_rounds != stock_case[1]:
        raise ValueError(f"prompt {prompt}: stock round count is {stock_rounds} in replay and {stock_case[1]} live")
    return {
        "prompt_index": prompt,
        "output_tokens": len(output_ids),
        "verified_output_tokens": len(gold),
        "rounds": {
            "stock": stock_rounds,
            "lookahead": policy_rounds(lookahead_commits),
            "oracle": oracle_rounds(oracle_caps),
        },
        "first_divergence": dict(counts),
    }


def paired_round_reduction(cases, policy, samples, rng):
    def sum_rounds(draw, key):
        return sum(case["rounds"][key] for case in draw)

    estimates = []
    for _ in range(samples):
        draw = rng.choices(cases, k=len(cases))
        stock = sum_rounds(draw, "stock")
        estimates.append(1 - sum_rounds(draw, policy) / stock)
    estimates.sort()
    return [estimates[round((samples - 1) * fraction)] for fraction in (0.025, 0.975)]


def evaluate(records, stock=None, *, bootstrap_samples=2000, seed=20261119):
    nonnegative_int(bootstrap_samples, "bootstrap_samples")
    grouped = {}
    for row in records:
        prompt = nonnegative_int(row["prompt_index"], "prompt_index")
        nonnegative_int(row["offset"], "offset")
        nonnegative_int(row["anchor"], "anchor")
        nonnegative_int(row["target_token"], "target_token")
        grouped.setdefault(prompt, []).append(row)

    references = load_stock_cases(stock) if stock is not None else {}
    if stock is not None and grouped.keys() - references.keys():
        raise ValueError("trace contains prompts absent from the stock reference")
    cases = [compare_prompt(prompt, grouped.get(prompt, []), references.get(prompt))
             for prompt in sorted(grouped.keys() | references.keys())]
    count = sum(case["verified_output_tokens"] for case in cases)
    if not count:
        raise ValueError("trace contains no verified output tokens")
    rounds = {policy: sum(case["rounds"][policy] for case in cases)
              for policy in ("stock", "lookahead", "oracle")}
    divergence = Counter({key: 0 for key in ("stock", "lookahead", "neither")})
    for case in cases:
        divergence.update(case["first_divergence"])
    rng = random.Random(seed)
    bootstrap_cases = [case for case in cases if case["rounds"]["stock"]]
    ci = {policy: paired_round_reduction(bootstrap_cases, policy, bootstrap_samples, rng)
          for policy in ("lookahead", "oracle")} if bootstrap_samples and len(bootstrap_cases) > 1 else {}
    return {
        "scope": "Replay of verified tokens at recorded model anchors. No timing or official score.",
        "stock_reference_passed": True if stock is not None else None,
        "prompts": len(cases),
        "verified_output_tokens": count,
        "rounds": rounds,
        "tokens_per_round": {policy: count / value for policy, value in rounds.items()},
        "round_reduction": {policy: 1 - rounds[policy] / rounds["stock"]
                            for policy in ("lookahead", "oracle")},
        "paired_by_prompt_round_reduction_95pct": ci,
        "first_divergence_on_matching_prefix": dict(divergence),
        "cases": cases,
    }


def evaluate_with_parity(records, stock, parity):
    """Report reference failures and replay only sets with matching live completions."""
    references = load_stock_cases(stock)
    checked = {}
    for case in parity["cases"]:
        prompt = nonnegative_int(case["prompt_index"], "parity prompt_index")
        if prompt in checked or type(case["same_shape"]) is not bool or type(case["target_equal"]) is not bool:
            raise ValueError(f"invalid parity record for prompt {prompt}")
        if case["target_equal"] and not case["same_shape"]:
            raise ValueError(f"inconsistent parity record for prompt {prompt}")
        checked[prompt] = case
    if checked.keys() != references.keys():
        raise ValueError("parity and stock reference must cover the same prompts")

    by_prompt = {prompt: [] for prompt in references}
    for record in records:
        by_prompt[record["prompt_index"]].append(record)
    matched = set()
    replay_errors = {}
    for prompt, case in checked.items():
        if case["same_shape"]:
            try:
                compare_prompt(prompt, by_prompt[prompt], references[prompt])
            except (KeyError, OverflowError, TypeError, ValueError) as error:
                replay_errors[prompt] = str(error)
            else:
                matched.add(prompt)

    def report(prompts):
        if not any(by_prompt[prompt] for prompt in prompts):
            return None
        return evaluate([row for row in records if row["prompt_index"] in prompts],
                        {"cases": [case for case in stock["cases"] if case["prompt_index"] in prompts]})

    return {
        "attempted_prompts": len(checked),
        "target_only_mismatch": sorted(p for p, c in checked.items() if c["same_shape"] and not c["target_equal"]),
        "stock_vs_trace_mismatch": sorted(p for p, c in checked.items() if not c["same_shape"]),
        "stock_replay_mismatch": replay_errors,
        "strict_target_parity": report({p for p in matched if checked[p]["target_equal"]}),
        "same_verify_shape": report(matched),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="UTF-8 all-anchor trace JSONL")
    parser.add_argument("--stock", type=Path, help="Live stock completion and verification counts JSON")
    parser.add_argument("--parity", type=Path, help="Live parity report from the trace driver")
    parser.add_argument("--output", type=Path, help="Write replay report here")
    args = parser.parse_args()
    try:
        reference = json.loads(args.stock.read_text(encoding="utf-8")) if args.stock else None
        records = load_trace(args.trace)
        if args.parity:
            if reference is None:
                parser.error("--parity requires --stock")
            parity = json.loads(args.parity.read_text(encoding="utf-8"))
            report = evaluate_with_parity(records, reference, parity)
        else:
            report = evaluate(records, reference)
    except (KeyError, OSError, OverflowError, TypeError, ValueError) as error:
        parser.exit(1, f"replay failed: {error}\n")
    result = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
