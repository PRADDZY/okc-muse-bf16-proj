"""Collect target-only, stock DFlash2 and one-token DFlash2 traces on a sandbox."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


PROMPTS = (
    "Write a Python function that merges overlapping half-open intervals. Include two boundary tests.",
    "Implement stable topological ordering of a dependency graph in Python. Explain how cycles are detected.",
    "Show a tiny SQL migration that splits a full name field into two nullable fields and can be rolled back.",
    "Review this Python loop: for i in range(len(items)): items.pop(i). Explain the bug and provide a fix.",
    "Write a Go function that reads lines from an io.Reader. It should propagate cancellation and read errors.",
    "Implement a Rust bounded queue with VecDeque. Show the behavior when it is full and empty.",
    "In TypeScript, model a successful fetch or typed error as a discriminated union and show how to narrow it.",
    "Write a shell function that prints paths to files larger than 1 MiB, handling filenames with spaces.",
    "Compare binary search over indexes with lower_bound. Apply both to a list containing repeated zeroes.",
    "Design a database lease that multiple workers can claim. Use a short transaction and explain expiration.",
    "A checksum comparison fails only at a buffer boundary. List three likely causes and how to test each.",
    "Write a Python serializer for records with integer IDs. Reject duplicate IDs and preserve input order.",
    "Explain why a slow consumer can cause memory growth in an asynchronous queue. Give a bounded design.",
    "Write unit tests for a retry helper, covering eventual success, a permanent error, and deadline expiry.",
    "Given integer timestamps in seconds, group them into nonoverlapping 5-minute bins and include empty bins.",
    "Sketch a REST endpoint for cursor-based pagination under concurrent inserts. Explain the cursor contents.",
)
FOLLOW_UPS = (
    ("Write the SQL for a table that stores a device's latest reading.",
     "A primary key on device_id ensures one current record per device.",
     "Add an atomic PostgreSQL upsert so an older reading cannot overwrite a newer one."),
    ("How would you implement a FIFO queue with two stacks?",
     "Push on an input stack and transfer to the output stack only when it is empty.",
     "Prove the amortized bound with a potential function and give a concrete example."),
    ("Describe a binary file with a four-byte big-endian length followed by UTF-8 bytes.",
     "A decoder can read the length first, validate it, and then read that many bytes.",
     "Write a Python decoder that accepts multiple concatenated records and distinguishes truncation from EOF."),
    ("Why should an API server expose a readiness probe?",
     "It lets a load balancer wait until the instance can handle requests.",
     "Sketch the probe state machine for startup, a lost database connection, and graceful shutdown."),
    ("How should a git-based backup handle deleted files?",
     "Add deletions explicitly and retain previous snapshots in history.",
     "Show a command sequence to restore just one old version to a temporary directory."),
    ("We store items as (priority, timestamp, ID) in a heap.",
     "Lexicographic ordering gives priority first and a deterministic tie break.",
     "Show a safe decrease-key implementation using lazy invalidation and analyze its memory."),
    ("When can a Bloom filter return a false positive?",
     "It happens when unrelated inserts set all the queried bit positions.",
     "Give a concrete small example and show how to estimate the false-positive rate."),
    ("Review an HTTP cache keyed only by URL.",
     "It can mix variants with different request headers.",
     "Propose a representation for Vary and show two requests that should have different keys."),
)


def request(port, endpoint, body=None, timeout=120):
    data = None if body is None else json.dumps(body).encode()
    req = Request(f"http://127.0.0.1:{port}/{endpoint}", data=data,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        raw = response.read()
    return json.loads(raw) if raw else None


@contextmanager
def launch(args, label, extra, trace_path=None):
    log = args.output / f"{label}.log"
    command = [sys.executable, "-m", "sglang.launch_server", "--model-path", args.target,
               "--host", "127.0.0.1", "--port", str(args.port), "--dtype", "bfloat16",
               "--context-length", "8192", "--mem-fraction-static", "0.80",
               "--max-running-requests", "1", "--disable-overlap-schedule", "--disable-cuda-graph",
               "--disable-radix-cache", "--skip-server-warmup", "--random-seed", "1234", *extra]
    env = dict(os.environ)
    env.pop("SGLANG_LOOKAHEAD_TRACE_FILE", None)
    if trace_path:
        env["SGLANG_LOOKAHEAD_TRACE_FILE"] = str(trace_path)
    with log.open("wb") as stream:
        server = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                  env=env, start_new_session=True)
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"{label} exited {server.returncode}. See {log}.")
                try:
                    request(args.port, "health", timeout=2)
                    break
                except (URLError, TimeoutError):
                    time.sleep(2)
            else:
                raise TimeoutError(f"{label} startup timed out. See {log}.")
            yield
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait(timeout=10)


def generate(args, input_ids, index, label):
    started = time.monotonic()
    res = request(args.port, "generate", {"rid": f"{label}-{index}", "input_ids": input_ids,
                  "sampling_params": {"temperature": 0, "max_new_tokens": args.tokens,
                                      "no_stop_trim": True},
                  "return_logprob": False}, timeout=240)
    meta = res["meta_info"]
    tokens = res["output_ids"]
    if not tokens or meta["completion_tokens"] != len(tokens):
        raise RuntimeError(f"{label} {index}: unexpected token count")
    finish = meta["finish_reason"]["type"]
    if finish not in ("length", "stop"):
        raise RuntimeError(f"{label} {index}: unexpected finish reason {finish}")
    verify_ct = meta.get("spec_verify_ct", 0 if len(tokens) == 1 else None)
    return {"prompt_index": index, "output_ids": tokens, "verify_ct": verify_ct,
            "seconds": time.monotonic() - started, "finish": finish}


def capture(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    single = [[{"role": "user", "content": question}] for question in PROMPTS]
    multi = [[{"role": "user", "content": question}, {"role": "assistant", "content": answer},
              {"role": "user", "content": follow_up}] for question, answer, follow_up in FOLLOW_UPS]
    conversations = [case for index, case in enumerate(single)
                     for case in ([case, multi[index // 2]] if index % 2 == 0 else [case])]
    cases = [tokenizer.apply_chat_template(case, add_generation_prompt=True, tokenize=True,
                                          return_dict=False, enable_thinking=False)
             for case in conversations[:args.cases]]
    trace = args.output / "trace.jsonl"
    stock = args.output / "stock.json"
    serial_path = args.output / "serial.json"
    parity_path = args.output / "parity.json"
    baseline = args.output / "target.json"
    if any(path.exists() for path in (trace, stock, serial_path, parity_path, baseline)):
        raise RuntimeError("Use a fresh output directory so trace offsets cannot be duplicated.")
    spec_args = ["--speculative-algorithm", "DFLASH", "--speculative-draft-model-path", args.draft,
                 "--speculative-num-draft-tokens", "8", "--speculative-draft-attention-backend", "fa3"]
    if args.target_reference:
        target_cases = json.loads(args.target_reference.read_text(encoding="utf-8"))["cases"]
        if [case["prompt_index"] for case in target_cases] != list(range(len(cases))):
            raise ValueError("The target reference must contain each requested prompt in order.")
        if any(not 1 <= len(case["output_ids"]) <= args.tokens or
               (case["finish"] == "length" and len(case["output_ids"]) != args.tokens)
               for case in target_cases):
            raise ValueError("The target reference must have the same output token limit.")
    else:
        target_cases = []
        with launch(args, "target", []):
            for index, input_ids in enumerate(cases):
                target_cases.append(generate(args, input_ids, index, "target"))
                print(f"Target {index + 1}/{len(cases)}", flush=True)
    baseline.write_text(json.dumps({"cases": target_cases}), encoding="utf-8")
    stock_cases, serial_cases, parity_cases = [], [], []
    with launch(args, "dflash", spec_args, trace):
        for index, input_ids in enumerate(cases):
            reference = target_cases[index]["output_ids"]
            ordinary = generate(args, input_ids, index, "stock-normal")
            serial = generate(args, input_ids, index, "lookahead-trace")
            if ordinary["verify_ct"] is None or serial["verify_ct"] != len(serial["output_ids"]) - 1:
                raise RuntimeError(f"Prompt {index}: missing verification counters or invalid one-token trace.")
            same_shape = ordinary["output_ids"] == serial["output_ids"]
            target_equal = same_shape and ordinary["output_ids"] == reference
            parity_cases.append({"prompt_index": index, "same_shape": same_shape, "target_equal": target_equal})
            stock_cases.append(ordinary)
            serial_cases.append(serial)
            stock.write_text(json.dumps({"cases": stock_cases}), encoding="utf-8")
            serial_path.write_text(json.dumps({"cases": serial_cases}), encoding="utf-8")
            parity_path.write_text(json.dumps({"cases": parity_cases}), encoding="utf-8")
            print(f"DFlash {index + 1}/{len(cases)}: {len(serial['output_ids'])} tokens, "
                  f"{ordinary['verify_ct']} stock rounds, {serial['verify_ct']} trace rounds, "
                  f"target_equal={target_equal}, same_shape={same_shape}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-reference", type=Path,
                        help="Reuse a target.json from the same models, prompts and token budget")
    parser.add_argument("--cases", type=int, choices=range(1, len(PROMPTS) + len(FOLLOW_UPS) + 1), default=24)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--port", type=int, default=30000)
    args = parser.parse_args()
    if args.tokens < 2:
        parser.error("--tokens must be at least 2")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    capture(args)


if __name__ == "__main__":
    main()
