"""Measure a running llama.cpp server on loopback with synthetic prompts."""

import argparse
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def completion(url, prompt, max_tokens, fixed_length):
    body = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": False,
        "ignore_eos": fixed_length,
        "stream": True,
    }
    request = urllib.request.Request(
        url + "/completion",
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    started = time.perf_counter()
    first_text = None
    chunks = []
    final = None
    with urllib.request.urlopen(request, timeout=120) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            content = event.get("content")
            if content:
                if first_text is None:
                    first_text = time.perf_counter()
                chunks.append(content)
            if event.get("stop"):
                final = event
                break
    if final is None or first_text is None or not final.get("timings"):
        raise RuntimeError("completion did not return text and final timings")
    return {
        "max_output_tokens": max_tokens,
        "forced_output_length": fixed_length,
        "first_text_ms": round((first_text - started) * 1000, 3),
        "client_total_ms": round((time.perf_counter() - started) * 1000, 3),
        "timings": final["timings"],
        "stop_type": final.get("stop_type"),
        "text": "".join(chunks),
    }


def chat_prompt(user_text):
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def benchmark_concurrency(url):
    prompts = [
        chat_prompt(
            f"Summarize note {label}.\n"
            + "A request waits for a turn to use the processor.\n" * 24
        )
        for label in ("A", "B", "C", "D")
    ]
    runs = []
    for clients in (1, 2, 4):
        with ThreadPoolExecutor(max_workers=clients) as pool:
            for repeat in range(4):
                ready = threading.Barrier(clients + 1)

                def send(prompt):
                    ready.wait(timeout=10)
                    return completion(url, prompt, 32, True)

                jobs = [pool.submit(send, prompt) for prompt in prompts[:clients]]
                started = time.perf_counter()
                ready.wait(timeout=10)
                samples = [job.result() for job in jobs]
                duration = time.perf_counter() - started
                if any(s["timings"]["predicted_n"] != 32 or s["timings"]["cache_n"] != 0
                       for s in samples):
                    raise RuntimeError("concurrency probe requires 32 outputs and no cached prompt tokens")
                runs.append({
                    "clients": clients,
                    "repeat": repeat,
                    "warmup": repeat == 0,
                    "generated_tokens": clients * 32,
                    "group_ms": round(duration * 1000, 3),
                    "throughput_tok_s": round(clients * 32 / duration, 3),
                    "requests": samples,
                })
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--concurrent", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    # Ignore proxy settings for the local benchmark.
    urllib.request.install_opener(
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
    )
    if args.concurrent:
        runs = benchmark_concurrency(url)
        args.out.write_text(json.dumps(runs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return
    probe_prompt = chat_prompt("请用两句话解释什么是大模型推理。")
    completion(url, probe_prompt, 8, True)
    samples = [{"case": "natural_stop", **completion(url, probe_prompt, 96, False)}]

    # Fix output length to isolate how longer inputs affect each phase.
    # Record token counts from the engine instead of assuming a word-to-token ratio.
    prompts = {
        label: chat_prompt(
            "Summarize the following notes briefly.\n"
            + "A request waits for a turn to use the processor.\n" * repetitions
            + "The model reads the prompt, then writes the reply one token at a time."
        )
        for label, repetitions in (("short", 0), ("medium", 24), ("long", 72))
    }
    for label, prompt in prompts.items():
        samples.append({"case": label, "warmup": True, **completion(url, prompt, 32, True)})
    for repeat in range(1, 4):
        for label, prompt in prompts.items():
            samples.append({
                "case": label,
                "repeat": repeat,
                **completion(url, prompt, 32, True),
            })
    args.out.write_text(
        json.dumps(samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
