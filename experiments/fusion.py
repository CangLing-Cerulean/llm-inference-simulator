"""Paired V4 workloads, independent trace checks and native trial summaries."""
import argparse
import csv
import hashlib
import random
import statistics as st
import subprocess
import tempfile
from pathlib import Path
from acceptance import verify, read, percentile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/final/fusion"
SCENES = ("dense", "mixed", "tight", "long_wait")
MODES = (("maximum", "fifo"), ("maximum", "backfill"), ("maximum", "predicted-short"),
         ("maximum", "greedy"), ("maximum", "qubo"), ("oracle", "fifo"), ("oracle", "short"))


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generate(scene, seed):
    rng = random.Random(seed)
    jobs = []
    t = 0
    for i in range(72):
        long = rng.random() < .25
        if scene == "dense":
            prompt, output = rng.randint(16, 80), rng.randint(8, 48)
        elif scene == "long_wait":
            long = i % 9 == 1
            prompt, output = (400, 120) if long else (24, 12)
        elif long:
            prompt, output = rng.randint(260, 480), rng.randint(56, 120)
        else:
            prompt, output = rng.randint(16, 64), rng.randint(8, 40)
        jobs.append((t, prompt, output, 128))
        t += rng.randint(0, 800 if scene == "dense" else 6000)
    return jobs


def trial(exe, folder, source, cap, kv, mode, profile=None):
    command = [exe, "--workload", source, "--policy", "continuous", "--kv", str(cap),
               "--kv-policy", kv, "--admission", mode, "--batch", "8", "--step-tokens",
               "512", "--prefill-chunk", "128", "--quiet-trace", "--out", folder]
    if profile:
        command.extend(["--timing-profile", profile])
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, timeout=60)
    rows, items, diag = [read(folder / f"{name}.csv") for name in ("summary", "requests", "diagnostics")]
    verify(folder, rows, items, diag, True)
    jobs = [(int(r["arrival_us"]), int(r["input_tokens"]), int(r["output_tokens"])) for r in items]
    expected = [tuple(map(int, row.split(",")[:3])) for row in source.read_text().splitlines()]
    assert jobs == expected
    latency = [int(r["finished_us"]) - int(r["arrival_us"]) for r in items]
    wait = [int(r["admitted_us"]) - int(r["arrival_us"]) for r in items]
    steps = read(folder / "steps.csv")
    area = sum(int(r["kv_peak_tokens"]) * (int(r["end_us"]) - int(r["start_us"])) for r in steps)
    row = rows[0]
    return dict(kv=kv, admission=mode, tok_s=float(row["throughput_tok_s"]),
                mean_ms=float(row["mean_latency_ms"]), p95_ms=percentile(latency, 95) / 1000,
                ttft_ms=float(row["mean_ttft_ms"]), tpot_ms=float(row["mean_tpot_ms"]),
                max_wait_ms=max(wait) / 1000, peak_kv=int(row["peak_kv_tokens"]),
                weighted_step_peak_pct=100 * area / (cap * int(row["makespan_us"])))


def simulation(exe, output):
    records, summaries, calibrated = [], [], []
    with tempfile.TemporaryDirectory(dir=output) as temp:
        folder = Path(temp)
        source = folder / "stream.csv"
        for scene in SCENES:
            cap = 800 if scene in ("tight", "long_wait") else 3072
            for seed in range(300, 330):
                jobs = generate(scene, seed)
                source.write_text("".join(",".join(map(str, job)) + "\n" for job in jobs), encoding="ascii")
                identity = hashlib.sha256(source.read_bytes()).hexdigest()
                for kv, mode in MODES:
                    row = trial(exe, folder, source, cap, kv, mode)
                    records.append(dict(scene=scene, seed=seed, cap=cap, workload_sha256=identity, **row))
                    if seed == 300:
                        profile = ROOT / "results/final/calibration/coefficients.txt"
                        calibrated.append(dict(scene=scene, seed=seed, cap=cap,
                                               **trial(exe, folder, source, cap, kv, mode, profile)))
            for kv, mode in MODES:
                def group(name):
                    return [r for r in records if r["scene"] == scene and r["kv"] == kv and r["admission"] == name]
                rows, baseline = group(mode), group("fifo")
                assert len(rows) == len(baseline) == 30
                assert all(r["workload_sha256"] == b["workload_sha256"] for r, b in zip(rows, baseline))
                summary = dict(scene=scene, kv=kv, admission=mode, n=len(rows))
                for key in ("tok_s", "mean_ms", "p95_ms", "ttft_ms", "tpot_ms", "max_wait_ms",
                            "peak_kv", "weighted_step_peak_pct"):
                    summary[key] = round(st.median(r[key] for r in rows), 4)
                    summary[key + "_delta_pct"] = round(st.median(
                        100 * (r[key] / b[key] - 1) for r, b in zip(rows, baseline)), 4)
                summary["latency_wins"] = sum(r["mean_ms"] < b["mean_ms"] for r, b in zip(rows, baseline))
                summaries.append(summary)
            print("Verified", scene, flush=True)
    save(output / "trials.csv", records)
    save(output / "summary.csv", summaries)
    save(output / "calibrated.csv", calibrated)


def native(output):
    trials = read(output / "fusion.csv")
    assert len(trials) == 125
    rows = []
    for policy in ("fcfs", "static", "fifo", "backfill", "predicted-short"):
        rates, delays, long_delays = [], [], []
        for repeat in range(5):
            items = [r for r in trials if r["policy"] == policy and int(r["repeat"]) == repeat]
            assert [int(r["request"]) for r in items] == [1, 2, 3, 4, 5]
            assert [int(r["output"]) for r in items] == [8, 32, 8, 8, 8]
            assert len({r["wall_us"] for r in items}) == 1
            assert all(0 < int(r["peak_kv"]) <= int(r["peak_reserved"]) <= int(r["kv_limit"])
                       and 0 < int(r["ttft_us"]) <= int(r["wall_us"]) for r in items)
            if policy in ("fifo", "backfill"):
                assert (int(items[2]["admitted_us"]) == 0) == (policy == "backfill")
            rates.append(64e6 / int(items[0]["wall_us"]))
            delays.append(st.mean(int(r["ttft_us"]) for r in items) / 1000)
            long_delays.append(int(items[1]["ttft_us"]) / 1000)
        rows.append(dict(policy=policy, n=5, tok_s=round(st.median(rates), 3),
                         mean_ttft_ms=round(st.median(delays), 3), long_ttft_ms=st.median(long_delays)))
    save(output / "native_summary.csv", rows)
    print(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=ROOT / "build/llm_sim.exe")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    native(args.out)
    if not args.native_only:
        simulation(args.exe.resolve(), args.out)
