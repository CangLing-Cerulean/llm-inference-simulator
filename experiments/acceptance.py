"""Run the course acceptance matrix and independently check exported metrics."""

import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from calibrate import percentile, read, write

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "scheduling-v2"
DEVELOPMENT = range(42, 47)
VALIDATION = range(200, 210)
FIXED_CHUNK = {"light": 0, "burst": 64, "mixed": 128}
POLICIES = ("fcfs", "static", "continuous")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(condition, detail):
    if not condition:
        raise AssertionError(detail)


def close(actual, expected, label):
    checked(abs(float(actual) - expected) <= 0.000001, (label, actual, expected))


def verify(folder, rows, requests, diagnostics, traced):
    def grouped(filename):
        data = defaultdict(list)
        for entry in read(folder / filename):
            data[entry["scenario"], entry["policy"]].append(entry)
        return data

    breakdown = grouped("gaps.csv")
    if traced:
        all_steps = grouped("steps.csv")
        all_events = grouped("events.csv")
        all_decisions = grouped("decisions.csv")
    by_group = defaultdict(list)
    for request in requests:
        by_group[request["scenario"], request["policy"]].append(request)
    for row in rows:
        key = (row["scenario"], row["policy"])
        items = by_group[key]
        checked(len(items) == int(row["requests"]), ("request count", key))
        checked(len({r["id"] for r in items}) == len(items), ("duplicate ID", key))
        vectors = [[int(r[field]) for r in items] for field in
                   ("arrival_us", "admitted_us", "first_token_us", "finished_us", "output_tokens")]
        arrivals, admitted, first, end, output = vectors
        checked(all(a <= b <= c <= d for a, b, c, d in zip(arrivals, admitted, first, end)), ("order", key))
        if key[1] == "fcfs":
            order = sorted(range(len(items)), key=arrivals.__getitem__)
            checked(all(end[a] <= admitted[b] for a, b in zip(order, order[1:])), ("FCFS", key))
        gaps_by_id = {r["id"]: r for r in breakdown[key]}
        checked(len(gaps_by_id) == len(items), ("missing gap rows", key))
        for r in items:
            parts = gaps_by_id[r["id"]]
            durations = [int(v) for k, v in parts.items() if k.endswith("_us")]
            checked(min(durations) >= 0 and sum(durations) == int(r["finished_us"]) - int(r["first_token_us"]),
                    ("unaccounted gap", parts))
            checked(parts["other_prefill_us"] == r["prefill_between_tokens_us"], ("gap field", r))
        span = max(end) - min(arrivals)
        ttft = [b - a for a, b in zip(arrivals, first)]
        latency = [b - a for a, b in zip(arrivals, end)]
        tpot = [(b - a) / (n - 1) for a, b, n in zip(first, end, output) if n > 1]
        prefill_gaps = [int(r["prefill_between_tokens_us"]) / (n - 1)
                        for r, n in zip(items, output) if n > 1]
        for field, value in dict(
            makespan_us=span, generated_tokens=sum(output), throughput_tok_s=sum(output) * 1e6 / span,
            mean_ttft_ms=statistics.mean(ttft) / 1000, p95_ttft_ms=percentile(ttft, 95) / 1000,
            mean_latency_ms=statistics.mean(latency) / 1000, p99_latency_ms=percentile(latency, 99) / 1000,
            mean_queue_ms=statistics.mean(b - a for a, b in zip(arrivals, admitted)) / 1000,
            mean_prefill_service_ms=statistics.mean(int(r["prefill_service_us"]) for r in items) / 1000,
            tpot_samples=len(tpot),
        ).items():
            close(row[field], value, (key, field))
        if tpot:
            close(row["mean_tpot_ms"], statistics.mean(tpot) / 1000, (key, "TPOT"))
            close(row["mean_prefill_per_output_gap_ms"], statistics.mean(prefill_gaps) / 1000, (key, "Prefill gap"))
        else:
            checked(not row["mean_tpot_ms"], ("unexpected TPOT", key))
        cap = int(row["kv_capacity"])
        checked(0 <= int(row["peak_kv_tokens"]) <= int(row["peak_reserved_tokens"]) <= cap, ("KV", key))
        if not traced:
            continue
        steps, events = all_steps[key], all_events[key]
        metrics = next(d for d in diagnostics if (d["scenario"], d["policy"]) == key)
        checked(max(int(s["kv_peak_tokens"]) for s in steps) == int(row["peak_kv_tokens"]), "KV peak")
        checked(max(int(s["kv_reserved_tokens"]) for s in steps) == int(row["peak_reserved_tokens"]), "reservation peak")
        decisions = all_decisions[key]
        checked(len(decisions) == len(steps) == int(metrics["rounds"]), ("decision count", key))
        checked(sum(int(d["live_limit"]) < int(row["batch_limit"]) for d in decisions)
                == int(metrics["reduced_limit_rounds"]), ("trigger count", key))
        # At each phase boundary keep independent prefix sums, including time while paused.
        prefill_clock = decode_clock = 0
        clocks = {}
        own_decode, replay, service = defaultdict(int), defaultdict(int), defaultdict(int)
        first_by_id = {r["id"]: int(r["first_token_us"]) for r in items}
        for step, decision in zip(steps, decisions):
            d = step["decode_ids"].split("|") if step["decode_ids"] else []
            p = step["prefill_ids"].split("|") if step["prefill_ids"] else []
            checked(len(set(d + p)) == len(d + p) <= int(row["batch_limit"]), ("batch capacity", step))
            checked(len(d) + int(step["prefill_tokens"]) <= int(row["step_budget"]), ("round budget", step))
            checked(step["start_us"] == decision["start_us"] and
                    int(step["prefill_tokens"]) <= int(decision["prefill_budget"]), ("prefill budget", step))
            checked(int(step["end_us"]) - int(step["start_us"]) == int(step["decode_us"]) + int(step["prefill_us"]),
                    ("step time", step))
            decode, prefill = int(step["decode_us"]), int(step["prefill_us"])
            finish = int(step["end_us"])
            decode_clock += decode
            clocks[finish - prefill] = prefill_clock, decode_clock
            prefill_clock += prefill
            clocks[finish] = prefill_clock, decode_clock
            for id in d:
                own_decode[id] += decode
            for id in p:
                service[id] += prefill
                if finish > first_by_id[id]:
                    replay[id] += prefill
        for r in items:
            id = r["id"]
            begin, finish = first_by_id[id], int(r["finished_us"])
            pf = clocks[finish][0] - clocks[begin][0]
            dec = clocks[finish][1] - clocks[begin][1]
            expected = dict(own_decode_us=own_decode[id], other_decode_us=dec-own_decode[id],
                            other_prefill_us=pf-replay[id], replay_us=replay[id],
                            planning_us=finish-begin-pf-dec)
            checked(int(r["prefill_service_us"]) == service[id], ("service", r))
            checked(all(int(gaps_by_id[id][k]) == v for k, v in expected.items()), (r, expected))
        tokens = defaultdict(list)
        cached = defaultdict(int)
        active = set()
        completed = set()
        request_data = {r["id"]: r for r in items}
        previous_time = -1
        for event in events:
            id, action = event["id"], event["event"]
            timestamp, count = int(event["time_us"]), int(event["tokens"])
            checked(previous_time <= timestamp, ("event order", event))
            previous_time = timestamp
            item = request_data[id]
            if action in ("admit", "resume"):
                checked(id not in active and id not in completed and timestamp >= int(item["arrival_us"]), event)
                active.add(id)
                checked(len(active) <= int(row["batch_limit"]), ("active limit", event))
            elif action == "pause":
                checked(cached.pop(id, 0) == count, event)
                active.remove(id)
            elif action in ("prefill", "decode"):
                checked(id in active and count > 0 and (action != "decode" or count == 1), event)
                cached[id] += count
            elif action == "token":
                checked(id in active and count == len(tokens[id]) + 1, event)
                checked(cached[id] == int(item["input_tokens"]) + count - 1, event)
                tokens[id].append(timestamp)
            elif action == "finish":
                checked(count == int(item["output_tokens"]) == len(tokens[id]), event)
                checked(timestamp == int(item["finished_us"]) and timestamp == tokens[id][-1], event)
                cached.pop(id)
                active.remove(id)
                completed.add(id)
            else:
                raise ValueError(action)
            checked(sum(cached.values()) == int(event["kv_used"]) <= int(event["kv_reserved"]) <= cap, event)
        checked(set(request_data) == completed and not active and not cached, "all requests release KV")
        for id, observed in tokens.items():
            checked(observed[0] == int(request_data[id]["first_token_us"]), ("first token", id))
        gaps = [b-a for times in tokens.values() for a, b in zip(times, times[1:])]
        if gaps:
            close(row["max_inter_token_gap_ms"], max(gaps) / 1000, "max gap")
            close(metrics["p99_gap_ms"], percentile(gaps, 99) / 1000, "p99 gap")


def peak_working_set(process):
    if os.name != "nt":
        return ""

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in
            ("peak", "working", "paged_peak", "paged", "nonpaged_peak", "nonpaged", "pagefile", "pagefile_peak")
        ]

    api = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    api.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    api.restype = ctypes.c_int
    counters = Counters(cb=ctypes.sizeof(Counters))
    return counters.peak if api(int(process._handle), ctypes.byref(counters), counters.cb) else ""


def workload(path, requests, scale=1):
    write(path, [dict(arrival_us=round(int(r["arrival_us"]) * scale),
                      input_tokens=int(r["input_tokens"]), output_tokens=int(r["output_tokens"]),
                      max_output_tokens=256) for r in requests])


def validate_matrix(folder):
    rows = [(int(r["i"]), int(r["j"]), float(r["q"])) for r in read(folder / "matrix.csv")]
    names = [r["variable"] for r in read(folder / "variables.csv")]
    problem = read(folder / "problem.csv")
    n = len(problem)
    costs = [(1, int(r["tokens"]), int(r["kv"])) for r in problem]
    capacities = [[int(problem[0][f"{resource}{b}"]) for resource in ("slots", "tokens", "kv")] for b in range(2)]
    weight_penalty = 1 + sum(float(r["reward"]) for r in problem)
    constant = weight_penalty * sum(x*x for cap in capacities for x in cap)
    close(problem[0]["constant"], constant, "QUBO constant")
    close(problem[0]["penalty"], weight_penalty, "QUBO penalty")
    selected = sum(1 << (2*i+int(r["assignment"])) for i, r in enumerate(problem) if int(r["assignment"]) >= 0)
    values = []
    for mask in range(1 << (2*n)):
        bits = [(mask >> index) & 1 for index in range(2*n)] + [0] * (len(names) - 2*n)
        expected = -sum(float(r["reward"]) * (bits[2*i] + 0.5 * bits[2*i+1]) for i, r in enumerate(problem))
        penalty = sum(bits[2*i] * bits[2*i+1] for i in range(n))
        for batch in range(2):
            demand = [sum(bits[2*i + batch] * costs[i][r] for i in range(n)) for r in range(3)]
            for resource, (cap, used) in enumerate(zip(capacities[batch], demand)):
                penalty += max(0, used - cap) ** 2
                slack = max(0, cap - used)
                prefix = f"slack_b{batch}_r{resource}_w"
                columns = [(int(name.removeprefix(prefix).split("_")[0]), i)
                           for i, name in enumerate(names) if name.startswith(prefix)]
                for weight, index in sorted(columns, reverse=True):
                    if weight <= slack:
                        bits[index] = 1
                        slack -= weight
                checked(slack == 0, "slack cannot represent residual")
        q = math.fsum([constant] + [v for i,j,v in rows if bits[i] and bits[j]])
        checked(math.isclose(q, expected + weight_penalty * penalty, abs_tol=1e-5),
                ("QUBO energy mismatch", mask, q))
        if mask == selected:
            checked(penalty == 0, "infeasible scheduler choice")
            close(problem[0]["energy"], expected, "selected energy")
        values.append(dict(mask=mask, feasible=int(penalty == 0), objective=expected, energy=q))
    best = min(values, key=lambda x: x["energy"])
    checked(best["feasible"], best)
    if folder.name == "qubo":
        checked(n == 3 and best["objective"] == -10.5, best)
    else:
        checked(n == 6, ("expected full planning window", n))
        selected_ids = [r["id"] for r in problem if r["assignment"] == "0"]
        events = read(folder.parents[1] / "qubo_trace/events.csv")
        admissions = [e["id"] for e in events if e["event"] == "admit" and e["time_us"] == problem[0]["time_us"]]
        checked(selected_ids and admissions[:len(selected_ids)] == selected_ids, ("dispatch mismatch", problem))
    write(folder / "exact.csv", values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", default=ROOT / "build" / "llm_sim.exe", type=Path)
    parser.add_argument("--out", default=ROOT / "results" / "final" / "simulation", type=Path)
    args = parser.parse_args()
    exe, output = args.exe.resolve(), args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    all_rows, evidence = [], []

    def execute(case, flags, directory=None, traced=True, measure_peak=False):
        directory = directory or scratch / ("traced" if traced else "summary")
        command = [str(exe), *map(str, flags), "--out", str(directory)]
        if traced:
            command.append("--quiet-trace")
        start = time.perf_counter()
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
            stdout, stderr = proc.communicate(timeout=60)
            checked(proc.returncode == 0, (command, stdout, stderr))
            peak = peak_working_set(proc) if measure_peak else ""
        elapsed = time.perf_counter() - start
        rows = read(directory / "summary.csv")
        items = read(directory / "requests.csv")
        diagnostic = read(directory / "diagnostics.csv")
        lengths = read(directory / "lengths.csv")
        verify(directory, rows, items, diagnostic, traced)
        for row, extra in zip(rows, diagnostic):
            checked((row["scenario"], row["policy"]) == (extra["scenario"], extra["policy"]), "diagnostics row")
            group = (row["scenario"], row["policy"])
            inputs = "\n".join(",".join(r[k] for k in ("arrival_us", "input_tokens", "output_tokens"))
                               for r in items if (r["scenario"], r["policy"]) == group)
            pairs = [(int(r["prediction"]), int(r["actual"])) for r in lengths
                     if (r["scenario"], r["policy"]) == group]
            all_rows.append(dict(case=case, traced=int(traced), **row, **{k: v for k, v in extra.items() if k not in row},
                                 wall_s=f"{elapsed:.6f}", peak_bytes=peak,
                                 prediction_mae=statistics.mean(abs(p-a) for p,a in pairs),
                                 underestimated_rate=statistics.mean(p<a for p,a in pairs),
                                 workload_sha256=hashlib.sha256(inputs.encode()).hexdigest()))
        return rows, items

    with tempfile.TemporaryDirectory(prefix="llm-check-", dir=output) as name:
        scratch = Path(name)
        execute("baseline", ["--seed", 42], output / "baseline", traced=False)
        execute("demo", ["--scenario", "demo"], output / "demo", traced=True)
        for folder, files in [("baseline", ("summary.csv", "requests.csv")),
                              ("demo", ("summary.csv", "requests.csv", "steps.csv"))]:
            for file in files:
                reference = BASE / folder / file
                if reference.is_file():
                    checked(digest(output / folder / file) == digest(reference), ("baseline drift", file))
        execute("demo_hand", ["--scenario", "demo", "--batch", 2, "--kv", 11, "--step-tokens", 10],
                output / "demo_hand", traced=True)
        one, _ = execute("limit_one", ["--batch", 1])
        for start in range(0, len(one), 3):
            series = one[start:start+3]
            checked(len({r["throughput_tok_s"] for r in series}) == 1, ("batch 1 equivalence", series))

        custom = scratch / "scaled.csv"
        for seed in (42, *VALIDATION):
            _, requests = execute("baseline", ["--seed", seed])
            for scenario in ("light", "burst", "mixed"):
                same = [r for r in all_rows[-9:] if r["scenario"] == scenario]
                checked(len({r["workload_sha256"] for r in same}) == 1, ("same input across policies", scenario))
            mixed = [r for r in requests if r["scenario"] == "mixed" and r["policy"] == "continuous"]
            for batch in (1, 4, 8, 12, 16, 24):
                for kv in (4096, 8192, 16384):
                    execute("capacity", ["--scenario", "mixed", "--policy", "continuous", "--seed", seed,
                                         "--batch", batch, "--kv", kv])
            for scale in (0.5, 1, 2):
                workload(custom, mixed, scale)
                execute(f"arrival_{scale}", ["--workload", custom])

        for seed in (*DEVELOPMENT, *VALIDATION):
            for scenario in ("mixed", "burst", "light"):
                shared = ["--scenario", scenario, "--policy", "continuous", "--seed", seed]
                for chunk in (0, 64, 128, 256, 512):
                    execute("chunk", [*shared, "--prefill-chunk", chunk])
                for mode in ("prefill", "batch", "both"):
                    flags = [*shared, "--adaptive", mode]
                    if mode == "batch":
                        flags += ["--prefill-chunk", FIXED_CHUNK[scenario]]
                    execute(f"adaptive_{mode}", flags)
            for kv_strategy in ("oracle", "maximum", "dynamic", "predicted"):
                shared = ["--scenario", "mixed", "--seed", seed, "--policy", "continuous",
                          "--kv", 2048, "--prefill-chunk", 128, "--kv-policy", kv_strategy]
                detail = output / f"kv_{kv_strategy}" if seed == 42 else None
                execute(f"kv_{kv_strategy}", shared, detail)
                if detail:
                    errors = [(abs(int(r["prediction"]) - int(r["actual"])),
                               int(r["prediction"]) < int(r["actual"])) for r in read(detail / "lengths.csv")]
                    evidence.append(dict(case=f"kv_{kv_strategy}", prediction_mae=statistics.mean(x for x, _ in errors),
                                         underestimated=statistics.mean(y for _, y in errors)))
            for admission in ("greedy", "qubo"):
                for charge in (False, True):
                    flags = ["--scenario", "mixed", "--seed", seed, "--policy", "continuous",
                             "--kv-policy", "maximum", "--admission", admission, "--kv", 4096]
                    if charge:
                        flags += ["--charge-planning"]
                    elif seed == 42 and admission == "qubo":
                        flags += ["--dump-qubo", output / "runtime-qubo"]
                    trace_folder = output / "qubo_trace" if "--dump-qubo" in flags else None
                    execute(f"{admission}_{'charged' if charge else 'raw'}", flags, trace_folder)

        for count in (1000, 10000):
            execute(f"scale_{count}", ["--scenario", "mixed", "--count", count], traced=False, measure_peak=True)
        extreme = [{"arrival_us": i*500, "input_tokens": 1200 if i in (0, 60) else 36,
                    "output_tokens": 160 if i in (0, 60) else 16} for i in range(120)]
        for scale in (0, 1):
            workload(custom, extreme, scale)
            for admission in ("fifo", "greedy", "qubo"):
                execute(f"extreme_{scale}_{admission}", ["--workload", custom, "--policy", "continuous",
                        "--kv", 2048, "--prefill-chunk", 64, "--kv-policy", "predicted",
                        "--admission", admission], output / f"extreme_{scale}_{admission}", traced=True)

        bad = scratch / "bad.csv"
        zero = scratch / "zero.csv"
        zero.write_text("0,1,2,0\n", encoding="utf-8")
        bad.write_text("arrival_us,input_tokens,output_tokens\n0,nan,20\n", encoding="utf-8")
        for flags in (["--workload", str(bad)], ["--workload", str(zero)], ["--batch", "0"], ["--kv", "-1"],
                      ["--scenario", "mixed", "--kv", "1"], ["--step-tokens", "1"],
                      ["--kv", "99999999999999999999999"], ["--timing-profile", str(bad)]):
            check = subprocess.run([str(exe), *flags], capture_output=True, text=True, timeout=10)
            checked(check.returncode != 0 and "error:" in check.stderr, ("invalid input accepted", flags))
        if (ROOT / "results" / "final" / "calibration" / "coefficients.txt").exists():
            profile = ROOT / "results" / "final" / "calibration" / "coefficients.txt"
            execute("calibrated_demo", ["--scenario", "demo", "--timing-profile", profile],
                    output / "calibrated_demo", traced=True)

        subprocess.run([str(exe), "--dump-qubo", str(output / "qubo")], check=True, timeout=10)
        validate_matrix(output / "qubo")
        validate_matrix(output / "runtime-qubo/mixed-continuous")
        reuse = scratch / "reuse"
        for mode in (["--quiet-trace"], []):
            subprocess.run([str(exe), "--scenario", "demo", "--out", reuse, *mode],
                           check=True, stdout=subprocess.DEVNULL, timeout=10)
        for file in ("decisions.csv", "steps.csv", "events.csv"):
            checked(not (reuse/file).exists() and (reuse/"previous-trace-1"/file).exists(), ("stale trace", file))
        checked(any(int(r["reduced_limit_rounds"]) for r in all_rows if r["case"] == "adaptive_batch"),
                "adaptive admission never fired")

    write(output / "matrix.csv", all_rows)
    write(output / "prediction.csv", evidence)
    (output / "manifest.json").write_text(json.dumps(dict(exe_sha256=digest(exe), platform=platform.platform(),
        python=platform.python_version(), cases=len(all_rows), dev=list(DEVELOPMENT), validation=list(VALIDATION),
        traced=sum(r["traced"] for r in all_rows), fixed_chunk=FIXED_CHUNK, target_gap_us=2000,
        executable_flags_documented_in="experiments/acceptance.py"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Passed metric and resource checks for {len(all_rows)} policy runs.")


if __name__ == "__main__":
    main()
