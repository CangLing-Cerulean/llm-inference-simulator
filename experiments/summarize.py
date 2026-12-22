"""Summarize paired validation runs for the report and offline dashboard."""

import argparse
import json
import statistics as stats
from collections import defaultdict
from pathlib import Path

from calibrate import percentile, read, write


def middle(rows, field):
    return stats.median(float(r[field]) for r in rows)


def paired(left, right, fields):
    left, right = ({r["seed"]: r for r in rows} for rows in (left, right))
    assert left.keys() == right.keys() and left
    assert all(left[s]["workload_sha256"] == right[s]["workload_sha256"] for s in left)
    changes = {}
    for field in fields:
        values = [float(right[seed][field])/float(left[seed][field])-1 for seed in sorted(left)]
        quartiles = stats.quantiles(values, n=4, method="inclusive")
        changes[field] = dict(median=stats.median(values), q1=quartiles[0], q3=quartiles[2],
                              improved=sum(v > 0 if field == "throughput_tok_s" else v < 0 for v in values))
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "results/final")
    args = parser.parse_args()
    root = args.root
    rows = read(root / "simulation/matrix.csv")
    manifest = json.loads((root / "simulation/manifest.json").read_text(encoding="utf-8"))
    data = {key: [] for key in ("adaptive", "kv", "qubo", "native", "extreme")}
    data["baseline"] = read(root / "simulation/baseline/summary.csv")
    data["calibration"] = read(root / "calibration/summary.csv")
    data["solver"] = read(root / "simulation/qubo/solver.csv")
    data["capacity"] = [r for r in rows if r["case"] == "capacity" and r["seed"] == "42"]
    data["stress"] = [r for r in rows if r["case"] in ("scale_1000", "scale_10000")]
    validation = [r for r in rows if r["seed"] and int(r["seed"]) in manifest["validation"]]
    fields = ("throughput_tok_s", "p99_gap_ms", "p95_ttft_ms")
    for scenario in ("light", "burst", "mixed"):
        chunks = [r for r in rows if r["case"] == "chunk" and r["scenario"] == scenario]
        dev = [r for r in chunks if int(r["seed"]) in manifest["dev"]]
        # Choose the fixed reference on development alone, under guardrails
        # relative to the unchunked strategy on the same development flows.
        unchunked = [r for r in dev if r["prefill_chunk"] == "0"]
        eligible = []
        for chunk in (0, 64, 128, 256, 512):
            subset = [r for r in dev if int(r["prefill_chunk"]) == chunk]
            change = paired(unchunked, subset, fields)
            if change["throughput_tok_s"]["median"] >= -.05 and change["p95_ttft_ms"]["median"] <= .10:
                eligible.append((middle(subset, "p99_gap_ms"), chunk))
        fixed = min(eligible)[1]
        assert fixed == manifest["fixed_chunk"][scenario]
        control = [r for r in chunks if r["prefill_chunk"] == str(fixed) and int(r["seed"]) in manifest["validation"]]
        for case in ("adaptive_prefill", "adaptive_batch", "adaptive_both", "both_vs_prefill"):
            source = "adaptive_both" if case == "both_vs_prefill" else case
            variant = [r for r in validation if r["scenario"] == scenario and r["case"] == source]
            if case == "adaptive_batch":
                assert all(int(r["prefill_chunk"]) == fixed for r in variant)
            if case == "both_vs_prefill":
                control = [r for r in validation if r["scenario"] == scenario and r["case"] == "adaptive_prefill"]
            changes = paired(control, variant, fields)
            data["adaptive"].append(dict(scenario=scenario, fixed_chunk=fixed, case=case,
                                         reduced_rounds=sum(int(r["reduced_limit_rounds"]) for r in variant),
                                         rounds=sum(int(r["rounds"]) for r in variant),
                                         **{f"{k}_{s}": v for k, group in changes.items() for s, v in group.items()}))

    kv_rows = [r for r in validation if r["case"].startswith("kv_")]
    for suffix in ("oracle", "maximum", "dynamic", "predicted"):
        variant = [r for r in kv_rows if r["case"] == f"kv_{suffix}"]
        changes = paired([r for r in kv_rows if r["case"] == "kv_maximum"], variant,
                         ("throughput_tok_s", "p95_ttft_ms", "mean_idle_reservation"))
        data["kv"].append(dict(strategy=suffix, samples=len(variant),
            **{key: middle(variant, key) for key in ("throughput_tok_s", "p95_ttft_ms", "mean_idle_reservation",
                                                    "pauses", "recomputed_tokens")},
            **{f"{key}_change": group["median"] for key, group in changes.items()}))
    for suffix in ("raw", "charged"):
        greedy = [r for r in validation if r["case"] == f"greedy_{suffix}"]
        qubo = [r for r in validation if r["case"] == f"qubo_{suffix}"]
        changes = paired(greedy, qubo, ("throughput_tok_s", "mean_latency_ms", "p95_ttft_ms"))
        data["qubo"].append(dict(mode=suffix, samples=len(qubo),
             greedy_planning_us=middle(greedy, "planning_us"), qubo_planning_us=middle(qubo, "planning_us"),
             **{f"{key}_change": group["median"] for key, group in changes.items()}))

    native = read(root / "native/comparison.csv")
    for mode in ("fixed", "natural"):
        for policy in ("fcfs", "continuous"):
            measured = [r for r in native if r["mode"] == mode and r["policy"] == policy]
            data["native"].append(dict(mode=mode, policy=policy, samples=len(measured),
                **{key: middle(measured, key) for key in ("tokens", "throughput_wall", "mean_wall_ttft_ms",
                                                         "calibrated_span_error")}))
    for folder in sorted((root / "simulation").glob("extreme_*")):
        files = read(folder / "requests.csv")
        for kind, is_long in (("short", False), ("long", True)):
            selected = [r for r in files if (int(r["input_tokens"]) >= 512) == is_long]
            wait = [(int(r["admitted_us"]) - int(r["arrival_us"]))/1000 for r in selected]
            total = [(int(r["finished_us"]) - int(r["arrival_us"]))/1000 for r in selected]
            data["extreme"].append(dict(case=folder.name, length=kind, samples=len(selected),
                                        p95_wait_ms=percentile(wait, 95), worst_wait_ms=max(wait),
                                        p95_total_ms=percentile(total, 95)))
    data["demo_steps"] = read(root / "simulation/demo_hand/steps.csv")
    data["demo_events"] = read(root / "simulation/demo_hand/events.csv")
    data["demo_requests"] = read(root / "simulation/demo_hand/requests.csv")
    data["demo_summary"] = read(root / "simulation/demo_hand/summary.csv")
    data["token_comparison"] = read(root / "native/token-comparison.csv")
    data["manifest"] = manifest
    data["probes"] = [r for r in read(root / "native/probe.csv") if r["repeat"] == "0"]
    (root / "overview.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name in ("adaptive", "kv", "qubo", "native", "extreme"):
        write(root / f"{name}-overview.csv", data[name])


if __name__ == "__main__":
    main()
