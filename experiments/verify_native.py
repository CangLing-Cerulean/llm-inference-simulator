"""Verify native dispatch, compare tokens and replay measured workloads."""

import argparse
import collections
import math
import statistics
import subprocess
import tempfile
from pathlib import Path

from calibrate import read, write


def verify_probes(native, groups):
    variants = {"fcfs", "fcfs_rotated", "continuous", "rotated", "split_prefill", "split_decode", "split_both"}
    probes = read(native / "probe.csv")
    keys = {(p["mode"], p["repeat"], p["variant"]) for p in probes}
    assert len(probes) == len(keys) == 42
    assert keys == {(mode, str(i), variant) for mode in ("fixed", "natural")
                    for i in range(3) for variant in variants}
    for p in probes:
        mode, repeat, variant = p["mode"], p["repeat"], p["variant"]
        request, position = (4, 8) if mode == "fixed" else (2, 27)
        assert (int(p["request"]), int(p["position"])) == (request, position)
        assert int(p["past_eos"]) == (mode == "fixed")
        assert p["top"] != p["second"] and float(p["margin"]) >= 0
        assert math.isclose(float(p["logit1"])-float(p["logit2"]), float(p["margin"]), abs_tol=1e-6)
        for policy in ("fcfs", "continuous"):
            row = next(r for r in groups[mode, policy, repeat] if int(r["request"]) == request)
            tokens = row["tokens"].split()
            assert tokens[:position-1] == p["prefix"].split()
            if variant == policy:
                assert tokens[position-1] == p["top"]
    return len(probes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("exe", type=Path)
    args = parser.parse_args()
    results, groups, traces = [], collections.defaultdict(list), collections.defaultdict(list)
    for row in read(args.native / "live.csv"):
        groups[row["mode"], row["policy"], row["repeat"]].append(row)
    for row in read(args.native / "live.csv.events.csv"):
        traces[row["mode"], row["policy"], row["repeat"]].append(row)
    differences = []
    assert len(groups) == 12 and set(groups) == set(traces)
    assert all([r["request"] for r in rows] == list("12345") for rows in groups.values())
    with tempfile.TemporaryDirectory(prefix="native-verify-", dir=args.native) as directory:
        temp = Path(directory)
        for (mode, policy, repeat), rows in groups.items():
            key = mode, policy, repeat
            n_tokens = 0
            expected = {r["request"]: r for r in rows}
            seen = collections.Counter()
            finished, resident = set(), set()
            overlapping_refill = False
            for event in traces[key]:
                request, action = event["request"], event["event"]
                called = expected[request]
                assert int(event["time_us"]) >= int(called["arrived_us"])
                assert 0 <= int(event["kv_used"]) <= int(event["kv_reserved"]) <= 8192
                if action == "admit":
                    overlapping_refill |= bool(resident) and len(finished) > 0
                    resident.add(request)
                elif action == "token":
                    seen[request] += 1
                    assert seen[request] == int(event["tokens"])
                    if seen[request] == 1:
                        assert event["time_us"] == called["first_us"]
                elif action == "finish":
                    assert event["time_us"] == called["finish_us"]
                    resident.remove(request)
                    finished.add(request)
            assert finished == set(expected) and not resident
            assert traces[key][-1]["kv_used"] == traces[key][-1]["kv_reserved"] == "0"
            assert overlapping_refill == (policy == "continuous"), key
            for row, reference in zip(rows, groups[mode, "fcfs", repeat]):
                tokens, ref_tokens = row["tokens"].split(), reference["tokens"].split()
                assert len(tokens) == int(row["output"]) == seen[row["request"]]
                assert len(tokens) <= int(row["output_max"])
                if mode == "fixed":
                    assert row["output"] == row["output_max"]
                n_tokens += len(tokens)
                if policy == "continuous":
                    first_diff = next((i+1 for i, (a, b) in enumerate(zip(tokens, ref_tokens)) if a != b), None)
                    if first_diff is None and len(tokens) != len(ref_tokens):
                        first_diff = min(len(tokens), len(ref_tokens)) + 1
                    differences.append(dict(mode=mode, repeat=repeat, request=row["request"],
                                            same=int(first_diff is None), first_difference=first_diff or "",
                                            fcfs_tokens=len(ref_tokens), continuous_tokens=len(tokens)))
            if mode == "natural":
                assert any(int(r["output"]) < int(r["output_max"]) for r in rows)
            wall = int(rows[0]["wall_us"])
            span = max(int(r["finish_us"]) for r in rows)
            write(temp / "work.csv", [dict(arrival_us=r["arrived_us"], input_tokens=r["input"],
                                          output_tokens=r["output"], max_output_tokens=r["output_max"])
                                     for r in rows])
            estimate = {}
            for name, flags in (("baseline", []), ("calibrated", ["--timing-profile", str(args.profile.resolve())])):
                subprocess.run([str(args.exe.resolve()), "--workload", str(temp / "work.csv"),
                                "--out", str(temp), "--policy", policy, "--kv-policy", "maximum",
                                "--batch", "4", "--step-tokens", "4096", *flags],
                               check=True, stdout=subprocess.DEVNULL, timeout=30)
                estimate[name] = int(read(temp / "summary.csv")[0]["makespan_us"])
            assert all(int(r["arrived_us"]) <= int(r["wall_first_us"]) <= int(r["wall_last_us"]) <= wall for r in rows)
            results.append(dict(mode=mode, policy=policy, repeat=repeat, tokens=n_tokens,
                                model_span_us=span, wall_us=wall, throughput_wall=n_tokens * 1e6 / wall,
                                mean_model_ttft_ms=statistics.mean(int(r["first_us"]) - int(r["arrived_us"]) for r in rows)/1000,
                                mean_wall_ttft_ms=statistics.mean(int(r["wall_first_us"]) - int(r["arrived_us"]) for r in rows)/1000,
                                baseline_us=estimate["baseline"], calibrated_us=estimate["calibrated"],
                                calibrated_span_error=abs(estimate["calibrated"] - span) / span))
    probes = verify_probes(args.native, groups)
    write(args.native / "comparison.csv", results)
    write(args.native / "token-comparison.csv", differences)
    print(f"Verified {len(groups)} native runs and {len(differences)} paired token streams.")
    print(f"Verified {probes} controlled same-prefix probes.")


if __name__ == "__main__":
    main()
