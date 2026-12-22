"""Fit and validate the C++ timing backend from native phase measurements."""

import argparse
import csv
import statistics as stats
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percentile(values, numerator):
    return sorted(values)[(len(values) * numerator + 99) // 100 - 1]


def fit(data):
    # Relative-error weighted least squares with nonnegative coefficients.
    # Normalize columns, then minimize one coordinate at a time.
    columns = [[row[i] / target for row, target in data] for i in range(6)]
    norms = [sum(x * x for x in col) for col in columns]
    coef = [0.0] * 6
    residual = [1.0] * len(data)
    for _ in range(4000):
        for i, col in enumerate(columns):
            if not norms[i]:
                continue
            new = max(0, coef[i] + sum(x * e for x, e in zip(col, residual)) / norms[i])
            change = new - coef[i]
            if change:
                residual = [e - x * change for x, e in zip(col, residual)]
                coef[i] = new
    return coef


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    configurations = defaultdict(list)
    floor_sums = {}
    for row in read(args.measurements):
        features = tuple(float(row[f"f{i}"]) for i in range(6))
        key = row["split"], row["phase"], features
        configurations[key].append(float(row["us"]))
        floors = int(row["context_floor_sum"])
        if floor_sums.setdefault(key, floors) != floors:
            raise ValueError("different baseline costs for repeated configuration")
    if any(len(values) < 5 for values in configurations.values()):
        raise ValueError("each measured configuration needs at least five repeats")

    predictions, summary, lines = [], [], []
    for phase in ("decode", "prefill"):
        test = [(f, y) for (split, name, f), y in configurations.items()
                if split == "test" and phase == name]
        held_out = {f for f, _ in test}
        train = [(f, stats.median(y)) for (split, name, f), y in configurations.items()
                 if split == "train" and phase == name and f not in held_out]
        coef = fit(train)
        lines.append(phase + " " + " ".join(format(x, ".17g") for x in coef))
        calibrated_errors, original_errors = [], []
        for features, samples in test:
            target = stats.median(samples)
            if phase == "prefill":
                original = 250 + 4 * features[2]
            else:
                # For Decode the summed context floor is measured in bench.csv.
                key = ("test", phase, features)
                floors = floor_sums[key]
                original = 750 + 90 * features[1] + floors
            prediction = max(1, round(sum(x * c for x, c in zip(features, coef))))
            error, baseline = abs(prediction - target) / target, abs(original - target) / target
            calibrated_errors.append(error)
            original_errors.append(baseline)
            predictions.append(dict(phase=phase, sequences=features[1], input_tokens=features[2],
                                    context_tokens=features[3], attention_pairs=features[4],
                                    longest=features[5], samples=len(samples), measured_us=target,
                                    min_us=min(samples), max_us=max(samples), baseline_us=original,
                                    calibrated_us=prediction, baseline_error=baseline,
                                    calibrated_error=error))
        summary.append(dict(phase=phase, train_configurations=len(train), test_configurations=len(test),
                            baseline_mape=stats.mean(original_errors), baseline_p90=percentile(original_errors, 90),
                            calibrated_mape=stats.mean(calibrated_errors),
                            calibrated_p90=percentile(calibrated_errors, 90)))
    (args.output / "coefficients.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write(args.output / "validation.csv", predictions)
    write(args.output / "summary.csv", summary)


if __name__ == "__main__":
    main()
