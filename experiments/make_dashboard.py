"""Build the offline dashboard from the validated summary."""

import json
import csv
from pathlib import Path

root = Path(__file__).resolve().parents[1]
folder = root / "visualization"
stats = json.loads((root / "results/final/overview.json").read_text(encoding="utf-8"))
keys = ("baseline", "capacity", "kv", "native", "calibration", "demo_steps", "demo_summary", "demo_requests",
        "demo_events", "adaptive", "probes")
payload = {key: stats[key] for key in keys}
for key, name in (("fusion", "summary"), ("fusionNative", "native_summary")):
    with (root / f"results/final/fusion/{name}.csv").open(encoding="utf-8") as stream:
        payload[key] = list(csv.DictReader(stream))
data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
template = (folder / "dashboard.template.html").read_text(encoding="utf-8")
assert template.count("__EMBEDDED_DATA__") == 1
(folder / "index.html").write_text(template.replace("__EMBEDDED_DATA__", data), encoding="utf-8")
