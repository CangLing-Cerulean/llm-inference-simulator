"""Assemble an allowlisted course ZIP and retest it after Unicode-path extraction."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = ROOT / "submission"
RESULTS = ROOT / "results/final"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_files():
    files = {}
    for entry in ("README.md", "build.ps1", "CMakeLists.txt", "bin/llm_sim.exe"):
        files[entry] = ROOT / entry
    for folder, extensions in (
        ("include", {".hpp"}), ("src", {".cpp"}), ("tests", {".cpp"}), ("examples", {".csv"}),
        ("experiments", {".py", ".ps1", ".cpp"}), ("docs", {".md", ".mjs", ".py"}),
        ("visualization", {".html"}), ("results/final", {".csv", ".json", ".txt"}),
        ("results/scheduling-v2/baseline", {".csv"}), ("results/scheduling-v2/demo", {".csv"}),
        ("results/local-model", {".json"}), ("results/local-model-concurrent", {".json"}),
    ):
        for file in sorted((ROOT / folder).rglob("*")):
            if file.is_file() and file.suffix in extensions and file.name != "期末项目改进与验收计划.md":
                files[file.relative_to(ROOT).as_posix()] = file
    for final, original in (("设计文档.docx", "设计文档_v4.docx"), ("汇报.pptx", "汇报_v4.pptx")):
        files[final] = SUBMISSION / original if (SUBMISSION / original).exists() else ROOT / final
    return files


def run(command, cwd, env=None):
    result = subprocess.run([str(arg) for arg in command], cwd=cwd, env=env, capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=600)
    if result.returncode:
        raise RuntimeError(f"Command failed: {command}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def smoke(tree, exe, out, env=None):
    flags = [exe, "--scenario", "demo", "--batch", "2", "--kv", "11", "--step-tokens", "10",
             "--quiet-trace", "--out", out]
    run(flags, tree, env)
    for name in ("summary.csv", "requests.csv", "steps.csv", "events.csv", "decisions.csv", "gaps.csv", "diagnostics.csv"):
        actual = out / name
        expected = tree / "results" / "final" / "simulation" / "demo_hand" / name
        assert sha(actual.read_bytes()) == sha(expected.read_bytes()), name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=ROOT / "build/llm_sim.exe")
    args = parser.parse_args()
    if os.name != "nt":
        raise RuntimeError("The delivered executable is built and checked on Windows")
    shutil.copy2(args.exe, ROOT / "bin/llm_sim.exe")
    files = source_files()
    SUBMISSION.mkdir(exist_ok=True)
    archive = SUBMISSION / "LLM推理仿真_期末提交_v4.zip"
    candidate = ROOT / "build" / "release-v4-candidate.zip"
    recorded = json.loads((RESULTS / "simulation/manifest.json").read_text(encoding="utf-8"))
    assert recorded["exe_sha256"] == sha(args.exe.read_bytes())
    manifest = "".join(f"{sha(file.read_bytes())}  {name}\n" for name, file in sorted(files.items()))
    with zipfile.ZipFile(candidate, "w", zipfile.ZIP_DEFLATED, compresslevel=8) as zipf:
        for name, file in sorted(files.items()):
            zipf.write(file, name)
        zipf.writestr("MANIFEST.sha256", manifest.encode("utf-8"))

    with tempfile.TemporaryDirectory(prefix="release-", dir=ROOT / "build") as folder:
        private = Path(folder)
        tree = private / "期末 验收 提交包"
        with zipfile.ZipFile(candidate) as zipf:
            assert zipf.testzip() is None and set(zipf.namelist()) == {*files, "MANIFEST.sha256"}
            zipf.extractall(tree)
        for line in (tree / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
            expected, name = line.split("  ", 1)
            assert sha((tree / name).read_bytes()) == expected, name

        clean_env = os.environ.copy()
        system = Path(clean_env["SYSTEMROOT"])
        clean_env["PATH"] = os.pathsep.join((str(system / "System32"), str(system)))
        exe = tree / "bin/llm_sim.exe"
        assert "--kv-policy" in run([exe, "--help"], tree, clean_env)
        smoke(tree, exe, tree / "仿真 验收" / "三请求", clean_env)
        scaled = tree / "仿真 验收" / "三类负载"
        run([exe, "--out", scaled], tree, clean_env)
        for name in ("summary.csv", "requests.csv"):
            assert sha((scaled / name).read_bytes()) == sha((tree / "results/scheduling-v2/baseline" / name).read_bytes())
        run([exe, "--workload", tree / "examples/demo.csv", "--prefill-chunk", "2",
             "--timing-profile", tree / "results/final/calibration/coefficients.txt"], tree, clean_env)

        offline = tree / "offline"
        run([exe, "--dump-qubo", offline], tree, clean_env)
        for report in ("offline_matrix.csv", "offline_plans.csv", "offline_variables.csv"):
            assert (offline / report).read_bytes() == (tree / "results/final/simulation/qubo" / report).read_bytes()
        run([exe, "--workload", "examples/backfill.csv", "--admission", "backfill", "--kv", "9",
             "--batch", "4", "--step-tokens", "6", "--policy", "continuous", "--out", "fill"], tree, clean_env)
        with zipfile.ZipFile(tree / "汇报.pptx") as pptx:
            from re import fullmatch
            slides = sum(bool(fullmatch(r"ppt/slides/slide\d+\.xml", n)) for n in pptx.namelist())
        assert slides == 5
        with zipfile.ZipFile(tree / "设计文档.docx") as docx:
            assert "word/document.xml" in docx.namelist()

        builds = run(["pwsh", "-NoProfile", "-File", "./build.ps1", "-Test"], tree)
        assert "All engine tests passed" in builds
        rebuilt = tree / "build/llm_sim.exe"
        smoke(tree, rebuilt, tree / "仿真 验收" / "重新编译")
        matrix = run([sys.executable, "-B", "experiments/acceptance.py", "--exe", rebuilt,
                      "--out", tree / "full-verification"], tree)
        assert f"Passed metric and resource checks for {recorded['cases']} policy runs" in matrix
        replay = json.loads((tree / "full-verification/manifest.json").read_text(encoding="utf-8"))
        for k in ("cases", "dev", "validation", "traced", "fixed_chunk", "target_gap_us"):
            assert replay[k] == recorded[k], k
        import csv
        def deterministic_rows(folder):
            with (folder / "matrix.csv").open(encoding="utf-8", newline="") as stream:
                return [{k:v for k,v in r.items() if k not in ("peak_bytes", "wall_s", "planning_us")}
                        for r in csv.DictReader(stream) if not r["case"].endswith("_charged")]
        expected = deterministic_rows(tree / "results/final/simulation")
        assert expected == deterministic_rows(tree / "full-verification")
        run([sys.executable, "-B", "experiments/calibrate.py", "results/final/native/bench.csv",
             "native-verification"], tree)
        for name in ("coefficients.txt", "summary.csv", "validation.csv"):
            assert (tree / "native-verification" / name).read_bytes() == (tree / "results/final/calibration" / name).read_bytes()
        real = run([sys.executable, "-B", "experiments/verify_native.py", "results/final/native",
                    "native-verification/coefficients.txt", rebuilt], tree)
        assert "Verified 12 native runs and 30 paired token streams" in real
        assert "Verified 42 controlled same-prefix probes" in real
        fusion = tree / "fusion-verification"
        fusion.mkdir()
        shutil.copy2(tree / "results/final/fusion/fusion.csv", fusion)
        run([sys.executable, "-B", "experiments/fusion.py", "--out", fusion, "--exe", rebuilt], tree)
        for name in ("summary.csv", "trials.csv", "calibrated.csv", "native_summary.csv"):
            assert (fusion / name).read_bytes() == (tree / "results/final/fusion" / name).read_bytes(), name
        run([sys.executable, "-B", "experiments/summarize.py"], tree)
        run([sys.executable, "-B", "experiments/make_dashboard.py"], tree)
        for name in ("results/final/overview.json", "visualization/index.html"):
            assert (tree / name).read_bytes() == files[name].read_bytes(), name

    os.replace(candidate, archive)
    record = dict(archive=archive.name, archive_sha256=sha(archive.read_bytes()), files=len(files)+1,
                  executable_sha256=sha((ROOT / "bin/llm_sim.exe").read_bytes()), slides=slides,
                  unicode_extraction=True, offline_clean_path=True, clean_tree_rebuild=True,
                  baseline_csv_match=True, case_verification=matrix.strip(), native_replay=real.strip(),
                  traced_runs=replay["traced"], deterministic_matches=len(expected), dashboard_rebuilt=True,
                  fusion_replay=868, native_fusion_trials=25, offline_qubo=True, platform_upload="pending", second_windows_machine="not tested")
    (SUBMISSION / "提交验收_v4.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
