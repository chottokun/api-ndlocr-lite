import argparse
import json
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil
from PIL import Image

import src.core.engine as engine_mod
from benchmarks.common import (
    SAMPLE_IMAGES,
    SCENARIOS,
    collect_env_metadata,
    summarize_samples,
    verify_exact_match,
)
from src.core.engine import NDLOCREngine


def _run_with_baseline_hooks(
    engine: NDLOCREngine,
    pil_img: Image.Image,
    img_name: str,
    ocr_kwargs: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Measure phase timings and cascade call counts for either:
    - Optimized engine providing `ocr_profiled()`, or
    - Unmodified baseline engine via lightweight monkeypatched timing hooks.
    """
    if hasattr(engine, "ocr_profiled"):
        return engine.ocr_profiled(pil_img, img_name=img_name, **ocr_kwargs)

    timings_ns: Dict[str, int] = {
        "decode_rgb_ns": 0,
        "deim_detect_ns": 0,
        "xml_and_ro_ns": 0,
        "parseq_cascade_ns": 0,
        "table_structure_ns": 0,
        "rich_markdown_ns": 0,
        "char_inclusion_ns": 0,
    }
    tier_counts: Dict[str, int] = {"r30": 0, "r50": 0, "r100": 0}
    lock = threading.Lock()

    orig_detect = engine.detector.detect
    orig_cascade = engine._process_cascade
    orig_convert_xml = engine_mod.convert_to_xml_string3
    orig_et_fromstring = engine_mod.ET.fromstring
    orig_eval_xml = engine_mod.eval_xml
    orig_infer_tables = engine_mod.infer_tables_from_page
    orig_build_md = engine_mod.build_markdown_text_from_page
    orig_char_inc = engine_mod.apply_character_inclusion
    orig_r30 = engine.recognizer30.read
    orig_r50 = engine.recognizer50.read
    orig_r100 = engine.recognizer100.read

    def wrap_detect(img):
        t0 = time.perf_counter_ns()
        try:
            return orig_detect(img)
        finally:
            timings_ns["deim_detect_ns"] += time.perf_counter_ns() - t0

    def wrap_convert(*a, **kw):
        t0 = time.perf_counter_ns()
        try:
            return orig_convert_xml(*a, **kw)
        finally:
            timings_ns["xml_and_ro_ns"] += time.perf_counter_ns() - t0

    def wrap_fromstring(*a, **kw):
        t0 = time.perf_counter_ns()
        try:
            return orig_et_fromstring(*a, **kw)
        finally:
            timings_ns["xml_and_ro_ns"] += time.perf_counter_ns() - t0

    def wrap_eval_xml(*a, **kw):
        t0 = time.perf_counter_ns()
        try:
            return orig_eval_xml(*a, **kw)
        finally:
            timings_ns["xml_and_ro_ns"] += time.perf_counter_ns() - t0

    def wrap_cascade(*a, **kw):
        t0 = time.perf_counter_ns()
        try:
            return orig_cascade(*a, **kw)
        finally:
            timings_ns["parseq_cascade_ns"] += time.perf_counter_ns() - t0

    def wrap_r(fn, key):
        def inner(npimg):
            with lock:
                tier_counts[key] += 1
            return fn(npimg)
        return inner

    def wrap_tables(*a, **kw):
        t0 = time.perf_counter_ns()
        try:
            return orig_infer_tables(*a, **kw)
        finally:
            timings_ns["table_structure_ns"] += time.perf_counter_ns() - t0

    def wrap_md(*a, **kw):
        t0 = time.perf_counter_ns()
        try:
            return orig_build_md(*a, **kw)
        finally:
            timings_ns["rich_markdown_ns"] += time.perf_counter_ns() - t0

    def wrap_char_inc(text):
        t0 = time.perf_counter_ns()
        try:
            return orig_char_inc(text)
        finally:
            timings_ns["char_inclusion_ns"] += time.perf_counter_ns() - t0

    engine.detector.detect = wrap_detect
    engine._process_cascade = wrap_cascade
    engine_mod.convert_to_xml_string3 = wrap_convert
    engine_mod.ET.fromstring = wrap_fromstring
    engine_mod.eval_xml = wrap_eval_xml
    engine_mod.infer_tables_from_page = wrap_tables
    engine_mod.build_markdown_text_from_page = wrap_md
    engine_mod.apply_character_inclusion = wrap_char_inc
    engine.recognizer30.read = wrap_r(orig_r30, "r30")
    engine.recognizer50.read = wrap_r(orig_r50, "r50")
    engine.recognizer100.read = wrap_r(orig_r100, "r100")

    try:
        t_start = time.perf_counter_ns()
        result = engine.ocr(pil_img, img_name=img_name, **ocr_kwargs)
        total_ns = time.perf_counter_ns() - t_start
    finally:
        engine.detector.detect = orig_detect
        engine._process_cascade = orig_cascade
        engine_mod.convert_to_xml_string3 = orig_convert_xml
        engine_mod.ET.fromstring = orig_et_fromstring
        engine_mod.eval_xml = orig_eval_xml
        engine_mod.infer_tables_from_page = orig_infer_tables
        engine_mod.build_markdown_text_from_page = orig_build_md
        engine_mod.apply_character_inclusion = orig_char_inc
        engine.recognizer30.read = orig_r30
        engine.recognizer50.read = orig_r50
        engine.recognizer100.read = orig_r100

    measured_sum = sum(timings_ns.values())
    other_ns = max(0, total_ns - measured_sum)
    profile = {
        "phases_ms": {
            "total_ms": total_ns / 1e6,
            "decode_rgb_ms": timings_ns["decode_rgb_ns"] / 1e6,
            "deim_detect_ms": timings_ns["deim_detect_ns"] / 1e6,
            "xml_and_ro_ms": timings_ns["xml_and_ro_ns"] / 1e6,
            "parseq_cascade_ms": timings_ns["parseq_cascade_ns"] / 1e6,
            "table_structure_ms": timings_ns["table_structure_ns"] / 1e6,
            "rich_markdown_ms": timings_ns["rich_markdown_ns"] / 1e6,
            "char_inclusion_ms": timings_ns["char_inclusion_ns"] / 1e6,
            "other_ms": other_ns / 1e6,
        },
        "cascade_calls": tier_counts,
    }
    return result, profile


def run_benchmark(
    scenarios: List[str],
    warmup: int,
    repeats: int,
    heavy_repeats: int,
    device: str,
    golden_path: Optional[Path],
) -> Tuple[Dict[str, Any], bool]:
    golden_data = None
    if golden_path and golden_path.exists():
        golden_data = json.loads(golden_path.read_text(encoding="utf-8"))

    proc = psutil.Process(os.getpid())
    report: Dict[str, Any] = {
        "metadata": collect_env_metadata(),
        "config": {
            "scenarios": scenarios,
            "warmup": warmup,
            "repeats": repeats,
            "heavy_repeats": heavy_repeats,
            "device": device,
        },
        "accuracy_gate": {"passed": True, "checked": 0, "failures": []},
        "scenarios": {},
    }

    all_passed = True

    for scenario_name in scenarios:
        scenario_cfg = SCENARIOS[scenario_name]
        print(f"\n[INFO] === Benchmarking Engine scenario={scenario_name} ===")
        t_init0 = time.perf_counter_ns()
        engine = NDLOCREngine(device=device, **scenario_cfg["engine_kwargs"])
        init_ms = (time.perf_counter_ns() - t_init0) / 1e6
        scenario_out: Dict[str, Any] = {
            "engine_init_ms": round(init_ms, 3),
            "samples": {},
        }

        try:
            for idx, sample in enumerate(SAMPLE_IMAGES):
                n_rep = heavy_repeats if idx == 0 else repeats

                # Warmup (always run on first sample or specified warmup count)
                for _ in range(warmup):
                    with Image.open(sample.path) as pil_img:
                        pil_img.load()
                        engine.ocr(
                            pil_img,
                            img_name=sample.path.name,
                            **scenario_cfg["ocr_kwargs"],
                        )

                total_samples_ms: List[float] = []
                e2e_with_decode_ms: List[float] = []
                phase_samples: Dict[str, List[float]] = {}
                last_result: Optional[Dict[str, Any]] = None
                last_cascade_calls: Dict[str, Any] = {}

                for _ in range(n_rep):
                    t_file0 = time.perf_counter_ns()
                    with Image.open(sample.path) as pil_img:
                        # Measure engine.ocr directly starting from unopened/lazy PIL Image
                        res, prof = _run_with_baseline_hooks(
                            engine,
                            pil_img,
                            sample.path.name,
                            scenario_cfg["ocr_kwargs"],
                        )
                    e2e_ms = (time.perf_counter_ns() - t_file0) / 1e6
                    e2e_with_decode_ms.append(e2e_ms)
                    total_samples_ms.append(prof["phases_ms"]["total_ms"])
                    for pk, pv in prof["phases_ms"].items():
                        phase_samples.setdefault(pk, []).append(pv)
                    last_result = res
                    last_cascade_calls = prof.get("cascade_calls", {})

                phase_summary = {
                    pk: summarize_samples(pvals) for pk, pvals in phase_samples.items()
                }

                # Accuracy Gate
                acc_info: Dict[str, Any] = {"checked": False}
                if golden_data is not None and last_result is not None:
                    exp = golden_data["scenarios"][scenario_name][sample.name]
                    gate = verify_exact_match(last_result, exp)
                    acc_info = {"checked": True, **gate}
                    report["accuracy_gate"]["checked"] += 1
                    if not gate["matched"]:
                        all_passed = False
                        report["accuracy_gate"]["passed"] = False
                        report["accuracy_gate"]["failures"].append(
                            {
                                "scenario": scenario_name,
                                "sample": sample.name,
                                **gate,
                            }
                        )

                total_sum = summarize_samples(total_samples_ms)
                print(
                    f"  {sample.name:<34} | median={total_sum['median_ms']:8.2f} ms "
                    f"(p95={total_sum['p95_ms']:8.2f} ms) | "
                    f"DEIM={phase_summary['deim_detect_ms']['median_ms']:6.1f} ms | "
                    f"PARSeq={phase_summary['parseq_cascade_ms']['median_ms']:7.1f} ms | "
                    f"calls={last_cascade_calls} | "
                    f"gate={'PASS' if acc_info.get('matched', True) else 'FAIL'}"
                )

                scenario_out["samples"][sample.name] = {
                    "description": sample.description,
                    "num_lines": len(last_result["lines"]) if last_result else 0,
                    "num_tables": len(last_result.get("tables", []) or []) if last_result else 0,
                    "total": total_sum,
                    "with_file_open": summarize_samples(e2e_with_decode_ms),
                    "phases": phase_summary,
                    "cascade_calls": last_cascade_calls,
                    "accuracy_gate": acc_info,
                }
        finally:
            engine.shutdown()

        scenario_out["rss_mb"] = round(proc.memory_info().rss / (1024 * 1024), 2)
        report["scenarios"][scenario_name] = scenario_out

    report["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    return report, all_passed


def run_thread_sweep(args) -> Dict[str, Any]:
    """Grid-search thread settings in clean isolated subprocesses (focused 4-core grid)."""
    configs = [
        (1, 1, 1),
        (1, 2, 1),
        (1, 4, 1),
        (2, 4, 1),
        (2, 4, 2),
        (4, 2, 1),
        (4, 4, 1),
        (4, 4, 2),
        (6, 4, 1),
        (8, 4, 1),
    ]
    results = []

    tmp_dir = Path("benchmarks/results/sweep_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    def _run_one(w: int, di: int, pi: int) -> Optional[Dict[str, Any]]:
        out_file = tmp_dir / f"w{w}_di{di}_pi{pi}.json"
        if not out_file.exists():
            env = os.environ.copy()
            env["PYTHONPATH"] = "."
            env["OCR_MAX_WORKERS"] = str(w)
            env["ORT_DEIM_INTRA_OP_NUM_THREADS"] = str(di)
            env["ORT_INTRA_OP_NUM_THREADS"] = str(pi)
            env["ORT_INTER_OP_NUM_THREADS"] = "1"
            env["OPENCV_NUM_THREADS"] = "1"
            env["OMP_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"

            cmd = [
                sys.executable,
                "-m",
                "benchmarks.bench_engine",
                "--scenarios",
                "default",
                "--warmup",
                str(args.warmup),
                "--repeats",
                str(args.repeats),
                "--heavy-repeats",
                str(args.heavy_repeats),
                "--output",
                str(out_file),
            ]
            print(f"[SWEEP] workers={w}, deim_intra={di}, parseq_intra={pi} ...")
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"  [FAIL] rc={proc.returncode}: {proc.stderr[-300:]}")
                return None
        else:
            print(f"[SWEEP] Reusing cached {out_file.name} ...")

        data = json.loads(out_file.read_text(encoding="utf-8"))
        samples = data["scenarios"]["default"]["samples"]
        heavy_med = samples["digidepo_3048008_0025"]["total"]["median_ms"]
        med_53 = samples["digidepo_11048278_po_geppo1803_00021"]["total"]["median_ms"]
        deim_med = samples["digidepo_3048008_0025"]["phases"]["deim_detect_ms"]["median_ms"]
        parseq_med = samples["digidepo_3048008_0025"]["phases"]["parseq_cascade_ms"]["median_ms"]
        sum_med = sum(v["total"]["median_ms"] for v in samples.values())
        entry = {
            "OCR_MAX_WORKERS": w,
            "ORT_DEIM_INTRA_OP_NUM_THREADS": di,
            "ORT_INTRA_OP_NUM_THREADS": pi,
            "heavy_144lines_median_ms": heavy_med,
            "medium_53lines_median_ms": med_53,
            "heavy_deim_ms": deim_med,
            "heavy_parseq_ms": parseq_med,
            "sum_5images_median_ms": round(sum_med, 3),
            "accuracy_passed": data["accuracy_gate"]["passed"],
        }
        print(
            f"  -> heavy={heavy_med:.1f}ms (DEIM={deim_med:.1f}, PARSeq={parseq_med:.1f}), "
            f"53lines={med_53:.1f}ms, sum5={sum_med:.1f}ms, gate={entry['accuracy_passed']}"
        )
        return entry

    for w, di, pi in configs:
        entry = _run_one(w, di, pi)
        if entry is not None:
            results.append(entry)

    results.sort(key=lambda r: r["sum_5images_median_ms"])
    sweep_out = {"metadata": collect_env_metadata(), "sweep_results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(sweep_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved thread sweep results to {args.output}")
    return sweep_out


def main() -> int:
    parser = argparse.ArgumentParser(description="Layer 1: NDLOCREngine phase-level benchmark + exact-match gate.")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["default", "full_v2", "tcy"],
        choices=list(SCENARIOS.keys()),
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--heavy-repeats", type=int, default=5)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument(
        "--golden",
        type=Path,
        default=Path("benchmarks/results/golden_baseline.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/engine_bench.json"),
    )
    parser.add_argument("--sweep-threads", action="store_true")
    args = parser.parse_args()

    if args.sweep_threads:
        run_thread_sweep(args)
        return 0

    report, all_passed = run_benchmark(
        scenarios=args.scenarios,
        warmup=args.warmup,
        repeats=args.repeats,
        heavy_repeats=args.heavy_repeats,
        device=args.device,
        golden_path=args.golden,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved engine benchmark to {args.output} (peak_rss={report['peak_rss_mb']} MB)")

    if not all_passed:
        print(f"[FAIL] Accuracy gate failed! Failures: {report['accuracy_gate']['failures']}", file=sys.stderr)
        return 2
    print(f"[PASS] Accuracy gate passed ({report['accuracy_gate']['checked']} checks, 0 diffs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
