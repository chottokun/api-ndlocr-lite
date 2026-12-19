import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict


def _fmt_delta(base: float, cand: float) -> str:
    if base <= 0:
        return "-"
    speedup = base / cand if cand > 0 else float("inf")
    pct = ((cand - base) / base) * 100.0
    return f"{pct:+.1f}% ({speedup:.2f}x)"


def compare_engine(base: Dict[str, Any], cand: Dict[str, Any]) -> None:
    print("## Engine Benchmark Comparison (Layer 1)\n")
    print(f"- Baseline accuracy gate: `{base['accuracy_gate']['passed']}` | Candidate accuracy gate: `{cand['accuracy_gate']['passed']}`")
    print(f"- Baseline peak RSS: {base.get('peak_rss_mb', '-')} MB | Candidate peak RSS: {cand.get('peak_rss_mb', '-')} MB\n")

    for scen in base["scenarios"]:
        if scen not in cand["scenarios"]:
            continue
        print(f"### Scenario: `{scen}`\n")
        print("| Sample | Lines | Base Median (ms) | Cand Median (ms) | Speedup | Base p95 (ms) | Cand p95 (ms) | Gate |")
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
        b_samples = base["scenarios"][scen]["samples"]
        c_samples = cand["scenarios"][scen]["samples"]
        for name, bs in b_samples.items():
            cs = c_samples.get(name)
            if not cs:
                continue
            b_med = bs["total"]["median_ms"]
            c_med = cs["total"]["median_ms"]
            b_p95 = bs["total"]["p95_ms"]
            c_p95 = cs["total"]["p95_ms"]
            gate = "PASS" if cs.get("accuracy_gate", {}).get("matched", True) else "FAIL"
            print(
                f"| `{name}` | {cs['num_lines']} | {b_med:.2f} | {c_med:.2f} | "
                f"{_fmt_delta(b_med, c_med)} | {b_p95:.2f} | {c_p95:.2f} | {gate} |"
            )
        print()

        # Phase breakdown for samples in this scenario
        print(f"#### Phase Breakdown (`{scen}` - Median ms)\n")
        print("| Sample | Phase | Base (ms) | Cand (ms) | Delta |")
        print("| :--- | :--- | ---: | ---: | ---: |")
        for name, bs in b_samples.items():
            cs = c_samples.get(name)
            if not cs:
                continue
            b_phases = bs.get("phases", {})
            c_phases = cs.get("phases", {})
            for pk in (
                "decode_rgb_ms",
                "deim_detect_ms",
                "xml_and_ro_ms",
                "parseq_cascade_ms",
                "table_structure_ms",
                "rich_markdown_ms",
                "char_inclusion_ms",
                "other_ms",
                "total_ms",
            ):
                bv = b_phases.get(pk, {}).get("median_ms", 0.0)
                cv = c_phases.get(pk, {}).get("median_ms", 0.0)
                if bv > 0.05 or cv > 0.05 or pk == "total_ms":
                    print(f"| `{name}` | `{pk}` | {bv:.2f} | {cv:.2f} | {_fmt_delta(bv, cv)} |")
        print()


def compare_api(base: Dict[str, Any], cand: Dict[str, Any]) -> None:
    print("## API Benchmark Comparison (Layer 2 & 3)\n")
    print(
        f"- Baseline accuracy/consistency failures: `{base['total_accuracy_and_consistency_failures']}` | "
        f"Candidate: `{cand['total_accuracy_and_consistency_failures']}`\n"
    )

    print("### Layer 2: Single Request E2E (Median ms)\n")
    print("| Endpoint | Sample | Base Median (ms) | Cand Median (ms) | Speedup |")
    print("| :--- | :--- | ---: | ---: | ---: |")
    for ep in ("v1_ocr_multipart", "v1_ocr_base64", "v1_chat_completions"):
        for sample, bs in base["single_endpoints"].get(ep, {}).items():
            cs = cand["single_endpoints"].get(ep, {}).get(sample)
            if not cs:
                continue
            print(
                f"| `{ep}` | `{sample}` | {bs['median_ms']:.2f} | {cs['median_ms']:.2f} | "
                f"{_fmt_delta(bs['median_ms'], cs['median_ms'])} |"
            )
    print()

    print("### Layer 3: Mixed-Resolution Concurrency\n")
    print("| Concurrency | Base req/s | Cand req/s | Base p50 (ms) | Cand p50 (ms) | Speedup | Base p95 (ms) | Cand p95 (ms) | Base Health p95 (ms) | Cand Health p95 (ms) | Base Failures | Cand Failures |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    cand_by_c = {c["concurrency"]: c for c in cand["concurrent_mixed"]}
    for bc in base["concurrent_mixed"]:
        cc = cand_by_c.get(bc["concurrency"])
        if not cc:
            continue
        print(
            f"| {bc['concurrency']} | {bc['throughput_req_per_s']:.3f} | {cc['throughput_req_per_s']:.3f} | "
            f"{bc['latency']['median_ms']:.1f} | {cc['latency']['median_ms']:.1f} | "
            f"{_fmt_delta(bc['latency']['median_ms'], cc['latency']['median_ms'])} | "
            f"{bc['latency']['p95_ms']:.1f} | {cc['latency']['p95_ms']:.1f} | "
            f"{bc['health_during_load']['p95_ms']:.2f} | {cc['health_during_load']['p95_ms']:.2f} | "
            f"{bc['consistency_failures']} | {cc['consistency_failures']} |"
        )
    print()

    bj = base.get("async_jobs", {})
    cj = cand.get("async_jobs", {})
    if bj and cj:
        print("### Layer 3b: Async Jobs Workflow\n")
        print("| Metric | Base | Cand | Delta |")
        print("| :--- | ---: | ---: | ---: |")
        for label, key in (
            ("Submit p95 (ms)", "submit_latency"),
            ("Poll p95 (ms)", "poll_latency"),
            ("Job E2E median (ms)", "job_e2e_latency"),
        ):
            stat_key = "median_ms" if "median" in label else "p95_ms"
            bv = bj[key][stat_key]
            cv = cj[key][stat_key]
            print(f"| {label} | {bv:.2f} | {cv:.2f} | {_fmt_delta(bv, cv)} |")
        print(f"| Consistency Failures | {bj['consistency_failures']} | {cj['consistency_failures']} | - |")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Baseline and Candidate benchmark JSONs.")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()

    base = json.loads(args.baseline.read_text(encoding="utf-8"))
    cand = json.loads(args.candidate.read_text(encoding="utf-8"))

    if "scenarios" in base and "scenarios" in cand:
        compare_engine(base, cand)
    elif "concurrent_mixed" in base and "concurrent_mixed" in cand:
        compare_api(base, cand)
    else:
        print("[ERROR] Unknown or mismatched benchmark report format.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
