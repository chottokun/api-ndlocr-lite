import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

from benchmarks.common import (
    SAMPLE_IMAGES,
    SCENARIOS,
    collect_env_metadata,
    normalize_ocr_result,
)
from src.core.engine import NDLOCREngine


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Golden OCR outputs for exact-match regression gating.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/golden_baseline.json"),
        help="Path to write Golden JSON",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=("cpu", "cuda"),
        help="Device to run capture on",
    )
    args = parser.parse_args()

    missing = [str(s.path) for s in SAMPLE_IMAGES if not s.path.exists()]
    if missing:
        print(f"[ERROR] Missing sample images: {missing}", file=sys.stderr)
        return 1

    golden: dict = {
        "metadata": collect_env_metadata(),
        "created_at_epoch": time.time(),
        "scenarios": {},
    }

    for scenario_name, scenario_cfg in SCENARIOS.items():
        print(f"[INFO] Capturing golden outputs for scenario={scenario_name} ...")
        engine = NDLOCREngine(device=args.device, **scenario_cfg["engine_kwargs"])
        scenario_results = {}
        try:
            for sample in SAMPLE_IMAGES:
                with Image.open(sample.path) as pil_img:
                    res = engine.ocr(
                        pil_img,
                        img_name=sample.path.name,
                        **scenario_cfg["ocr_kwargs"],
                    )
                norm = normalize_ocr_result(res)
                scenario_results[sample.name] = norm
                table_cnt = len(norm.get("tables", []) or [])
                print(
                    f"  - {sample.name}: lines={len(norm['lines'])}, "
                    f"tables={table_cnt}, text_len={len(norm['text'])}"
                )
        finally:
            engine.shutdown()
        golden["scenarios"][scenario_name] = scenario_results

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(golden, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved Golden baseline to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
