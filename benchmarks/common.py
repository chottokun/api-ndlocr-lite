import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import PIL


@dataclass(frozen=True)
class SampleImage:
    name: str
    path: Path
    description: str


SAMPLE_IMAGES: Tuple[SampleImage, ...] = (
    SampleImage(
        name="digidepo_3048008_0025",
        path=Path("extern/ndlocr-lite/resource/digidepo_3048008_0025.jpg"),
        description="144 lines, table, old kanji (2048x1366)",
    ),
    SampleImage(
        name="digidepo_11048278_po_geppo1803_00021",
        path=Path("extern/ndlocr-lite/resource/digidepo_11048278_po_geppo1803_00021.jpg"),
        description="53 lines, vertical magazine (827x1170)",
    ),
    SampleImage(
        name="digidepo_2531162_0024",
        path=Path("extern/ndlocr-lite/resource/digidepo_2531162_0024.jpg"),
        description="26 lines, high-res sparse (2048x1446)",
    ),
    SampleImage(
        name="tategaki2026-04-24-094138",
        path=Path("extern/ndlocr-lite/resource/tategaki2026-04-24-094138.png"),
        description="6 lines, vertical handwriting (574x823)",
    ),
    SampleImage(
        name="yokogaki2026-04-24-103617",
        path=Path("extern/ndlocr-lite/resource/yokogaki2026-04-24-103617.png"),
        description="5 lines, horizontal text (645x461)",
    ),
)

SCENARIOS: Dict[str, Dict[str, Any]] = {
    "default": {
        "engine_kwargs": {
            "enable_tcy": False,
            "enable_character_inclusion": False,
            "enable_rich_markdown": False,
            "enable_table_structure": False,
        },
        "ocr_kwargs": {},
    },
    "full_v2": {
        "engine_kwargs": {
            "enable_tcy": False,
            "enable_character_inclusion": True,
            "enable_rich_markdown": True,
            "enable_table_structure": True,
        },
        "ocr_kwargs": {
            "enable_character_inclusion": True,
            "enable_rich_markdown": True,
            "enable_table_structure": True,
        },
    },
    "tcy": {
        "engine_kwargs": {
            "enable_tcy": True,
            "enable_character_inclusion": False,
            "enable_rich_markdown": False,
            "enable_table_structure": False,
        },
        "ocr_kwargs": {},
    },
}

ENV_KEYS_TO_RECORD: Tuple[str, ...] = (
    "DEVICE",
    "OCR_MAX_WORKERS",
    "OCR_MAX_CONCURRENT_REQUESTS",
    "OCR_JOB_QUEUE_MAX_SIZE",
    "OPENCV_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "ORT_INTRA_OP_NUM_THREADS",
    "ORT_DEIM_INTRA_OP_NUM_THREADS",
    "ORT_TABLE_INTRA_OP_NUM_THREADS",
    "ORT_INTER_OP_NUM_THREADS",
    "ORT_EXECUTION_PROVIDER",
    "ORT_ENABLE_TENSORRT",
    "ORT_CUDA_IO_BINDING",
    "ORT_CUDA_IO_BINDING_DETECTOR",
    "ORT_CUDA_IO_BINDING_TABLE",
    "ORT_CUDA_IO_BINDING_RECOGNIZER",
    "ORT_CUDA_CONV_ALGO_SEARCH",
    "ORT_OPTIMIZED_MODEL_DIR",
    "ENABLE_TCY",
    "ENABLE_CHARACTER_INCLUSION",
    "ENABLE_RICH_MARKDOWN",
    "ENABLE_TABLE_STRUCTURE",
)


def levenshtein_distance(a: str, b: str) -> int:
    """Compute character-level Levenshtein distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(actual: str, expected: str) -> float:
    if actual == expected:
        return 0.0
    if not expected:
        return 0.0 if not actual else 1.0
    return levenshtein_distance(actual, expected) / len(expected)


def normalize_ocr_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize raw engine output into a JSON-serializable golden snapshot."""
    lines = []
    for line in result.get("lines", []):
        lines.append({
            "id": int(line["id"]),
            "text": str(line["text"]),
            "confidence": float(line["confidence"]),
            "boundingBox": [[int(v) for v in pt] for pt in line["boundingBox"]],
            "isVertical": line.get("isVertical"),
            "isTextline": line.get("isTextline"),
            "class_index": int(line["class_index"]) if line.get("class_index") is not None else None,
        })
    tables = None
    if result.get("tables") is not None:
        tables = []
        for t in result["tables"]:
            tables.append({
                "table_index": int(t["table_index"]),
                "layout_bbox": [int(v) for v in t.get("layout_bbox", [])],
                "html": t.get("html"),
                "markdown": t.get("markdown"),
                "num_cells": int(t.get("num_cells", 0)),
            })
    img_info = result.get("img_info", {})
    out: Dict[str, Any] = {
        "text": str(result.get("text", "")),
        "markdown": str(result.get("markdown", result.get("text", ""))),
        "width": int(img_info.get("width", result.get("width", 0))),
        "height": int(img_info.get("height", result.get("height", 0))),
        "lines": lines,
    }
    if tables is not None:
        out["tables"] = tables
    return out


def verify_exact_match(
    actual_raw: Dict[str, Any],
    expected_norm: Dict[str, Any],
    conf_tol: float = 1e-5,
    is_api_page: bool = False,
) -> Dict[str, Any]:
    """
    Verify exact equivalence against golden snapshot.
    When is_api_page=True, actual_raw is an OCRPage JSON dict (no top-level 'text' field).
    """
    diffs: List[str] = []

    if is_api_page:
        actual_markdown = str(actual_raw.get("markdown", ""))
        actual_width = int(actual_raw.get("width", 0))
        actual_height = int(actual_raw.get("height", 0))
        actual_lines = actual_raw.get("lines", [])
        actual_tables = actual_raw.get("tables")
        cer = compute_cer(actual_markdown, expected_norm["markdown"])
    else:
        actual_norm = normalize_ocr_result(actual_raw)
        actual_markdown = actual_norm["markdown"]
        actual_width = actual_norm["width"]
        actual_height = actual_norm["height"]
        actual_lines = actual_norm["lines"]
        actual_tables = actual_norm.get("tables")
        if actual_norm["text"] != expected_norm["text"]:
            diffs.append(
                f"text mismatch (len {len(actual_norm['text'])} vs {len(expected_norm['text'])})"
            )
        cer = compute_cer(actual_norm["text"], expected_norm["text"])

    if actual_markdown != expected_norm["markdown"]:
        diffs.append(
            f"markdown mismatch (len {len(actual_markdown)} vs {len(expected_norm['markdown'])})"
        )
    if (actual_width, actual_height) != (expected_norm["width"], expected_norm["height"]):
        diffs.append(
            f"dimensions mismatch ({actual_width}x{actual_height} vs {expected_norm['width']}x{expected_norm['height']})"
        )

    expected_lines = expected_norm["lines"]
    if len(actual_lines) != len(expected_lines):
        diffs.append(f"line count mismatch ({len(actual_lines)} vs {len(expected_lines)})")
    else:
        for i, (act_l, exp_l) in enumerate(zip(actual_lines, expected_lines)):
            if int(act_l["id"]) != int(exp_l["id"]):
                diffs.append(f"line[{i}].id: {act_l['id']} != {exp_l['id']}")
            if act_l["text"] != exp_l["text"]:
                diffs.append(f"line[{i}].text: {act_l['text']!r} != {exp_l['text']!r}")
            if act_l["boundingBox"] != exp_l["boundingBox"]:
                diffs.append(f"line[{i}].boundingBox: {act_l['boundingBox']} != {exp_l['boundingBox']}")
            if act_l.get("isVertical") != exp_l.get("isVertical"):
                diffs.append(f"line[{i}].isVertical: {act_l.get('isVertical')} != {exp_l.get('isVertical')}")
            if act_l.get("isTextline") != exp_l.get("isTextline"):
                diffs.append(f"line[{i}].isTextline: {act_l.get('isTextline')} != {exp_l.get('isTextline')}")
            if act_l.get("class_index") != exp_l.get("class_index"):
                diffs.append(f"line[{i}].class_index: {act_l.get('class_index')} != {exp_l.get('class_index')}")
            if abs(float(act_l["confidence"]) - float(exp_l["confidence"])) > conf_tol:
                diffs.append(
                    f"line[{i}].confidence: {act_l['confidence']} != {exp_l['confidence']}"
                )
            if len(diffs) >= 10:
                diffs.append("... (truncated additional line diffs)")
                break

    expected_tables = expected_norm.get("tables")
    if expected_tables is not None:
        if actual_tables is None:
            diffs.append("tables missing (expected non-None)")
        elif len(actual_tables) != len(expected_tables):
            diffs.append(f"table count mismatch ({len(actual_tables)} vs {len(expected_tables)})")
        else:
            for ti, (act_t, exp_t) in enumerate(zip(actual_tables, expected_tables)):
                for key in ("table_index", "layout_bbox", "html", "markdown", "num_cells"):
                    if act_t.get(key) != exp_t.get(key):
                        diffs.append(f"tables[{ti}].{key} mismatch")
    elif actual_tables is not None and len(actual_tables) > 0:
        diffs.append(f"unexpected tables present ({len(actual_tables)})")

    return {
        "matched": len(diffs) == 0,
        "cer_delta": cer,
        "num_diffs": len(diffs),
        "diffs": diffs,
    }


def summarize_samples(values_ms: Sequence[float]) -> Dict[str, Any]:
    if not values_ms:
        return {"n": 0, "median_ms": 0.0, "mean_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "iqr_ms": 0.0}
    arr = np.asarray(values_ms, dtype=np.float64)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    p95 = float(np.percentile(arr, 95))
    return {
        "n": int(arr.size),
        "median_ms": round(float(q50), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p95_ms": round(p95, 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "iqr_ms": round(float(q75 - q25), 3),
    }


def _get_cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _get_git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def collect_env_metadata() -> Dict[str, Any]:
    env_snapshot = {k: os.environ.get(k) for k in ENV_KEYS_TO_RECORD if k in os.environ}
    return {
        "git_sha": _get_git_sha(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_model": _get_cpu_model(),
        "cpu_count": os.cpu_count(),
        "onnxruntime_version": ort.__version__,
        "onnxruntime_providers": ort.get_available_providers(),
        "opencv_version": cv2.__version__,
        "opencv_num_threads": cv2.getNumThreads(),
        "pillow_version": PIL.__version__,
        "numpy_version": np.__version__,
        "env": env_snapshot,
    }
