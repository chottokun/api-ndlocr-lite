import asyncio
import base64
import io
import json
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import onnxruntime as ort
from PIL import Image

import src.core.engine as engine_mod
from deim import DEIM
from parseq import PARSEQ
import tcy_wrapper
from src.api.image_utils import _prepare_rgb_pil_image
from src.api.job_store import InMemoryJobStore
from src.api.main import app
from src.core.engine import (
    FastTateChuYokoWrapper,
    NDLOCREngine,
    RecogLine,
    _IOBindingSessionProxy,
    _fast_deim_preprocess,
    _fast_parseq_preprocess,
    _parse_int_env,
)
from src.schemas.ocr import OCRJobResult


def _make_bare_engine(max_workers: int = 2) -> NDLOCREngine:
    engine = NDLOCREngine.__new__(NDLOCREngine)
    engine.device = "cpu"
    engine.enable_tcy = False
    engine.enable_character_inclusion = False
    engine.enable_rich_markdown = False
    engine.enable_table_structure = False
    engine.detector = MagicMock()
    engine.detector.classes = {0: "本文", 1: "本文"}
    engine.detector.markdown_styles = {}
    engine.recognizer30 = MagicMock()
    engine.recognizer50 = MagicMock()
    engine.recognizer100 = MagicMock()
    engine.table_recognizer = None
    engine._table_recognizer_lock = threading.Lock()
    engine._detector_lock = threading.Lock()
    engine.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="test_ocr")
    return engine


def _png_bytes(width: int = 64, height: int = 64, color: Tuple[int, int, int] = (255, 255, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


class _RecordingExecutor:
    def __init__(self, inner: ThreadPoolExecutor) -> None:
        self._inner = inner
        self.events: List[str] = []

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future[Any]:
        owner = getattr(fn, "__self__", None)
        tag = getattr(owner, "tag", "unknown")
        self.events.append(tag)
        return self._inner.submit(fn, *args, **kwargs)

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        self._inner.shutdown(wait=wait, cancel_futures=cancel_futures)


def test_parse_int_env_bounds_and_fallback(monkeypatch: Any) -> None:
    monkeypatch.setenv("TEST_INT_ENV", "8")
    assert _parse_int_env("TEST_INT_ENV", 2, min_val=1) == 8
    monkeypatch.setenv("TEST_INT_ENV", "0")
    assert _parse_int_env("TEST_INT_ENV", 2, min_val=1) == 1
    monkeypatch.setenv("TEST_INT_ENV", "invalid")
    assert _parse_int_env("TEST_INT_ENV", 3, min_val=1) == 3


def test_process_cascade_lpt_dispatch_escalation_split_and_stability() -> None:
    engine = _make_bare_engine(max_workers=1)
    try:
        rec30_calls: List[int] = []
        rec50_calls: List[int] = []
        rec100_calls: List[int] = []

        class _MockRec:
            def __init__(self, tag: str) -> None:
                self.tag = tag

            def read(self, npimg: np.ndarray) -> str:
                marker = int(npimg[0, 0, 0])
                if self.tag == "30":
                    rec30_calls.append(marker)
                    if marker == 10:
                        return "A" * 25  # Escalates to 50 (>=25 chars)
                    return f"small_{marker}"
                if self.tag == "50":
                    rec50_calls.append(marker)
                    if marker == 20:
                        return "B" * 45  # Escalates to 100 (>=45 chars)
                    return f"med_{marker}"
                rec100_calls.append(marker)
                if marker == 30:
                    # Wide horizontal split candidate when full width == 40
                    if npimg.shape[1] == 40:
                        return "C" * 98
                    if npimg.shape[1] == 20:
                        return "LEFT_" if int(npimg[0, 1, 0]) == 1 else "RIGHT"
                if marker == 40:
                    # Vertical line with >=98 chars must NOT split
                    return "V" * 98
                return f"big_{marker}"

        recorder = _RecordingExecutor(engine.executor)
        engine.executor = recorder  # type: ignore[assignment]
        engine.recognizer30 = _MockRec("30")
        engine.recognizer50 = _MockRec("50")
        engine.recognizer100 = _MockRec("100")

        img_small = np.full((10, 20, 3), 1, dtype=np.uint8)
        img_esc30_50 = np.full((10, 20, 3), 10, dtype=np.uint8)
        img_esc50_100 = np.full((10, 20, 3), 20, dtype=np.uint8)
        img_split = np.full((10, 40, 3), 30, dtype=np.uint8)
        img_split[:, :20, 0] = 30
        img_split[:, 1, 0] = 1
        img_split[:, 20:, 0] = 30
        img_split[:, 21, 0] = 2
        img_vert = np.full((40, 10, 3), 40, dtype=np.uint8)

        # Intentionally share duplicate idx=5 to verify stable orig_pos tie-breaking,
        # and interleave tiers to prove LPT submits 100 -> 50 -> 30.
        lines = [
            RecogLine(img_small, idx=5, pred_char_cnt=3),
            RecogLine(img_esc50_100, idx=5, pred_char_cnt=2),
            RecogLine(img_split, idx=1, pred_char_cnt=1),
            RecogLine(img_esc30_50, idx=8, pred_char_cnt=3),
            RecogLine(img_vert, idx=2, pred_char_cnt=1),
        ]

        stats: Dict[str, int] = {}
        texts = engine._process_cascade(lines, is_cascade=True, stats=stats)

        # Initial LPT submission order: both tier-100 first, then tier-50, then both tier-30
        assert recorder.events[:5] == ["100", "100", "50", "30", "30"]
        assert texts == [
            "LEFT_RIGHT",   # idx=1 (split & merged)
            "V" * 98,       # idx=2 (vertical not split)
            "small_1",      # idx=5, orig_pos=0
            "big_20",       # idx=5, orig_pos=1 (escalated 50 -> 100)
            "med_10",       # idx=8 (escalated 30 -> 50)
        ]
        assert stats == {"r30": 2, "r50": 2, "r100": 3, "split200": 2}
    finally:
        engine.shutdown()


def test_process_cascade_cancels_pending_on_exception() -> None:
    engine = _make_bare_engine(max_workers=1)
    release_worker = threading.Event()
    try:
        executed: List[int] = []

        def failing_or_blocking_read(npimg: np.ndarray) -> str:
            val = int(npimg[0, 0, 0])
            executed.append(val)
            if val == 0:
                raise RuntimeError("boom")
            if val == 1:
                # Hold the single worker thread until _process_cascade cancels queued item 2
                release_worker.wait(timeout=2.0)
            return "ok"

        engine.recognizer100.read = failing_or_blocking_read
        lines = [
            RecogLine(np.zeros((10, 10, 3), dtype=np.uint8), idx=0, pred_char_cnt=1),
            RecogLine(np.ones((10, 10, 3), dtype=np.uint8), idx=1, pred_char_cnt=1),
            RecogLine(np.full((10, 10, 3), 2, dtype=np.uint8), idx=2, pred_char_cnt=1),
        ]

        raised = False
        try:
            engine._process_cascade(lines, is_cascade=False)
        except RuntimeError as exc:
            raised = True
            assert "boom" in str(exc)
        finally:
            release_worker.set()

        assert raised
        # In any interleaving, item 2 remains queued until after fut.cancel() cancels it
        assert 2 not in executed
    finally:
        release_worker.set()
        engine.shutdown()


def _make_synthetic_tcy_image() -> np.ndarray:
    """Create a vertical stripe image (h=220, w=50) containing a horizontal TCY pair and vertical ink blocks."""
    img = np.full((220, 50, 3), 255, dtype=np.uint8)
    # Normal vertical block near top
    img[10:70, 20:30, :] = 20
    # Horizontal TCY block (height=18 <= 50*0.75=37.5, height >= seg_min_gap=5, 2 columns separated by gap)
    img[95:113, 8:18, :] = 15
    img[95:113, 32:42, :] = 15
    # Normal vertical block near bottom
    img[135:205, 18:32, :] = 25
    return img


def test_fast_tatechuyoko_equivalence_and_skips_softmax(monkeypatch: Any) -> None:
    assert FastTateChuYokoWrapper is not None

    charlist = [chr(ord("あ") + i) for i in range(30)] + [str(d) for d in range(10)]

    class _DummySession:
        def run(self, output_names: Any, input_feed: Dict[str, np.ndarray]) -> List[np.ndarray]:
            tensor = next(iter(input_feed.values()))
            # Deterministic logits per shape/pixel content so block text differs from full text
            seed = int(np.sum(np.abs(tensor)) * 13.0) % 7 + 2
            logits = np.full((1, 16, len(charlist) + 1), -5.0, dtype=np.float32)
            # Trigger block_text longer than full_text when cropped segment runs (seed differs)
            length = 2 if seed % 2 == 0 else 4
            for t in range(length):
                cls_idx = ((seed + t * 3) % len(charlist)) + 1
                logits[0, t, cls_idx] = 8.0
            logits[0, length, 0] = 9.0
            return [logits]

    class _DummyRec:
        input_width = 256
        input_height = 24
        input_names = ["input"]
        output_names = ["output"]
        session = _DummySession()

        def __init__(self) -> None:
            self.charlist = charlist

        def preprocess(self, img: np.ndarray) -> np.ndarray:
            return _fast_parseq_preprocess(self, img)

        def read(self, img: np.ndarray) -> str:
            return "HORIZ"

    rec = _DummyRec()
    orig = tcy_wrapper.TateChuYokoWrapper(rec)
    fast = FastTateChuYokoWrapper(rec)

    tcy_img = _make_synthetic_tcy_image()
    plain_vert = np.full((180, 48, 3), 255, dtype=np.uint8)
    plain_vert[15:165, 20:28, :] = 10
    horiz_img = np.full((32, 160, 3), 255, dtype=np.uint8)
    horiz_img[8:24, 10:150, :] = 30
    gray_img = tcy_img[:, :, 0]

    for sample in (tcy_img, plain_vert):
        assert fast._segment_blocks(sample) == orig._segment_blocks(sample)
        assert fast._count_horizontal_components(sample[90:118, :, :]) == orig._count_horizontal_components(sample[90:118, :, :])
    assert fast._segment_blocks(gray_img) == orig._segment_blocks(gray_img)

    no_rot_fast = fast._preprocess_no_rotation(tcy_img[90:118, :, :])
    no_rot_orig = orig._preprocess_no_rotation(tcy_img[90:118, :, :])
    assert no_rot_fast.flags["C_CONTIGUOUS"]
    assert float(np.max(np.abs(no_rot_fast - no_rot_orig))) < 1e-6

    orig_outputs = [orig.read(sample) for sample in (tcy_img, plain_vert, horiz_img, gray_img)]
    orig_read_conf_text, _ = orig._read_with_confidence(tcy_img, rotate=True)

    def _forbid_softmax(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("_softmax must not be called by FastTateChuYokoWrapper")

    monkeypatch.setattr(tcy_wrapper, "_softmax", _forbid_softmax)

    fast_outputs = [fast.read(sample) for sample in (tcy_img, plain_vert, horiz_img, gray_img)]
    assert fast_outputs == orig_outputs

    fast_read_conf_text, fast_confs = fast._read_with_confidence(tcy_img, rotate=True)
    assert fast_read_conf_text == orig_read_conf_text
    assert fast_confs == []


def test_fast_parseq_and_deim_preprocess_equivalence() -> None:
    rng = np.random.default_rng(42)

    rec = PARSEQ.__new__(PARSEQ)
    rec.input_width = 384
    rec.input_height = 24
    for shape in ((120, 32, 3), (32, 240, 3), (25, 30, 3), (20, 30, 3)):
        img = rng.integers(0, 256, size=shape, dtype=np.uint8)
        ref = PARSEQ.preprocess(rec, img)
        fast = _fast_parseq_preprocess(rec, img)
        assert fast.shape == ref.shape
        assert fast.dtype == np.float32
        assert fast.flags["C_CONTIGUOUS"]
        assert float(np.max(np.abs(fast - ref))) < 1e-6

    det = DEIM.__new__(DEIM)
    det.input_width = 1024
    det.input_height = 1024
    det._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    det._inv_std = np.reciprocal(np.array([0.229, 0.224, 0.225], dtype=np.float32))
    det._fast_scale = np.float32(1.0 / 255.0) * det._inv_std
    det._fast_shift = (-det._mean) * det._inv_std

    det_ref = DEIM.__new__(DEIM)
    det_ref.input_width = 1024
    det_ref.input_height = 1024
    det_ref._mean = det._mean
    det_ref._inv_std = det._inv_std

    for shape in ((100, 100, 3), (120, 80, 3), (80, 120, 3)):
        img = rng.integers(0, 256, size=shape, dtype=np.uint8)
        ref = DEIM.preprocess(det_ref, img)
        fast = _fast_deim_preprocess(det, img)
        assert fast.shape == ref.shape
        assert fast.dtype == np.float32
        assert fast.flags["C_CONTIGUOUS"]
        assert float(np.max(np.abs(fast - ref))) < 1e-6
        assert det.image_width == det_ref.image_width == max(shape[0], shape[1])
        assert det.image_height == det_ref.image_height == max(shape[0], shape[1])


def test_detector_lock_serializes_concurrent_mixed_resolutions() -> None:
    engine = _make_bare_engine(max_workers=2)
    try:
        state_lock = threading.Lock()
        active = 0
        max_active = 0
        corrupted = False

        def guarded_detect(img: np.ndarray) -> List[Dict[str, Any]]:
            nonlocal active, max_active, corrupted
            with state_lock:
                active += 1
                max_active = max(max_active, active)
            expected_max = max(img.shape[0], img.shape[1])
            engine.detector.image_width = expected_max
            engine.detector.image_height = expected_max
            time.sleep(0.015)
            if (
                engine.detector.image_width != expected_max
                or engine.detector.image_height != expected_max
            ):
                corrupted = True
            with state_lock:
                active -= 1
            return []

        engine.detector.detect.side_effect = guarded_detect
        xml_stub = '<PAGE IMAGENAME="x.jpg" WIDTH="100" HEIGHT="100"></PAGE>'

        def run_one(size: Tuple[int, int]) -> None:
            pil_img = Image.new("RGB", size, (255, 255, 255))
            engine.ocr(pil_img, img_name="x.jpg")

        with patch("src.core.engine.convert_to_xml_string3", return_value=xml_stub), \
             patch("src.core.engine.eval_xml"):
            threads = [
                threading.Thread(target=run_one, args=((200, 100) if i % 2 == 0 else (150, 300),))
                for i in range(6)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)

        assert max_active == 1
        assert not corrupted
    finally:
        engine.shutdown()


def test_table_block_precheck_skips_recognizer_when_no_table_block() -> None:
    engine = _make_bare_engine(max_workers=1)
    try:
        img = Image.new("RGB", (100, 100), (255, 255, 255))
        engine.detector.detect.return_value = []
        engine.recognizer100.read.return_value = "本文テスト"

        xml_no_table = """
        <PAGE IMAGENAME="p.jpg" WIDTH="100" HEIGHT="100">
            <BLOCK TYPE="本文" X="0" Y="0" WIDTH="80" HEIGHT="20">
                <LINE X="0" Y="0" WIDTH="80" HEIGHT="20" TYPE="本文" CONF="0.9" PRED_CHAR_CNT="10"/>
            </BLOCK>
        </PAGE>
        """
        with patch("src.core.engine.convert_to_xml_string3", return_value=xml_no_table), \
             patch("src.core.engine.eval_xml"), \
             patch.object(engine, "_ensure_table_recognizer") as mock_ensure:
            res_no_table = engine.ocr(img, img_name="p.jpg", enable_table_structure=True)

        assert not mock_ensure.called
        assert res_no_table["tables"] == []

        xml_with_table = """
        <PAGE IMAGENAME="p.jpg" WIDTH="100" HEIGHT="100">
            <BLOCK TYPE="表組" X="5" Y="5" WIDTH="90" HEIGHT="90">
                <LINE X="10" Y="10" WIDTH="40" HEIGHT="20" TYPE="本文" CONF="0.9" PRED_CHAR_CNT="10"/>
            </BLOCK>
        </PAGE>
        """
        fake_raw_tables = [
            {
                "table_index": 1,
                "layout_bbox": [5, 5, 95, 95],
                "html": "<table><tr><td>セル</td></tr></table>",
                "cells": [{"row": 0, "col": 0, "text": "セル"}],
                "num_cells": 1,
            }
        ]
        with patch("src.core.engine.convert_to_xml_string3", return_value=xml_with_table), \
             patch("src.core.engine.eval_xml"), \
             patch.object(engine, "_ensure_table_recognizer", return_value=MagicMock()) as mock_ensure, \
             patch("src.core.engine.infer_tables_from_page", return_value=("", fake_raw_tables)), \
             patch("src.core.engine.cells_to_markdown", return_value="| セル |\n| --- |"):
            res_table = engine.ocr(img, img_name="p.jpg", enable_table_structure=True)

        assert mock_ensure.call_count == 1
        assert len(res_table["tables"]) == 1
        assert res_table["tables"][0]["markdown"] == "| セル |\n| --- |"
    finally:
        engine.shutdown()


def test_gpu_and_openvino_session_provider_options(monkeypatch: Any, tmp_path: Path) -> None:
    engine = _make_bare_engine(max_workers=1)
    try:
        opt_dir = tmp_path / "opt_models"
        trt_dir = tmp_path / "trt_cache"

        # 1. GPU with TensorRT FP32 strict + CUDA + Optimized model dir
        engine.device = "cuda"
        monkeypatch.setenv("ORT_ENABLE_TENSORRT", "true")
        monkeypatch.setenv("ORT_TRT_CACHE_DIR", str(trt_dir))
        monkeypatch.setenv("ORT_CUDA_CONV_ALGO_SEARCH", "EXHAUSTIVE")
        monkeypatch.setenv("ORT_OPTIMIZED_MODEL_DIR", str(opt_dir))
        monkeypatch.setattr(
            ort,
            "get_available_providers",
            lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        )

        opt, providers = engine._build_session_options_and_providers(
            "/models/deim.onnx", intra_op_threads=2, inter_op_threads=1
        )
        assert opt_dir.exists()
        assert trt_dir.exists()
        assert opt.optimized_model_filepath == str(opt_dir / "deim.cuda.opt.onnx")
        assert providers[0][0] == "TensorrtExecutionProvider"
        assert providers[0][1]["trt_fp16_enable"] is False
        assert providers[0][1]["trt_engine_cache_enable"] is True
        assert providers[0][1]["trt_engine_cache_path"] == str(trt_dir)
        assert providers[1] == (
            "CUDAExecutionProvider",
            {
                "cudnn_conv_algo_search": "EXHAUSTIVE",
                "arena_extend_strategy": "kSameAsRequested",
                "do_copy_in_default_stream": True,
            },
        )
        assert providers[2] == "CPUExecutionProvider"

        # 2. CPU with OpenVINO FP32
        engine.device = "cpu"
        monkeypatch.setenv("ORT_EXECUTION_PROVIDER", "openvino")
        monkeypatch.delenv("ORT_OPTIMIZED_MODEL_DIR", raising=False)
        monkeypatch.setattr(
            ort,
            "get_available_providers",
            lambda: ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
        )
        _, cpu_providers = engine._build_session_options_and_providers(
            "/models/rec.onnx", intra_op_threads=1, inter_op_threads=1
        )
        assert cpu_providers == [
            ("OpenVINOExecutionProvider", {"precision": "FP32"}),
            "CPUExecutionProvider",
        ]
    finally:
        engine.shutdown()


def test_gpu_iobinding_proxy_ortvalue_and_cpu_fallback(monkeypatch: Any) -> None:
    engine = _make_bare_engine(max_workers=1)
    try:
        engine.device = "cuda"
        monkeypatch.setenv("ORT_CUDA_IO_BINDING", "true")

        class _FakeOutput:
            def __init__(self, name: str) -> None:
                self.name = name

        class _FakeIOBinding:
            def __init__(self) -> None:
                self.ortvalue_inputs: List[Tuple[str, Any]] = []
                self.cpu_inputs: List[Tuple[str, np.ndarray]] = []
                self.outputs: List[Tuple[str, str]] = []
                self.synced_in = False
                self.synced_out = False

            def bind_ortvalue_input(self, name: str, ortval: Any) -> None:
                self.ortvalue_inputs.append((name, ortval))

            def bind_cpu_input(self, name: str, arr: np.ndarray) -> None:
                self.cpu_inputs.append((name, arr))

            def bind_output(self, name: str, device_type: str) -> None:
                self.outputs.append((name, device_type))

            def synchronize_inputs(self) -> None:
                self.synced_in = True

            def synchronize_outputs(self) -> None:
                self.synced_out = True

            def copy_outputs_to_cpu(self) -> List[np.ndarray]:
                return [np.array([42.0], dtype=np.float32)]

        class _FakeOrtSession:
            def __init__(self, providers: List[str]) -> None:
                self._providers = providers
                self.last_binding: Optional[_FakeIOBinding] = None
                self.ortvalue_alive_during_run = False

            def get_providers(self) -> List[str]:
                return self._providers

            def get_outputs(self) -> List[_FakeOutput]:
                return [_FakeOutput("out0")]

            def io_binding(self) -> _FakeIOBinding:
                self.last_binding = _FakeIOBinding()
                return self.last_binding

            def run_with_iobinding(self, binding: _FakeIOBinding, run_options: Any = None) -> None:
                # Verify OrtValue wrapper stayed bound & not overwritten
                self.ortvalue_alive_during_run = all(
                    getattr(val, "alive", False) for _, val in binding.ortvalue_inputs
                )

        # Wrap check (Plan A selective defaults: detector & table ON, recognizer OFF)
        monkeypatch.delenv("ORT_CUDA_IO_BINDING_DETECTOR", raising=False)
        monkeypatch.delenv("ORT_CUDA_IO_BINDING_TABLE", raising=False)
        monkeypatch.delenv("ORT_CUDA_IO_BINDING_RECOGNIZER", raising=False)

        raw_cuda_sess = _FakeOrtSession(["CUDAExecutionProvider", "CPUExecutionProvider"])
        proxy = engine._maybe_wrap_iobinding(raw_cuda_sess, model_kind="detector")
        assert isinstance(proxy, _IOBindingSessionProxy)
        assert isinstance(engine._maybe_wrap_iobinding(raw_cuda_sess, model_kind="table"), _IOBindingSessionProxy)
        assert engine._maybe_wrap_iobinding(raw_cuda_sess, model_kind="recognizer") is raw_cuda_sess

        # Per-model overrides
        monkeypatch.setenv("ORT_CUDA_IO_BINDING_RECOGNIZER", "true")
        assert isinstance(engine._maybe_wrap_iobinding(raw_cuda_sess, model_kind="recognizer"), _IOBindingSessionProxy)
        monkeypatch.setenv("ORT_CUDA_IO_BINDING_DETECTOR", "false")
        assert engine._maybe_wrap_iobinding(raw_cuda_sess, model_kind="detector") is raw_cuda_sess
        monkeypatch.delenv("ORT_CUDA_IO_BINDING_DETECTOR", raising=False)

        # Global disable overrides per-model enable
        monkeypatch.setenv("ORT_CUDA_IO_BINDING", "false")
        assert engine._maybe_wrap_iobinding(raw_cuda_sess, model_kind="detector") is raw_cuda_sess
        assert engine._maybe_wrap_iobinding(raw_cuda_sess, model_kind="table") is raw_cuda_sess
        assert engine._maybe_wrap_iobinding(raw_cuda_sess, model_kind="recognizer") is raw_cuda_sess
        monkeypatch.setenv("ORT_CUDA_IO_BINDING", "true")
        monkeypatch.delenv("ORT_CUDA_IO_BINDING_RECOGNIZER", raising=False)

        raw_cpu_sess = _FakeOrtSession(["CPUExecutionProvider"])
        assert engine._maybe_wrap_iobinding(raw_cpu_sess, model_kind="detector") is raw_cpu_sess

        # Case 1: isinstance(session, _ORIG_ORT_INFERENCE_SESSION) -> OrtValue on GPU for float32, CPU bind for int64
        class _FakeOrtValue:
            def __init__(self, arr: np.ndarray, device: str, dev_id: int) -> None:
                self.arr = arr
                self.device = device
                self.dev_id = dev_id
                self.alive = True

        monkeypatch.setattr(engine_mod, "_ORIG_ORT_INFERENCE_SESSION", _FakeOrtSession)
        monkeypatch.setattr(
            ort.OrtValue,
            "ortvalue_from_numpy",
            staticmethod(lambda arr, dev, dev_id: _FakeOrtValue(arr, dev, dev_id)),
        )

        f32_arr = np.ones((1, 3, 4, 4), dtype=np.float32)
        i64_arr = np.array([[640, 640]], dtype=np.int64)
        out = proxy.run(["out0"], {"images": f32_arr, "orig_size": i64_arr})
        assert float(out[0][0]) == 42.0
        assert raw_cuda_sess.last_binding is not None
        assert len(raw_cuda_sess.last_binding.ortvalue_inputs) == 1
        assert raw_cuda_sess.last_binding.ortvalue_inputs[0][0] == "images"
        assert raw_cuda_sess.last_binding.ortvalue_inputs[0][1].device == "cuda"
        assert len(raw_cuda_sess.last_binding.cpu_inputs) == 1
        assert raw_cuda_sess.last_binding.cpu_inputs[0][0] == "orig_size"
        assert raw_cuda_sess.last_binding.outputs == [("out0", "cuda")]
        assert raw_cuda_sess.last_binding.synced_in and raw_cuda_sess.last_binding.synced_out
        assert raw_cuda_sess.ortvalue_alive_during_run

        # Case 2: Fallback bind_cpu_input when session is not an instance of _ORIG_ORT_INFERENCE_SESSION
        class _OtherSession(_FakeOrtSession):
            pass

        monkeypatch.setattr(engine_mod, "_ORIG_ORT_INFERENCE_SESSION", ort.InferenceSession)
        other_sess = _OtherSession(["CUDAExecutionProvider"])
        fallback_proxy = _IOBindingSessionProxy(other_sess, device_type="cuda")
        fallback_proxy.run(None, {"images": f32_arr})
        assert other_sess.last_binding is not None
        assert len(other_sess.last_binding.ortvalue_inputs) == 0
        assert len(other_sess.last_binding.cpu_inputs) == 1
        assert other_sess.last_binding.cpu_inputs[0][0] == "images"
    finally:
        engine.shutdown()


def test_gpu_and_cpu_default_ocr_max_workers(monkeypatch: Any) -> None:
    monkeypatch.delenv("OCR_MAX_WORKERS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)

    with patch("src.core.engine.DEIM"), \
         patch("src.core.engine.PARSEQ"), \
         patch("src.core.engine.safe_load"):
        gpu_eng = NDLOCREngine(device="cuda")
        cpu_eng = NDLOCREngine(device="cpu")
        try:
            assert gpu_eng.executor._max_workers == 2
            assert cpu_eng.executor._max_workers == 4
        finally:
            gpu_eng.shutdown()
            cpu_eng.shutdown()


def test_api_concurrency_semaphore_queue_limit_and_pixel_check(monkeypatch: Any) -> None:
    monkeypatch.setenv("OCR_MAX_CONCURRENT_REQUESTS", "1")
    monkeypatch.setenv("OCR_JOB_QUEUE_MAX_SIZE", "1")

    png = _png_bytes(20, 20)
    b64_uri = f"data:image/png;base64,{base64.b64encode(png).decode('ascii')}"

    state_lock = threading.Lock()
    active_ocr = 0
    peak_ocr = 0
    gate_release = threading.Event()
    first_entered = threading.Event()
    block_first = False

    class _FakeEngine:
        def ocr(
            self,
            pil_image: Image.Image,
            img_name: str = "image.jpg",
            enable_character_inclusion: Optional[bool] = None,
            enable_rich_markdown: Optional[bool] = None,
            enable_table_structure: Optional[bool] = None,
        ) -> Dict[str, Any]:
            nonlocal active_ocr, peak_ocr
            with state_lock:
                active_ocr += 1
                peak_ocr = max(peak_ocr, active_ocr)
            try:
                if block_first:
                    first_entered.set()
                    gate_release.wait(timeout=3.0)
                else:
                    time.sleep(0.03)
                return {
                    "text": "テスト行",
                    "markdown": "テスト行",
                    "lines": [
                        {
                            "boundingBox": [[0, 0], [0, 10], [10, 10], [10, 0]],
                            "id": 0,
                            "isVertical": "false",
                            "text": "テスト行",
                            "isTextline": "true",
                            "confidence": 0.99,
                            "class_index": 1,
                        }
                    ],
                    "img_info": {"width": pil_image.width, "height": pil_image.height, "name": img_name},
                }
            finally:
                with state_lock:
                    active_ocr -= 1

        def shutdown(self) -> None:
            return None

    async def _run() -> None:
        nonlocal block_first
        import src.api.image_utils as image_utils_mod
        import src.api.main as main_mod

        monkeypatch.setattr(main_mod, "NDLOCREngine", lambda **kwargs: _FakeEngine())

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Semaphore=1 serializes concurrent /v1/ocr requests
                resps = await asyncio.gather(
                    *(
                        client.post("/v1/ocr", files={"file": (f"img_{i}.png", png, "image/png")})
                        for i in range(4)
                    )
                )
                assert all(r.status_code == 200 for r in resps)
                assert peak_ocr == 1

                # 2. OpenAI endpoint tool_calls serialization & valid JSON arguments
                oai = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "ndlocr-lite",
                        "messages": [
                            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": b64_uri}}]}
                        ],
                    },
                )
                assert oai.status_code == 200
                args_payload = json.loads(
                    oai.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
                )
                assert args_payload["pages"][0]["lines"][0]["text"] == "テスト行"

                # 3. _prepare_rgb_pil_image is NOT called before MAX_PIXELS rejection
                rgb_calls = 0

                def _spy_prepare(im: Image.Image) -> Image.Image:
                    nonlocal rgb_calls
                    rgb_calls += 1
                    return _prepare_rgb_pil_image(im)

                monkeypatch.setattr(image_utils_mod, "_prepare_rgb_pil_image", _spy_prepare)
                monkeypatch.setattr(main_mod, "_prepare_rgb_pil_image", _spy_prepare)
                monkeypatch.setattr(main_mod, "MAX_PIXELS", 100)  # 20x20=400 > 100

                r_big_mp = await client.post("/v1/ocr", files={"file": ("big.png", png, "image/png")})
                assert r_big_mp.status_code == 400
                r_big_oai = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "ndlocr-lite",
                        "messages": [
                            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": b64_uri}}]}
                        ],
                    },
                )
                assert r_big_oai.status_code == 400
                assert rgb_calls == 0

                # Restore MAX_PIXELS for job queue check
                monkeypatch.setattr(main_mod, "MAX_PIXELS", 100_000_000)

                # 4. Bounded async job queue returns HTTP 503 when saturated
                block_first = True
                try:
                    j1 = await client.post("/v1/ocr/jobs", files={"file": ("j1.png", png, "image/png")})
                    assert j1.status_code == 200
                    # Wait until worker pops j1 and holds the semaphore inside FakeEngine.ocr
                    await asyncio.to_thread(first_entered.wait, 2.0)

                    # Queue maxsize == 1, so j2 fills queue, j3 overflows with 503
                    j2 = await client.post("/v1/ocr/jobs", files={"file": ("j2.png", png, "image/png")})
                    assert j2.status_code == 200
                    j3 = await client.post("/v1/ocr/jobs", files={"file": ("j3.png", png, "image/png")})
                    assert j3.status_code == 503
                    assert j3.json()["detail"] == "OCR job queue is full"
                finally:
                    gate_release.set()
                    block_first = False
                    await app.state.job_queue.join()

    asyncio.run(_run())


def test_in_memory_job_store_lru_ttl_and_thread_safety(monkeypatch: Any) -> None:
    now = [1000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])

    store = InMemoryJobStore(max_size=2, ttl_seconds=10.0)
    store.set("a", OCRJobResult(job_id="a", status="pending"))
    store.set("b", OCRJobResult(job_id="b", status="pending"))
    # Access "a" so "b" becomes LRU
    assert store.get("a") is not None
    store.set("c", OCRJobResult(job_id="c", status="pending"))
    assert store.exists("a")
    assert not store.exists("b")
    assert store.exists("c")

    # Advance past TTL -> entries expire lazily
    now[0] = 1015.0
    assert not store.exists("a")
    assert store.get("c") is None

    # Concurrent multi-threaded stress check
    monkeypatch.undo()
    concurrent_store = InMemoryJobStore(max_size=50, ttl_seconds=60.0)
    errors: List[Exception] = []

    def worker(tid: int) -> None:
        try:
            for k in range(40):
                jid = f"t{tid}_{k}"
                concurrent_store.set(jid, OCRJobResult(job_id=jid, status="completed"))
                concurrent_store.get(jid)
                concurrent_store.exists(jid)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert not errors


def test_ocr_profiled_returns_phase_breakdown_and_cascade_calls() -> None:
    engine = _make_bare_engine(max_workers=1)
    try:
        img = Image.new("RGB", (100, 100), (255, 255, 255))
        engine.detector.detect.return_value = []
        engine.recognizer30.read.return_value = "テスト"
        xml = """
        <PAGE IMAGENAME="prof.jpg" WIDTH="100" HEIGHT="100">
            <LINE X="0" Y="0" WIDTH="60" HEIGHT="20" TYPE="本文" CONF="0.95" PRED_CHAR_CNT="3"/>
        </PAGE>
        """
        with patch("src.core.engine.convert_to_xml_string3", return_value=xml), \
             patch("src.core.engine.eval_xml"):
            result, profile = engine.ocr_profiled(img, img_name="prof.jpg")

        assert result["text"] == "テスト"
        phases = profile["phases_ms"]
        for key in (
            "total_ms",
            "decode_rgb_ms",
            "deim_detect_ms",
            "xml_and_ro_ms",
            "parseq_cascade_ms",
            "table_structure_ms",
            "rich_markdown_ms",
            "char_inclusion_ms",
            "other_ms",
        ):
            assert key in phases
            assert phases[key] >= 0.0
        assert profile["cascade_calls"] == {"r30": 1, "r50": 0, "r100": 0, "split200": 0}
    finally:
        engine.shutdown()


def test_post_semaphore_disconnect_skips_engine_ocr(monkeypatch: Any) -> None:
    """Clients disconnecting while waiting on ocr_semaphore must receive 499 without running engine.ocr."""
    from starlette.requests import Request as StarletteRequest

    monkeypatch.setenv("OCR_MAX_CONCURRENT_REQUESTS", "1")
    png = _png_bytes(16, 16)
    b64_uri = f"data:image/png;base64,{base64.b64encode(png).decode('ascii')}"
    oai_payload = {
        "model": "ndlocr-lite",
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": b64_uri}}]}
        ],
    }

    calls: List[str] = []

    class _CountingFakeEngine:
        def ocr(
            self,
            pil_image: Image.Image,
            img_name: str = "image.jpg",
            enable_character_inclusion: Optional[bool] = None,
            enable_rich_markdown: Optional[bool] = None,
            enable_table_structure: Optional[bool] = None,
        ) -> Dict[str, Any]:
            calls.append(img_name)
            return {
                "text": "ok",
                "markdown": "ok",
                "lines": [],
                "img_info": {"width": pil_image.width, "height": pil_image.height, "name": img_name},
            }

        def shutdown(self) -> None:
            return None

    async def _run() -> None:
        import src.api.main as main_mod

        monkeypatch.setattr(main_mod, "NDLOCREngine", lambda **kwargs: _CountingFakeEngine())

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Normal connected requests invoke engine.ocr and return 200
                r_ok = await client.post("/v1/ocr", files={"file": ("ok.png", png, "image/png")})
                assert r_ok.status_code == 200
                o_ok = await client.post("/v1/chat/completions", json=oai_payload)
                assert o_ok.status_code == 200
                assert calls == ["ok.png", "openai_image.jpg"]

                # 2. Simulate disconnect occurring while waiting on ocr_semaphore for /v1/ocr
                calls.clear()
                disc_checks = 0
                entered_sem_wait = asyncio.Event()

                async def _mock_disc_wait(self: StarletteRequest) -> bool:
                    nonlocal disc_checks
                    disc_checks += 1
                    # 1st check (before semaphore) -> False; 2nd check (after acquiring semaphore) -> True
                    return disc_checks >= 2

                monkeypatch.setattr(StarletteRequest, "is_disconnected", _mock_disc_wait)

                await app.state.ocr_semaphore.acquire()
                try:
                    async def _delayed_release() -> None:
                        await asyncio.sleep(0.03)
                        entered_sem_wait.set()
                        app.state.ocr_semaphore.release()

                    releaser = asyncio.create_task(_delayed_release())
                    r_disc = await client.post("/v1/ocr", files={"file": ("disc.png", png, "image/png")})
                    await releaser
                finally:
                    if not entered_sem_wait.is_set():
                        app.state.ocr_semaphore.release()

                assert r_disc.status_code == 499
                assert r_disc.json()["detail"] == "Client closed connection"
                assert disc_checks == 2
                assert calls == []

                # 3. Same check for /v1/chat/completions
                disc_checks = 0
                entered_sem_wait.clear()
                await app.state.ocr_semaphore.acquire()
                try:
                    async def _delayed_release_oai() -> None:
                        await asyncio.sleep(0.03)
                        entered_sem_wait.set()
                        app.state.ocr_semaphore.release()

                    releaser_oai = asyncio.create_task(_delayed_release_oai())
                    o_disc = await client.post("/v1/chat/completions", json=oai_payload)
                    await releaser_oai
                finally:
                    if not entered_sem_wait.is_set():
                        app.state.ocr_semaphore.release()

                assert o_disc.status_code == 499
                assert o_disc.json()["detail"] == "Client closed connection"
                assert disc_checks == 2
                assert calls == []

    asyncio.run(_run())

