import sys
import os
import time
import threading
from contextlib import contextmanager, nullcontext
from types import MethodType
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from defusedxml import ElementTree as ET
# defusedxmlはXMLパース専用でSubElementを提供しないため、
# XML要素の生成には標準ライブラリを使用する（セキュリティリスクなし）
from xml.etree.ElementTree import SubElement
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from yaml import safe_load

# Add submodule src to path to allow imports from it
# This is necessary because the ndlocr-lite submodule expects its internal structure to be on the PYTHONPATH.
SUBMODULE_SRC = Path(__file__).resolve().parent.parent.parent / "extern" / "ndlocr-lite" / "src"
if str(SUBMODULE_SRC) not in sys.path:
    sys.path.append(str(SUBMODULE_SRC))

from deim import DEIM  # noqa: E402
from parseq import PARSEQ  # noqa: E402
from reading_order.xy_cut.eval import eval_xml  # noqa: E402
from ndl_parser import convert_to_xml_string3  # noqa: E402
from character_inclusion import apply_character_inclusion  # noqa: E402
from ocr import build_markdown_text_from_page, _normalize_markdown_styles  # noqa: E402
from tablecenternet import (  # noqa: E402
    TableCenterNetRecognizer,
    cells_to_markdown,
    fixed_input_hw,
    infer_tables_from_page,
)

try:
    from tcy_wrapper import TateChuYokoWrapper as _BaseTateChuYokoWrapper  # noqa: E402
except ImportError:
    _BaseTateChuYokoWrapper = None

_ORIG_ORT_INFERENCE_SESSION = ort.InferenceSession
_ORT_SESSION_PATCH_LOCK = threading.Lock()


def _parse_int_env(name: str, default: int, min_val: int = 1) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return max(min_val, int(raw))
    except ValueError:
        return default


def _fast_parseq_preprocess(recognizer: Any, img: np.ndarray) -> np.ndarray:
    """Lossless contiguous NCHW preprocessing using OpenCV blobFromImage."""
    h, w = img.shape[:2]
    if h > w * 0.8:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    resized = cv2.resize(
        img,
        (recognizer.input_width, recognizer.input_height),
        interpolation=cv2.INTER_LINEAR,
    )
    return cv2.dnn.blobFromImage(
        resized,
        scalefactor=1.0 / 127.5,
        mean=(127.5, 127.5, 127.5),
        swapRB=True,
    )


def _fast_deim_preprocess(detector: Any, img: np.ndarray) -> np.ndarray:
    """Lossless DEIM preprocessing avoiding large intermediate zero-allocated numpy buffers."""
    h, w = img.shape[:2]
    max_wh = max(h, w)
    detector.image_width = max_wh
    detector.image_height = max_wh
    pil_src = Image.fromarray(img)
    if h == w:
        pil_resized = pil_src.resize((detector.input_width, detector.input_height))
    else:
        padded = Image.new("RGB", (max_wh, max_wh), (0, 0, 0))
        padded.paste(pil_src, (0, 0))
        pil_resized = padded.resize((detector.input_width, detector.input_height))
    arr = np.asarray(pil_resized, dtype=np.float32)
    arr *= detector._fast_scale
    arr += detector._fast_shift
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[np.newaxis, :, :, :])


if _BaseTateChuYokoWrapper is not None:
    class FastTateChuYokoWrapper(_BaseTateChuYokoWrapper):
        """
        Mathematically equivalent TCY wrapper that eliminates the unused 720k-element
        per-line _softmax computation and vectorizes horizontal/vertical ink segmentation.
        """

        def _read_with_confidence(
            self, img: np.ndarray, rotate: bool = True
        ) -> Tuple[str, List[float]]:
            if img is None or img.size == 0:
                return "", []
            rec = self._rec
            input_tensor = (
                rec.preprocess(img) if rotate else self._preprocess_no_rotation(img)
            )
            outputs = rec.session.run(
                rec.output_names, {rec.input_names[0]: input_tensor}
            )[0]
            # argmax(softmax(outputs)) == argmax(outputs) since exp is strictly monotonic
            indices = np.argmax(outputs[0], axis=1)
            stop_idx = np.where(indices == 0)[0]
            end_pos = int(stop_idx[0]) if stop_idx.size > 0 else len(indices)
            char_indices = indices[:end_pos].tolist()
            text = "".join([rec.charlist[i - 1] for i in char_indices])
            return text, []

        def _preprocess_no_rotation(self, img: np.ndarray) -> np.ndarray:
            rec = self._rec
            resized = cv2.resize(
                img, (rec.input_width, rec.input_height), interpolation=cv2.INTER_LINEAR
            )
            return cv2.dnn.blobFromImage(
                resized,
                scalefactor=1.0 / 127.5,
                mean=(127.5, 127.5, 127.5),
                swapRB=True,
            )

        def _segment_blocks(self, img: np.ndarray) -> List[Tuple[int, int]]:
            if img.ndim == 3:
                gray = (img.sum(axis=2, dtype=np.uint16) // 3).astype(np.uint8)
            else:
                gray = img
            threshold = int(np.mean(gray))
            is_ink = (gray < threshold).any(axis=1)
            if not is_ink.any():
                return []
            padded = np.empty(is_ink.size + 2, dtype=np.int8)
            padded[0] = 0
            padded[-1] = 0
            padded[1:-1] = is_ink
            diff = np.diff(padded)
            starts = np.flatnonzero(diff == 1).tolist()
            ends = np.flatnonzero(diff == -1).tolist()
            merged: List[Tuple[int, int]] = []
            for start, end in zip(starts, ends):
                if merged and start - merged[-1][1] < self.seg_min_gap:
                    merged[-1] = (merged[-1][0], end)
                else:
                    merged.append((start, end))
            return merged

        def _count_horizontal_components(self, segment: np.ndarray) -> int:
            if segment.ndim == 3:
                gray = (segment.sum(axis=2, dtype=np.uint16) // 3).astype(np.uint8)
            else:
                gray = segment
            threshold = int(np.mean(gray))
            col_sum = np.count_nonzero(gray < threshold, axis=0)
            max_col = int(col_sum.max()) if col_sum.size > 0 else 0
            if max_col == 0:
                return 0
            ink_threshold = max_col * self.ink_threshold_ratio
            is_ink = col_sum > ink_threshold
            padded = np.empty(is_ink.size + 2, dtype=np.int8)
            padded[0] = 0
            padded[-1] = 0
            padded[1:-1] = is_ink
            return int(np.count_nonzero(np.diff(padded) == 1))
else:
    FastTateChuYokoWrapper = None


class _IOBindingSessionProxy:
    """Wraps an ONNX Runtime InferenceSession to execute via IOBinding (CUDA/CPU)."""

    def __init__(self, session: Any, device_type: str = "cuda"):
        self._session = session
        self._device_type = device_type
        self._all_output_names = [o.name for o in session.get_outputs()]

    def run(self, output_names, input_feed, run_options=None):
        io_binding = self._session.io_binding()
        try:
            use_cuda_ortvalue = (
                self._device_type == "cuda"
                and isinstance(self._session, _ORIG_ORT_INFERENCE_SESSION)
            )
        except TypeError:
            use_cuda_ortvalue = False

        bound_ortvalues: List[Any] = []
        for name, arr in input_feed.items():
            c_arr = np.ascontiguousarray(arr)
            if use_cuda_ortvalue and c_arr.dtype == np.float32:
                ort_val = ort.OrtValue.ortvalue_from_numpy(c_arr, "cuda", 0)
                bound_ortvalues.append(ort_val)
                io_binding.bind_ortvalue_input(name, ort_val)
            else:
                io_binding.bind_cpu_input(name, c_arr)

        targets = self._all_output_names if output_names is None else output_names
        for out_name in targets:
            io_binding.bind_output(out_name, self._device_type)

        if hasattr(io_binding, "synchronize_inputs"):
            io_binding.synchronize_inputs()
        if run_options is not None:
            self._session.run_with_iobinding(io_binding, run_options)
        else:
            self._session.run_with_iobinding(io_binding)
        if hasattr(io_binding, "synchronize_outputs"):
            io_binding.synchronize_outputs()
        return io_binding.copy_outputs_to_cpu()

    def __getattr__(self, name: str):
        return getattr(self._session, name)


class RecogLine:
    """
    Data class representing a line image and its metadata for recognition.
    Supports comparison for sorting based on original detection index.
    """
    def __init__(self, npimg: np.ndarray, idx: int, pred_char_cnt: int, pred_str: str = ""):
        self.npimg = npimg
        self.idx = idx
        self.pred_char_cnt = pred_char_cnt
        self.pred_str = pred_str

    def __lt__(self, other):
        return self.idx < other.idx

class NDLOCREngine:
    """
    Wrapper for the NDLOCR-Lite engine.
    Handles layout detection, reading order analysis, and character recognition
    using a multi-model cascading strategy.
    """

    # Constants for cascade logic (thresholds for routing to different models)
    CASCADE_PRED_CHAR_SMALL = 3.0
    CASCADE_PRED_CHAR_MEDIUM = 2.0
    CASCADE_RECOG30_MAX_LEN = 25
    CASCADE_RECOG50_MAX_LEN = 45

    def __init__(
        self,
        device: str = "cpu",
        det_weights: Optional[str] = None,
        det_classes: Optional[str] = None,
        rec_weights: Optional[str] = None,
        rec_weights30: Optional[str] = None,
        rec_weights50: Optional[str] = None,
        rec_classes: Optional[str] = None,
        det_score_threshold: float = 0.2,
        det_conf_threshold: float = 0.25,
        det_iou_threshold: float = 0.2,
        enable_tcy: bool = False,
        enable_character_inclusion: bool = False,
        enable_rich_markdown: bool = False,
        enable_table_structure: bool = False,
        table_weights: Optional[str] = None,
    ):
        """
        Initializes the engine with model paths and detection thresholds.
        Loads ONNX models into memory.
        """
        self.device = device
        self.enable_tcy = enable_tcy
        self.enable_character_inclusion = enable_character_inclusion
        self.enable_rich_markdown = enable_rich_markdown
        self.enable_table_structure = enable_table_structure
        
        # ndlocr-lite 2.0.0 (v2) のデフォルトモデルパス
        base_dir = SUBMODULE_SRC
        self.det_weights = det_weights or str(base_dir / "model" / "deim-s-1024x1024-261124.onnx")
        self.det_classes = det_classes or str(base_dir / "config" / "ndl.yaml")
        self.rec_weights = rec_weights or str(base_dir / "model" / "parseq-ndl-24x768-100-tiny-153epoch-261124.onnx")
        self.rec_weights30 = rec_weights30 or str(base_dir / "model" / "parseq-ndl-24x256-30-tiny-499epoch-261124.onnx")
        self.rec_weights50 = rec_weights50 or str(base_dir / "model" / "parseq-ndl-24x384-50-tiny-278epoch-261124.onnx")
        self.rec_classes = rec_classes or str(base_dir / "config" / "NDLmoji.yaml")
        self.table_weights = table_weights or str(base_dir / "model" / "tablecenternet_s_800_v3.onnx")
        
        self.det_score_threshold = det_score_threshold
        self.det_conf_threshold = det_conf_threshold
        self.det_iou_threshold = det_iou_threshold

        self.detector = None
        self.recognizer100 = None
        self.recognizer30 = None
        self.recognizer50 = None
        self.table_recognizer = None
        self._table_recognizer_lock = threading.Lock()
        self._detector_lock = threading.Lock()

        # Prevent OpenCV's internal thread pool from oversubscribing cores when OCR workers run in parallel
        try:
            cv2.setNumThreads(_parse_int_env("OPENCV_NUM_THREADS", 1, min_val=0))
        except Exception:
            pass
        
        # ThreadPoolExecutor for parallelizing character recognition across lines
        # Allow override via environment variable OCR_MAX_WORKERS, or use a bounded default.
        # Too many concurrent threads calling ORT sessions on CPU causes high contention and thrashing.
        cpu_count = os.cpu_count() or 4
        if self.device.casefold() == "cuda":
            default_workers = min(2, cpu_count)
        else:
            default_workers = min(4, cpu_count)
        max_workers = _parse_int_env("OCR_MAX_WORKERS", default_workers, min_val=1)

        self.executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="ocr_worker"
        )

        self._load_models()

    def _build_session_options_and_providers(
        self,
        model_path: str,
        intra_op_threads: int,
        inter_op_threads: int,
    ) -> Tuple[ort.SessionOptions, List[Any]]:
        opt = ort.SessionOptions()
        opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opt.intra_op_num_threads = intra_op_threads
        opt.inter_op_num_threads = inter_op_threads

        opt_dir = os.getenv("ORT_OPTIMIZED_MODEL_DIR")
        if opt_dir:
            opt_path = Path(opt_dir)
            opt_path.mkdir(parents=True, exist_ok=True)
            opt.optimized_model_filepath = str(
                opt_path / f"{Path(model_path).stem}.{self.device}.opt.onnx"
            )

        available = ort.get_available_providers()
        providers: List[Any] = []
        if self.device.casefold() == "cuda":
            if (
                os.getenv("ORT_ENABLE_TENSORRT", "false").lower() == "true"
                and "TensorrtExecutionProvider" in available
            ):
                default_trt_cache = str(
                    Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
                    / "ndlocr-lite"
                    / "trt_cache"
                )
                trt_cache_dir = os.getenv("ORT_TRT_CACHE_DIR", default_trt_cache)
                Path(trt_cache_dir).mkdir(parents=True, exist_ok=True)
                providers.append(
                    (
                        "TensorrtExecutionProvider",
                        {
                            "trt_fp16_enable": False,
                            "trt_engine_cache_enable": True,
                            "trt_engine_cache_path": trt_cache_dir,
                        },
                    )
                )
            if "CUDAExecutionProvider" in available:
                providers.append(
                    (
                        "CUDAExecutionProvider",
                        {
                            "cudnn_conv_algo_search": os.getenv(
                                "ORT_CUDA_CONV_ALGO_SEARCH", "HEURISTIC"
                            ),
                            "arena_extend_strategy": "kSameAsRequested",
                            "do_copy_in_default_stream": True,
                        },
                    )
                )
            providers.append("CPUExecutionProvider")
        else:
            ep_pref = os.getenv("ORT_EXECUTION_PROVIDER", "cpu").strip().lower()
            if ep_pref == "openvino" and "OpenVINOExecutionProvider" in available:
                providers = [
                    ("OpenVINOExecutionProvider", {"precision": "FP32"}),
                    "CPUExecutionProvider",
                ]
            else:
                providers = ["CPUExecutionProvider"]

        return opt, providers

    def _create_ort_session(
        self,
        model_path: str,
        intra_op_threads: int,
        inter_op_threads: int,
    ) -> ort.InferenceSession:
        opt, providers = self._build_session_options_and_providers(
            str(model_path), intra_op_threads, inter_op_threads
        )
        return ort.InferenceSession(str(model_path), opt, providers=providers)

    def _maybe_wrap_iobinding(self, session: Any, model_kind: str = "detector") -> Any:
        if (
            self.device.casefold() != "cuda"
            or os.getenv("ORT_CUDA_IO_BINDING", "true").lower() != "true"
        ):
            return session

        if model_kind == "detector":
            enabled = os.getenv("ORT_CUDA_IO_BINDING_DETECTOR", "true").lower() == "true"
        elif model_kind == "table":
            enabled = os.getenv("ORT_CUDA_IO_BINDING_TABLE", "true").lower() == "true"
        elif model_kind == "recognizer":
            enabled = os.getenv("ORT_CUDA_IO_BINDING_RECOGNIZER", "false").lower() == "true"
        else:
            enabled = True

        if not enabled:
            return session

        try:
            providers = session.get_providers()
        except Exception:
            providers = []
        if "CUDAExecutionProvider" in providers:
            return _IOBindingSessionProxy(session, device_type="cuda")
        return session

    @contextmanager
    def _intercept_ort_session(self, intra_op_threads: int, inter_op_threads: int):
        if ort.InferenceSession is not _ORIG_ORT_INFERENCE_SESSION:
            yield
            return
        with _ORT_SESSION_PATCH_LOCK:
            def _patched_session(path, *args, **kwargs):
                opt, providers = self._build_session_options_and_providers(
                    str(path), intra_op_threads, inter_op_threads
                )
                return _ORIG_ORT_INFERENCE_SESSION(str(path), opt, providers=providers)

            ort.InferenceSession = _patched_session
            try:
                yield
            finally:
                ort.InferenceSession = _ORIG_ORT_INFERENCE_SESSION

    def _load_models(self):
        """Loads ONNX models for detection and recognition."""
        deim_intra = _parse_int_env("ORT_DEIM_INTRA_OP_NUM_THREADS", 0, min_val=0)
        inter_op = _parse_int_env("ORT_INTER_OP_NUM_THREADS", 1, min_val=1)
        print(f"[INFO] Loading detector from {self.det_weights}")
        det_ctx = (
            self._intercept_ort_session(deim_intra, inter_op)
            if getattr(DEIM, "__module__", "") == "deim"
            else nullcontext()
        )
        with det_ctx:
            self.detector = DEIM(
                model_path=self.det_weights,
                class_mapping_path=self.det_classes,
                score_threshold=self.det_score_threshold,
                conf_threshold=self.det_conf_threshold,
                iou_threshold=self.det_iou_threshold,
                device=self.device
            )
        if hasattr(self.detector, "session") and type(self.detector.session) is _ORIG_ORT_INFERENCE_SESSION:
            self.detector.session = self._maybe_wrap_iobinding(self.detector.session, model_kind="detector")
        if type(self.detector).__name__ == "DEIM":
            self.detector._fast_scale = np.float32(1.0 / 255.0) * self.detector._inv_std
            self.detector._fast_shift = (-self.detector._mean) * self.detector._inv_std
            self.detector.preprocess = MethodType(_fast_deim_preprocess, self.detector)

        print("[INFO] Loading recognizers")
        with open(self.rec_classes, encoding="utf-8") as f:
            charobj = safe_load(f)
        charlist = list(charobj["model"]["charset_train"])
        self.recognizer100 = self._get_recognizer(self.rec_weights, charlist=charlist)
        self.recognizer30 = self._get_recognizer(self.rec_weights30, charlist=charlist)
        self.recognizer50 = self._get_recognizer(self.rec_weights50, charlist=charlist)

        if self.enable_table_structure:
            self._ensure_table_recognizer()

    def _ensure_table_recognizer(self):
        """表構造化モデルをスレッドセーフに遅延ロードする。"""
        if self.table_recognizer is not None:
            return self.table_recognizer
        with self._table_recognizer_lock:
            if self.table_recognizer is None:
                print(f"[INFO] Loading table recognizer from {self.table_weights}")
                tr = TableCenterNetRecognizer(
                    model_path=self.table_weights,
                    device=self.device,
                )
                if type(tr).__name__ == "TableCenterNetRecognizer":
                    table_intra = _parse_int_env("ORT_TABLE_INTRA_OP_NUM_THREADS", 0, min_val=0)
                    inter_op = _parse_int_env("ORT_INTER_OP_NUM_THREADS", 1, min_val=1)
                    raw_sess = self._create_ort_session(self.table_weights, table_intra, inter_op)
                    input_name, input_h, input_w = fixed_input_hw(raw_sess)
                    tr._session = self._maybe_wrap_iobinding(raw_sess, model_kind="table")
                    tr._input_name = input_name
                    tr._input_h = input_h
                    tr._input_w = input_w
                self.table_recognizer = tr
        return self.table_recognizer

    def _get_recognizer(self, weights_path: str, charlist: Optional[List[str]] = None):
        """Helper to initialize a PARSEQ recognizer with a specific weight file."""
        if charlist is None:
            with open(self.rec_classes, encoding="utf-8") as f:
                charobj = safe_load(f)
            charlist = list(charobj["model"]["charset_train"])
        rec_intra = _parse_int_env("ORT_INTRA_OP_NUM_THREADS", 1, min_val=1)
        inter_op = _parse_int_env("ORT_INTER_OP_NUM_THREADS", 1, min_val=1)
        rec_ctx = (
            self._intercept_ort_session(rec_intra, inter_op)
            if getattr(PARSEQ, "__module__", "") == "parseq"
            else nullcontext()
        )
        with rec_ctx:
            recognizer = PARSEQ(model_path=weights_path, charlist=charlist, device=self.device)
        if hasattr(recognizer, "session") and type(recognizer.session) is _ORIG_ORT_INFERENCE_SESSION:
            recognizer.session = self._maybe_wrap_iobinding(recognizer.session, model_kind="recognizer")
        if type(recognizer).__name__ == "PARSEQ":
            recognizer.preprocess = MethodType(_fast_parseq_preprocess, recognizer)
        
        if self.enable_tcy:
            if FastTateChuYokoWrapper is not None:
                recognizer = FastTateChuYokoWrapper(recognizer)
                print(f"[INFO] TCY enabled for recognizer: {weights_path}")
            else:
                try:
                    from tcy_wrapper import TateChuYokoWrapper
                    recognizer = TateChuYokoWrapper(recognizer)
                    print(f"[INFO] TCY enabled for recognizer: {weights_path}")
                except ImportError:
                    print("[WARNING] Could not import TateChuYokoWrapper. TCY will be disabled.")
        
        return recognizer

    def shutdown(self):
        """Shuts down the internal thread pool."""
        self.executor.shutdown(wait=False, cancel_futures=True)

    def _process_cascade(
        self,
        alllineobj: List[RecogLine],
        is_cascade: bool = True,
        stats: Optional[Dict[str, int]] = None,
    ) -> List[str]:
        """
        Barrier-free recognition cascading strategy with LPT (Longest Processing Time first) scheduling.
        1. Routes lines to PARSEQ-100, 50, or 30 based on 'pred_char_cnt' from the detector,
           submitting heaviest tiers first (100 -> 50 -> 30) to prevent tail stragglers.
        2. As any task finishes via wait(FIRST_COMPLETED), overflow lines immediately submit
           to the next larger tier without waiting for the rest of the current tier.
        3. Extremely long horizontal lines (>=98 chars) are split into two halves and submitted
           immediately to PARSEQ-100.
        """
        if stats is not None:
            stats.setdefault("r30", 0)
            stats.setdefault("r50", 0)
            stats.setdefault("r100", 0)
            stats.setdefault("split200", 0)

        if not alllineobj:
            return []

        targetdflist30: List[Tuple[int, RecogLine]] = []
        targetdflist50: List[Tuple[int, RecogLine]] = []
        targetdflist100: List[Tuple[int, RecogLine]] = []

        for orig_pos, lineobj in enumerate(alllineobj):
            if lineobj.pred_char_cnt == self.CASCADE_PRED_CHAR_SMALL and is_cascade:
                targetdflist30.append((orig_pos, lineobj))
            elif lineobj.pred_char_cnt == self.CASCADE_PRED_CHAR_MEDIUM and is_cascade:
                targetdflist50.append((orig_pos, lineobj))
            else:
                targetdflist100.append((orig_pos, lineobj))

        # pending maps Future -> (tier, orig_pos, lineobj, split_meta)
        # split_meta is None for normal lines, or (split_id, part_idx) for split halves
        pending: Dict[Future, Tuple[str, int, RecogLine, Optional[Tuple[int, int]]]] = {}
        split_buffers: Dict[int, List[Optional[str]]] = {}
        next_split_id = 0
        finalized: List[Tuple[int, int, str]] = []

        # Submit heaviest models first (LPT: 100 -> 50 -> 30) to minimize tail latency
        try:
            for orig_pos, lineobj in targetdflist100:
                if stats is not None:
                    stats["r100"] += 1
                fut = self.executor.submit(self.recognizer100.read, lineobj.npimg)
                pending[fut] = ("100", orig_pos, lineobj, None)
            for orig_pos, lineobj in targetdflist50:
                if stats is not None:
                    stats["r50"] += 1
                fut = self.executor.submit(self.recognizer50.read, lineobj.npimg)
                pending[fut] = ("50", orig_pos, lineobj, None)
            for orig_pos, lineobj in targetdflist30:
                if stats is not None:
                    stats["r30"] += 1
                fut = self.executor.submit(self.recognizer30.read, lineobj.npimg)
                pending[fut] = ("30", orig_pos, lineobj, None)

            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    tier, orig_pos, lineobj, split_meta = pending.pop(fut)
                    pred_str = fut.result()

                    if tier == "30":
                        if len(pred_str) >= self.CASCADE_RECOG30_MAX_LEN:
                            if stats is not None:
                                stats["r50"] += 1
                            next_fut = self.executor.submit(self.recognizer50.read, lineobj.npimg)
                            pending[next_fut] = ("50", orig_pos, lineobj, None)
                        else:
                            lineobj.pred_str = pred_str
                            finalized.append((lineobj.idx, orig_pos, pred_str))
                    elif tier == "50":
                        if len(pred_str) >= self.CASCADE_RECOG50_MAX_LEN:
                            if stats is not None:
                                stats["r100"] += 1
                            next_fut = self.executor.submit(self.recognizer100.read, lineobj.npimg)
                            pending[next_fut] = ("100", orig_pos, lineobj, None)
                        else:
                            lineobj.pred_str = pred_str
                            finalized.append((lineobj.idx, orig_pos, pred_str))
                    elif tier == "100":
                        lineobj.pred_str = pred_str
                        if (
                            len(pred_str) >= 98
                            and lineobj.npimg is not None
                            and lineobj.npimg.shape[0] < lineobj.npimg.shape[1]
                        ):
                            baseimg = lineobj.npimg
                            mid = baseimg.shape[1] // 2
                            split_id = next_split_id
                            next_split_id += 1
                            split_buffers[split_id] = [None, None]
                            if stats is not None:
                                stats["split200"] += 2
                            f1 = self.executor.submit(
                                self.recognizer100.read, baseimg[:, :mid, :]
                            )
                            f2 = self.executor.submit(
                                self.recognizer100.read, baseimg[:, mid:, :]
                            )
                            pending[f1] = ("200", orig_pos, lineobj, (split_id, 0))
                            pending[f2] = ("200", orig_pos, lineobj, (split_id, 1))
                        else:
                            finalized.append((lineobj.idx, orig_pos, pred_str))
                    else:  # tier == "200" (split halves)
                        assert split_meta is not None
                        split_id, part_idx = split_meta
                        buf = split_buffers[split_id]
                        buf[part_idx] = pred_str
                        if buf[0] is not None and buf[1] is not None:
                            combined_str = buf[0] + buf[1]
                            del split_buffers[split_id]
                            lineobj.pred_str = combined_str
                            finalized.append((lineobj.idx, orig_pos, combined_str))
        except Exception:
            for fut in pending:
                fut.cancel()
            raise

        # Re-sort results to original detection order (preserving stability on equal idx)
        finalized.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in finalized]

    def _ocr_internal(
        self,
        pil_image: Image.Image,
        img_name: str = "image.jpg",
        enable_character_inclusion: Optional[bool] = None,
        enable_rich_markdown: Optional[bool] = None,
        enable_table_structure: Optional[bool] = None,
        timings: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        t_start = time.perf_counter_ns() if timings is not None else 0

        t0 = time.perf_counter_ns() if timings is not None else 0
        rgb_img = pil_image if pil_image.mode == "RGB" else pil_image.convert("RGB")
        img = np.asarray(rgb_img)
        img_h, img_w = img.shape[:2]
        decode_rgb_ns = (time.perf_counter_ns() - t0) if timings is not None else 0

        # 1. Detection (DEIM mutates self.image_width/height during preprocess, so guard with a lock)
        t0 = time.perf_counter_ns() if timings is not None else 0
        with self._detector_lock:
            detections = self.detector.detect(img)
        deim_detect_ns = (time.perf_counter_ns() - t0) if timings is not None else 0
        classeslist = list(self.detector.classes.values())

        # Prepare data for NDL-style XML conversion
        resultobj = [
            {0: []},
            {i: [] for i in range(17)}
        ]
        for det in detections:
            xmin, ymin, xmax, ymax = det["box"]
            conf = det["confidence"]
            char_count = det.get("pred_char_count", 100.0)  # v1.2.1 uses char_count in resultobj
            markdown_style = det.get("pred_markdown_style", 0.0)  # v2.0.0 で追加された Markdown スタイル予測値
            if det["class_index"] == 0:
                resultobj[0][0].append([xmin, ymin, xmax, ymax])
            # v2.0.0 に合わせて markdown_style も渡す
            resultobj[1][det["class_index"]].append([xmin, ymin, xmax, ymax, conf, char_count, markdown_style])

        # Security: Sanitize img_name to prevent XML injection
        safe_img_name = "".join(c for c in img_name if c.isalnum() or c in "._- ")

        # 2 & 3. Convert Detections to XML, parse securely, and run reading order
        t0 = time.perf_counter_ns() if timings is not None else 0
        xmlstr = convert_to_xml_string3(img_w, img_h, safe_img_name, classeslist, resultobj)
        xmlstr = "<OCRDATASET>" + xmlstr + "</OCRDATASET>"
        root = ET.fromstring(xmlstr)
        eval_xml(root, logger=None)
        xml_and_ro_ns = (time.perf_counter_ns() - t0) if timings is not None else 0

        # Extract line images based on logical reading order from XML
        alllineobj = []
        lines = root.findall(".//LINE")

        tatelinecnt = 0
        alllinecnt = 0

        for idx, lineobj in enumerate(lines):
            xmin = int(lineobj.get("X"))
            ymin = int(lineobj.get("Y"))
            line_w = int(lineobj.get("WIDTH"))
            line_h = int(lineobj.get("HEIGHT"))
            try:
                pred_char_cnt = float(lineobj.get("PRED_CHAR_CNT"))
            except (ValueError, TypeError):
                pred_char_cnt = 100.0

            if line_h > line_w:
                tatelinecnt += 1
            alllinecnt += 1

            lineimg = img[ymin:ymin+line_h, xmin:xmin+line_w, :]
            alllineobj.append(RecogLine(lineimg, idx, pred_char_cnt))

        # Fallback: if XY-Cut fails to find lines but we have detections
        if len(alllineobj) == 0 and len(detections) > 0:
            page = root.find("PAGE")
            for idx, det in enumerate(detections):
                xmin, ymin, xmax, ymax = det["box"]
                line_w = int(xmax - xmin)
                line_h = int(ymax - ymin)
                if line_w > 0 and line_h > 0:
                    line_elem = SubElement(page, "LINE")
                    c_idx = int(det["class_index"])
                    type_name = classeslist[c_idx] if c_idx < len(classeslist) else "本文"
                    line_elem.set("TYPE", type_name)
                    line_elem.set("X", str(int(xmin)))
                    line_elem.set("Y", str(int(ymin)))
                    line_elem.set("WIDTH", str(line_w))
                    line_elem.set("HEIGHT", str(line_h))
                    line_elem.set("CONF", f"{det['confidence']:0.3f}")
                    pred_char_cnt = det.get("pred_char_count", 100.0)
                    line_elem.set("PRED_CHAR_CNT", f"{pred_char_cnt:0.3f}")
                    pred_markdown_style = det.get("pred_markdown_style", 0.0)
                    line_elem.set("PRED_MARKDOWN", f"{pred_markdown_style:0.0f}")
                    if line_h > line_w:
                        tatelinecnt += 1
                    alllinecnt += 1
                    lineimg = img[int(ymin):int(ymax), int(xmin):int(xmax), :]
                    alllineobj.append(RecogLine(lineimg, idx, pred_char_cnt))
            lines = root.findall(".//LINE")

        # 4. Recognition (using cascade and thread pool)
        cascade_stats: Optional[Dict[str, int]] = {} if timings is not None else None
        t0 = time.perf_counter_ns() if timings is not None else 0
        if cascade_stats is not None:
            resultlinesall = self._process_cascade(alllineobj, is_cascade=True, stats=cascade_stats)
        else:
            resultlinesall = self._process_cascade(alllineobj, is_cascade=True)
        parseq_cascade_ns = (time.perf_counter_ns() - t0) if timings is not None else 0

        # 異体字包摂（有効時のみ適用）
        use_char_inclusion = (
            self.enable_character_inclusion
            if enable_character_inclusion is None
            else enable_character_inclusion
        )
        t0 = time.perf_counter_ns() if timings is not None else 0
        if use_char_inclusion:
            resultlinesall = [apply_character_inclusion(text) for text in resultlinesall]
        char_inclusion_ns = (time.perf_counter_ns() - t0) if timings is not None else 0

        # v1.2.1 Verticality check (Reverse text order if majority vertical)
        if alllinecnt > 0 and tatelinecnt / alllinecnt > 0.5:
            full_text = "\n".join(resultlinesall[::-1])
        else:
            full_text = "\n".join(resultlinesall)

        # Format results into final JSON structure
        resjsonarray = []
        for idx, lineobj in enumerate(lines):
            lineobj.set("STRING", resultlinesall[idx])
            xmin = int(lineobj.get("X"))
            ymin = int(lineobj.get("Y"))
            line_w = int(lineobj.get("WIDTH"))
            line_h = int(lineobj.get("HEIGHT"))
            try:
                conf = float(lineobj.get("CONF"))
            except (ValueError, TypeError):
                conf = 0.0

            # XML TYPE -> c_idx (v1.2.1 improvement)
            type_str = lineobj.get("TYPE", "")
            c_idx = classeslist.index(type_str) if type_str in classeslist else 1

            jsonobj = {
                "boundingBox": [[xmin, ymin], [xmin, ymin+line_h], [xmin+line_w, ymin+line_h], [xmin+line_w, ymin]],
                "id": idx,
                "isVertical": "true" if line_h > line_w else "false",
                "text": resultlinesall[idx],
                "isTextline": "true",
                "confidence": conf,
                "class_index": c_idx
            }
            resjsonarray.append(jsonobj)

        # 表構造化の実行（有効かつページ内に表ブロックが存在する場合のみ）
        use_table_structure = (
            self.enable_table_structure
            if enable_table_structure is None
            else enable_table_structure
        )
        tables_result: Optional[List[Dict[str, Any]]] = None
        table_markdowns: Optional[List[Dict[str, Any]]] = None
        page_elem = root.find("PAGE")

        t0 = time.perf_counter_ns() if timings is not None else 0
        if use_table_structure and page_elem is not None:
            has_table_block = any(
                (b.get("TYPE") or "").strip() == "表組"
                for b in page_elem.findall(".//BLOCK")
            )
            if not has_table_block:
                tables_result = []
                table_markdowns = []
            else:
                table_recognizer = self._ensure_table_recognizer()
                page_xml = ET.tostring(page_elem, encoding="unicode")
                _, raw_tables = infer_tables_from_page(
                    img,
                    {"page_xml": page_xml, "json_lines": resjsonarray},
                    table_recognizer,
                )
                tables_result = []
                table_markdowns = []
                for item in raw_tables:
                    cells = list(item.get("cells", []))
                    table_md = "" if item.get("error") else cells_to_markdown(cells)
                    tables_result.append({
                        "table_index": int(item.get("table_index", 1)),
                        "layout_bbox": [int(v) for v in item.get("layout_bbox", [])],
                        "html": item.get("html"),
                        "markdown": table_md,
                        "num_cells": int(item.get("num_cells", len(cells))),
                    })
                    table_markdowns.append({
                        "markdown": table_md,
                        "layout_bbox": item.get("layout_bbox"),
                        "table_index": item.get("table_index"),
                        "source_table_indexes": item.get("source_table_indexes"),
                    })
        table_structure_ns = (time.perf_counter_ns() - t0) if timings is not None else 0

        # 構造化 Markdown の生成（有効時のみ適用）
        use_rich_markdown = (
            self.enable_rich_markdown
            if enable_rich_markdown is None
            else enable_rich_markdown
        )
        markdown_output = full_text
        t0 = time.perf_counter_ns() if timings is not None else 0
        if use_rich_markdown and page_elem is not None:
            markdown_styles = _normalize_markdown_styles(
                getattr(self.detector, "markdown_styles", None)
            )
            rich_md = build_markdown_text_from_page(
                page_elem,
                table_markdowns=table_markdowns,
                markdown_styles=markdown_styles,
            )
            if rich_md:
                markdown_output = rich_md
        rich_markdown_ns = (time.perf_counter_ns() - t0) if timings is not None else 0

        response: Dict[str, Any] = {
            "text": full_text,
            "markdown": markdown_output,
            "lines": resjsonarray,
            "img_info": {
                "width": img_w,
                "height": img_h,
                "name": img_name
            }
        }
        if tables_result is not None:
            response["tables"] = tables_result

        if timings is not None:
            total_ns = time.perf_counter_ns() - t_start
            measured_ns = (
                decode_rgb_ns
                + deim_detect_ns
                + xml_and_ro_ns
                + parseq_cascade_ns
                + char_inclusion_ns
                + table_structure_ns
                + rich_markdown_ns
            )
            other_ns = max(0, total_ns - measured_ns)
            timings["phases_ms"] = {
                "total_ms": total_ns / 1e6,
                "decode_rgb_ms": decode_rgb_ns / 1e6,
                "deim_detect_ms": deim_detect_ns / 1e6,
                "xml_and_ro_ms": xml_and_ro_ns / 1e6,
                "parseq_cascade_ms": parseq_cascade_ns / 1e6,
                "table_structure_ms": table_structure_ns / 1e6,
                "rich_markdown_ms": rich_markdown_ns / 1e6,
                "char_inclusion_ms": char_inclusion_ns / 1e6,
                "other_ms": other_ns / 1e6,
            }
            timings["cascade_calls"] = cascade_stats or {}

        return response

    def ocr(
        self,
        pil_image: Image.Image,
        img_name: str = "image.jpg",
        enable_character_inclusion: Optional[bool] = None,
        enable_rich_markdown: Optional[bool] = None,
        enable_table_structure: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Main OCR pipeline.
        1. Layout Detection
        2. XML Representation
        3. Reading Order
        4. Recognition
        """
        return self._ocr_internal(
            pil_image=pil_image,
            img_name=img_name,
            enable_character_inclusion=enable_character_inclusion,
            enable_rich_markdown=enable_rich_markdown,
            enable_table_structure=enable_table_structure,
            timings=None,
        )

    def ocr_profiled(
        self,
        pil_image: Image.Image,
        img_name: str = "image.jpg",
        enable_character_inclusion: Optional[bool] = None,
        enable_rich_markdown: Optional[bool] = None,
        enable_table_structure: Optional[bool] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Run OCR pipeline with per-phase timing breakdown and cascade call statistics."""
        timings: Dict[str, Any] = {}
        result = self._ocr_internal(
            pil_image=pil_image,
            img_name=img_name,
            enable_character_inclusion=enable_character_inclusion,
            enable_rich_markdown=enable_rich_markdown,
            enable_table_structure=enable_table_structure,
            timings=timings,
        )
        return result, timings
