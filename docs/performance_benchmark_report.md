# api-ndlocr-lite パフォーマンス最適化・ベンチマークレポート

本ドキュメントは、`api-ndlocr-lite` に対して **「精度劣化ゼロ（Golden 出力完全一致・並行混在リクエスト時の一貫性 100%）」** を最優先制約として実施した最適化施策（CPU / GPU 両対応）と、3 層ベンチマークおよび検証スイートの実測結果をまとめたレポートです。

> [!NOTE]
> 本レポートには **4 vCPU 環境（CPU）** および **Google Colab GPU 環境（2 vCPU + CUDA, ONNX Runtime `1.32.0`）** の両方の実測ベンチマーク結果を収録しています。全 3 シナリオ（`default` / `full_v2` / `tcy`）× 5 画像および HTTP API 負荷テストにおいて、CPU・GPU ともに **Accuracy Gate 15/15 PASS（差分 0 件）・並行一貫性エラー 0 件** を確認済みです。

---

## 1. 計測環境とベンチマーク手法

### 1.1 ハードウェア・ランタイム環境

- **OS / カーネル**: `Linux-6.18.65-x86_64-with-glibc2.39`
- **CPU**: `Intel(R) Xeon(R) CPU @ 2.30GHz`（4 vCPU）
- **Python**: `3.13.18`
- **主要ライブラリ**:
  - `onnxruntime`: `1.32.0`（利用可能プロバイダ: `['AzureExecutionProvider', 'CPUExecutionProvider']`）
  - `opencv`: `5.1.0`
  - `pillow`: `13.0.0`
  - `numpy`: `2.2.2`
  - `uvicorn[standard]`: `>=0.41.0`（`uvloop==0.24.0`, `httptools==0.9.0`, `watchfiles==1.3.0`）
- **ベースコミット / サブモジュール**: `git_sha=38c5eaa` / `extern/ndlocr-lite` (`1f3adc7af311af1ce4cbbd4d9089f30781d01313`, v2.0.0, 未改変)

### 1.2 サンプルデータとシナリオ

`extern/ndlocr-lite/resource/` 配下の公式サンプル 5 画像と 3 シナリオを対象に、未最適化状態のベースライン出力を `benchmarks/results/golden_baseline.json`（全 15 ケース）として記録し、最適化後のすべてのベンチマークで 100% 完全一致を検証しました。

| サンプル名 | 解像度 | 検出行数 | 特徴 |
| :--- | :--- | ---: | :--- |
| `digidepo_3048008_0025.jpg` | 2048×1366 | 137 | 書籍・表組・旧字体含む（最重負荷） |
| `digidepo_11048278_po_geppo1803_00021.jpg` | 827×1170 | 52 | 縦書き雑誌ページ（中負荷） |
| `digidepo_2531162_0024.jpg` | 2048×1446 | 25 | 高解像度・疎なレイアウト |
| `tategaki2026-04-24-094138.png` | 574×823 | 6 | 縦書き手書き（TCY テスト対象） |
| `yokogaki2026-04-24-103617.png` | 645×461 | 5 | 横書き短文（最軽量） |

- **シナリオ**:
  - `default`: 標準設定（全オプション `False`）
  - `full_v2`: `enable_character_inclusion=True`, `enable_rich_markdown=True`, `enable_table_structure=True`
  - `tcy`: `enable_tcy=True`（縦中横有効）
- **3 層ベンチマーク設計**:
  - **Layer 1 (`benchmarks/bench_engine.py`)**: `NDLOCREngine` 単体のフェーズ別プロファイリング（warmup=1、通常画像 repeats=5、最重画像 heavy_repeats=3）およびプロセス RSS、15/15 Accuracy Gate。
  - **Layer 2 (`benchmarks/bench_api.py`)**: 実 Uvicorn HTTP サーバーに対する単発 E2E（`/v1/ocr` multipart / Base64 JSON、`/v1/chat/completions`、repeats=3）。
  - **Layer 3 (`benchmarks/bench_api.py`)**: 解像度の異なる 5 画像の混在同時リクエスト（`c=1, 2, 4, 8`、負荷中の `/health` 応答性、RSS・CPU%、全レスポンスの Golden 一致検証）および非同期ジョブ投入・ポーリング（`/v1/ocr/jobs`, `num_jobs=8`）。

---

## 2. Accuracy Gate・並行一貫性サマリー

| 検証項目 | Baseline | After (最終) | 判定 |
| :--- | :---: | :---: | :---: |
| Layer 1 Golden 完全一致（5画像 × 3シナリオ = 15ケース） | 15 / 15 PASS | **15 / 15 PASS（差分 0 件）** | PASS |
| Layer 2/3 API 精度・並行混在一貫性エラー数 | **33 件失敗** | **0 件失敗（全リクエスト完全一致）** | **大幅改善** |

### Baseline で発覚した並行レースコンディションの詳細

未最適化のベースライン API ベンチマーク（`baseline_api.json`）では、解像度が異なる画像を並行処理した際に **合計 33 件の精度・座標崩壊** が発生しました（`c=2`: 4/10 件、`c=4`: 7/12 件、`c=8`: 18/24 件、`jobs=8`: 4/8 件）。

- **根本原因**: `extern/ndlocr-lite/src/deim.py` の `DEIM.preprocess()` がインスタンス属性 `self.image_width` / `self.image_height` を書き換えて `postprocess()` でバウンディングボックスをスケーリングするため、複数スレッドから同時に `detector.detect()` を呼ぶと他リクエストの画像サイズで座標が計算される。
- **実測例 (`baseline_api.json`)**: `digidepo_3048008_0025`（2048×1366）が `digidepo_11048278`（827×1170）と同時実行された際、`line[0].boundingBox` が `[[415, 245], ...]` から `[[237, 140], ...]`（約 1170/2048 倍）へ縮小し、切り出し行画像が空文字化し `cer_delta = 0.8818` の劣化が発生しました。
- **対策後 (`final_api.json` / `final_api_w2.json`)**: `NDLOCREngine._detector_lock` および API 側の `OCR_MAX_CONCURRENT_REQUESTS` 制御により、**全同時実行レベル（`c=1, 2, 4, 8`）および非同期ジョブでエラー 0 件**を達成しました。

---

## 3. 実装した最適化施策一覧

| レイヤ | 対象ファイル・シンボル | 施策内容 | 精度への影響 |
| :--- | :--- | :--- | :--- |
| **スレッド安全・並行制御** | [`NDLOCREngine._detector_lock`](../src/core/engine.py#L300) | `DEIM.detect()` を排他制御し、並行実行時の `image_width/height` 破壊を防止 | 並行破壊 33→0 件 |
| **API 過負荷・飢餓防止** | [`src/api/main.py`](../src/api/main.py#L80-L165) | `OCR_MAX_CONCURRENT_REQUESTS`（デフォルト `1`）による `asyncio.Semaphore` + 専用 `ocr_executor`、および `OCR_JOB_QUEUE_MAX_SIZE`（デフォルト `100`）による有界ワーカーキュー（飽和時 HTTP 503）。`uvloop` / `httptools` 導入（`uvicorn[standard]`） | 数値演算非変更（完全一致） |
| **バリアフリー LPT スケジューリング** | [`NDLOCREngine._process_cascade`](../src/core/engine.py#L534-L660) | 100→50→30 の LPT（最重処理先行）投入、`wait(FIRST_COMPLETED)` によるティア間バリア撤廃・即時エスカレーション、`orig_pos` による安定ソート | 出力テキスト・順序完全同一 |
| **推論ランタイム (CPU/GPU)** | [`NDLOCREngine._build_session_options_and_providers`](../src/core/engine.py#L325-L435), [`_IOBindingSessionProxy`](../src/core/engine.py#L179-L222) | `OPENCV_NUM_THREADS=1` 固定、`ORT_DEIM_INTRA_OP_NUM_THREADS` / `ORT_INTRA_OP_NUM_THREADS` / `ORT_INTER_OP_NUM_THREADS` 制御。CPU で `ORT_EXECUTION_PROVIDER=openvino` (FP32) / `ORT_OPTIMIZED_MODEL_DIR` 対応。GPU (`device="cuda"`) で `CUDAExecutionProvider` オプション最適化・`ORT_CUDA_IO_BINDING=true`（`OrtValue` 寿命保持付き zero-copy）・`TensorrtExecutionProvider`（`trt_fp16_enable=False` で FP32 厳守）・GPU 用デフォルト `OCR_MAX_WORKERS=min(2, cpu_count)` | FP32 厳守（INT8/FP16 無効）により完全一致 |
| **前処理・TCY・条件スキップ** | [`_fast_parseq_preprocess`](../src/core/engine.py#L58-L73), [`_fast_deim_preprocess`](../src/core/engine.py#L76-L92), [`FastTateChuYokoWrapper`](../src/core/engine.py#L96-L174) | `cv2.dnn.blobFromImage` による PARSEQ 連続メモリ前処理、DEIM ゼロ埋めバッファ削減、`FastTateChuYokoWrapper` での未使用 `_softmax` 撤去と `np.diff` 高速化、`NDLmoji.yaml` 単一ロード、`<BLOCK TYPE="表組">` 事前判定による表構造化スキップ、RGB ゼロコピー変換 | 浮動小数点差 `< 1e-6`、Golden 15/15 完全一致 |
| **API I/O・ジョブストア** | [`_prepare_rgb_pil_image`](../src/api/image_utils.py#L24-L29), [`InMemoryJobStore`](../src/api/job_store.py#L7-L65) | `MAX_PIXELS` 検証後にデコード＆RGB 変換を実施、`chunks` リスト + `b"".join` 化、OpenAI 応答の `model_dump_json()` 直接結合、`OrderedDict` による償却 O(1) LRU/TTL Eviction | 数値演算非変更（完全一致） |

---

## 4. Layer 1 エンジンベンチマーク（Before vs After）

### 4.1 処理時間・メモリ比較（全 15 ケース Accuracy Gate PASS）

| 指標 / シナリオ | Baseline | Final | 変化 / 改善 |
| :--- | ---: | ---: | :--- |
| **ピーク RSS（全シナリオ通算）** | 2577.87 MB | **2350.36 MB** | **-227.51 MB (-8.8%)** |
| `default` プロセス RSS | 887.73 MB | 888.70 MB | +0.97 MB |
| `full_v2` プロセス RSS | 1837.25 MB | 1832.26 MB | -4.99 MB |
| `tcy` プロセス RSS | 2539.44 MB | **2316.03 MB** | **-223.41 MB (-8.8%)** |

#### `default` シナリオ（中央値 / p95 ms）

| サンプル | 行数 | Base 中央値 | Final 中央値 | 変化 | Base p95 | Final p95 |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| `digidepo_3048008_0025` | 137 | 4907.04 ms | 5022.26 ms | +2.3% (0.98x) | 5342.30 ms | 5104.67 ms |
| `digidepo_11048278_po_geppo1803_00021` | 52 | 2660.15 ms | **2541.36 ms** | **-4.5% (1.05x)** | 2749.76 ms | 2585.13 ms |
| `digidepo_2531162_0024` | 25 | 1948.57 ms | 2014.62 ms | +3.4% (0.97x) | 2002.07 ms | 2068.52 ms |
| `tategaki2026-04-24-094138` | 6 | 1215.95 ms | **1204.38 ms** | **-1.0% (1.01x)** | 1249.28 ms | 1218.13 ms |
| `yokogaki2026-04-24-103617` | 5 | 1196.35 ms | 1218.25 ms | +1.8% (0.98x) | 1210.28 ms | 1262.23 ms |

#### `full_v2` および `tcy` シナリオ（中央値 ms）

| シナリオ | サンプル | Base 中央値 | Final 中央値 | 変化 | 表認識スキップ / 備考 |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `full_v2` | `digidepo_3048008_0025` | 6089.29 ms | **5973.50 ms** | **-1.9% (1.02x)** | `<BLOCK TYPE="表組">` 有（`table_structure_ms`: 1078.03→1010.32 ms） |
| `full_v2` | `digidepo_11048278_po_geppo1803_00021` | 2594.06 ms | 2615.75 ms | +0.8% | 表組なし (`table_structure_ms`: 0.45→0.03 ms, **-93.6%**) |
| `full_v2` | `digidepo_2531162_0024` | 1978.01 ms | **1965.39 ms** | **-0.6% (1.01x)** | 表組なし (`table_structure_ms`: 0.85→0.03 ms, **-96.8%**) |
| `full_v2` | `tategaki2026-04-24-094138` | 1230.02 ms | 1241.20 ms | +0.9% | 表組なし (`table_structure_ms`: 0.15→0.02 ms, **-84.2%**) |
| `full_v2` | `yokogaki2026-04-24-103617` | 1160.59 ms | **1156.32 ms** | **-0.4% (1.00x)** | 表組なし (`table_structure_ms`: 0.16→0.02 ms, **-86.1%**) |
| `tcy` | `digidepo_3048008_0025` | 4997.21 ms | 5089.72 ms | +1.9% | `parseq_cascade_ms`: 3699.78→3586.25 ms (-3.1%) |
| `tcy` | `digidepo_11048278_po_geppo1803_00021` | 2623.72 ms | **2503.09 ms** | **-4.6% (1.05x)** | `parseq_cascade_ms`: 1599.36→1489.23 ms (-6.9%) |
| `tcy` | `digidepo_2531162_0024` | 1938.29 ms | **1876.95 ms** | **-3.2% (1.03x)** | `parseq_cascade_ms`: 806.61→779.70 ms (-3.3%) |
| `tcy` | `tategaki2026-04-24-094138` | 2499.50 ms | 2530.19 ms | +1.2% | 全行で `_softmax` 撤去・TCY 一致 |
| `tcy` | `yokogaki2026-04-24-103617` | 1143.08 ms | 1166.93 ms | +2.1% | 横書き行は直接 `PARSEQ.read` |

### 4.2 フェーズ内訳から分かる CPU 単発レイテンシの構造的ボトルネック

137 行を含む `digidepo_3048008_0025`（`default`）のフェーズ内訳は以下のとおりです。

- **`deim_detect_ms`**: Baseline `1142.15 ms` / Final `1270.24 ms`（2048×1366 マイクロプロファイル実績: `preprocess=90.68 ms`, `session.run=902.56 ms`, `postprocess=18.23 ms`）
- **`parseq_cascade_ms`**: Baseline `3561.50 ms` / Final `3550.03 ms`
- **`xml_and_ro_ms`**: Baseline `156.71 ms` / Final `160.53 ms`
- **`decode_rgb_ms` + `other_ms`（RGB 配列化・ラッパ側 Python オーバーヘッド）**: Baseline（外部フック計測のため `decode_rgb_ms=0.00 ms` として `other_ms` に合算）では `40.75 ms`、Final（`ocr_profiled()` により分離計測）では `decode_rgb_ms=18.33 ms` + `other_ms=1.30 ms` = **`19.63 ms`（非モデル処理合計 -51.8%）** へ半減しました。

> [!IMPORTANT]
> **単発 CPU レイテンシの物理限界に関する考察**
> 精度劣化ゼロ（FP32 維持・アーキテクチャ変更なし）の制約下では、4 vCPU 上での単一ページ処理時間の約 96%（~4.8 秒中 ~4.6 秒）が ONNX Runtime による FP32 行列積和演算（DEIM + 137 回分の PARSEQ）そのものに費やされています。このため単発 CPU リクエスト自体の下限は約 4.8〜5.0 秒で頭打ちとなる一方、非モデル処理の半減（40.75→19.63 ms）・非表ページの表構造化スキップ・ピーク RSS 削減（-227.5 MB）、および次章以降のマルチリクエスト並列耐性・応答安定性で大きな改善効果を発揮しています。

---

## 5. CPU スレッド数チューニング計測（`thread_sweep.json`）

4 vCPU 環境で `OCR_MAX_WORKERS`・`ORT_DEIM_INTRA_OP_NUM_THREADS`・`ORT_INTRA_OP_NUM_THREADS` を変化させた全 10 通りのスイープ結果を以下に示します（全 10 構成で `accuracy_passed=true`）。

| `OCR_MAX_WORKERS` | `ORT_DEIM_INTRA_OP_NUM_THREADS` | `ORT_INTRA_OP_NUM_THREADS` | 重負荷 144行 (ms) | 中負荷 53行 (ms) | DEIM (ms) | PARSEQ (ms) | 5画像合計中央値 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4** | **4** | **1** | **5143.51** | **2652.19** | 1274.28 | **3648.52** | **12052.62** (最適) |
| 6 | 4 | 1 | 5219.91 | 2652.33 | 1153.29 | 3810.98 | 12109.61 |
| 8 | 4 | 1 | 5267.41 | 2660.37 | 1306.36 | 3731.07 | 12263.19 |
| 4 | 4 | 2 | 5443.99 | 2817.35 | 1078.21 | 4133.29 | 12731.53 |
| 2 | 4 | 2 | 7580.22 | 3482.88 | 1668.23 | 5636.88 | 15953.94 |
| 4 | 2 | 1 | 5933.18 | 3440.29 | 1974.77 | 3738.85 | 15985.45 |
| 2 | 4 | 1 | 10364.88 | 5316.23 | 2548.26 | 7535.66 | 23521.48 |
| 1 | 4 | 1 | 15559.78 | 6989.66 | 1187.36 | 14151.60 | 29506.20 |
| 1 | 2 | 1 | 16145.29 | 7733.43 | 2051.75 | 13849.72 | 33043.48 |
| 1 | 1 | 1 | 17961.69 | 9228.07 | 3366.29 | 14371.87 | 39895.46 (直列比 **3.31x** 遅い) |

- **知見**: PARSEQ は入力サイズが小さいため行並列（`OCR_MAX_WORKERS = cpu_count`, `ORT_INTRA_OP_NUM_THREADS = 1`）が最も高速であり、`ORT_INTRA_OP_NUM_THREADS = 2` に増やすと 4×2=8 スレッドが 4 コアで競合し +5.6% 悪化します。逆に DEIM は 1024×1024 単発バッチのため全コア（`ORT_DEIM_INTRA_OP_NUM_THREADS = cpu_count` またはデフォルト `0`）を使うと高速です。デフォルト値はこの最適点（4 コア時 `4 / 0(4) / 1`）に一致するよう設定されています。

---

## 6. Layer 2 & 3 API ベンチマーク結果

### 6.1 単発エンドポイント E2E（`workers=1`, Baseline vs Final）

| エンドポイント | サンプル | Base 中央値 (ms) | Final 中央値 (ms) | 差分 |
| :--- | :--- | ---: | ---: | :--- |
| `/v1/ocr` (multipart) | `digidepo_3048008_0025` | 4805.85 | 4838.47 | +0.7% |
| `/v1/ocr` (multipart) | `digidepo_11048278_po_geppo1803_00021` | 2596.43 | **2513.51** | **-3.2% (1.03x)** |
| `/v1/ocr` (multipart) | `tategaki2026-04-24-094138` | 1224.74 | 1297.76 | +6.0% |
| `/v1/ocr` (Base64 JSON) | `digidepo_3048008_0025` | 4736.99 | 4774.27 | +0.8% |
| `/v1/ocr` (Base64 JSON) | `digidepo_11048278_po_geppo1803_00021` | 2691.08 | **2599.73** | **-3.4% (1.04x)** |
| `/v1/ocr` (Base64 JSON) | `tategaki2026-04-24-094138` | 1323.57 | 1569.32 | +18.6% |
| `/v1/chat/completions` | `digidepo_3048008_0025` | 4733.27 | 4842.61 | +2.3% |
| `/v1/chat/completions` | `digidepo_11048278_po_geppo1803_00021` | 2591.11 | 3005.44 | +16.0% |
| `/v1/chat/completions` | `tategaki2026-04-24-094138` | 1620.07 | **1253.85** | **-22.6% (1.29x)** |

### 6.2 混在解像度・同時実行負荷テスト（`workers=1`: Baseline vs Final）

| 同時数 `c` | Base req/s | Final req/s | Base p95 (ms) | Final p95 (ms) | Base `/health` p95 | Final `/health` p95 | Base RSS (MB) | Final RSS (MB) | 一貫性エラー (Base → Final) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 0.401 | **0.405** | 5515.7 | **5043.1** (-8.6%) | 9.92 ms | **9.79 ms** | 970.92 | **928.07** (-4.4%) | 0 → **0** |
| 2 | 0.369 | **0.388** (+5.1%) | 8968.1 | **8363.5** (-6.7%) | 9.88 ms | **9.48 ms** | 1274.91 | **942.66** (-26.1%) | 4 → **0** |
| 4 | 0.332 | **0.360** (+8.4%) | 20053.5 | **11542.4** (**-42.4%**) | 13.05 ms | **9.78 ms** (-25.1%) | 1733.58 | **984.09** (**-43.2%**) | 7 → **0** |
| 8 | 0.365 | **0.392** (+7.4%) | 42229.5 | **22068.7** (**-47.7%**) | 13.53 ms | **9.69 ms** (-28.4%) | 2575.56 | **1033.23** (**-59.9%**) | 18 → **0** |

### 6.3 非同期ジョブワークフロー（`workers=1`, `num_jobs=8`）

| 指標 | Baseline | Final | 変化 |
| :--- | ---: | ---: | :--- |
| ジョブ投入 p95 (`submit_latency`) | 45.99 ms | 68.33 ms | +48.6%（投入前の事前デコード・画素上限検証による） |
| ステータス確認 p95 (`poll_latency`) | 39.95 ms | **15.26 ms** | **-61.8% (2.62x 高速化)**（max も 560.14→55.69 ms に改善） |
| ジョブ完了 E2E 中央値 (`job_e2e_latency`) | 17533.08 ms | **13020.08 ms** | **-25.7% (1.35x 高速化)** |
| 一貫性エラー数 | 4 件 | **0 件** | **完全解消** |

### 6.4 マルチワーカー比較（4 vCPU 上での `workers=1` vs `workers=2`）

`workers=2` 構成（各ワーカー `OCR_MAX_WORKERS=2`, `ORT_DEIM_INTRA_OP_NUM_THREADS=2`, `OCR_MAX_CONCURRENT_REQUESTS=1`）を計測し、`workers=1`（`OCR_MAX_WORKERS=4`）と比較しました。

| 同時数 `c` | `workers=1` req/s | `workers=2` req/s | `workers=1` p95 (ms) | `workers=2` p95 (ms) | `workers=1` RSS (MB) | `workers=2` RSS (MB) | 一貫性エラー |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2 | **0.388** | 0.235 | **8363.5** | 13861.2 | **942.66** | 1416.23 | 0 / 0 |
| 4 | **0.360** | 0.337 | **11542.4** | 15264.3 | **984.09** | 1899.20 | 0 / 0 |
| 8 | **0.392** | 0.373 | **22068.7** | 34167.6 | **1033.23** | 1925.56 | 0 / 0 |

- **結論**: 4 vCPU 環境では `uvicorn --workers 1` + `OCR_MAX_CONCURRENT_REQUESTS=1` + `OCR_MAX_WORKERS=4` が最も効率的です。`workers=2` にするとモデルを 2 重ロードするため RSS が約 **1.86 倍（1033 MB → 1926 MB）** に増え、さらに HTTP keep-alive 配分の偏りと CPU コンテキストスイッチにより `c=8` の p95 が **+54.8% 悪化**（22.1 秒 → 34.2 秒）します。複数プロセス（`--workers >= 2`）は 8〜16 コア以上の多コア環境や十分な空き RAM/VRAM がある場合のみ推奨されます。

---

## 7. GPU (`DEVICE=cuda`) 実機ベンチマーク結果（Google Colab）

### 7.1 計測環境（Colab GPU ランタイム）

- **OS / カーネル**: `Linux-6.6.159+-x86_64-with-glibc2.39`
- **CPU**: `Intel(R) Xeon(R) CPU @ 2.00GHz`（2 vCPU）
- **Python**: `3.12.3`
- **主要ライブラリ**: `onnxruntime-gpu 1.32.0`（利用可能プロバイダ: `['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']`）、`opencv 5.1.0`、`pillow 13.0.0`、`numpy 2.2.2`
- **共通環境変数**: `DEVICE=cuda`, `OPENCV_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `OCR_MAX_CONCURRENT_REQUESTS=1`（API）
- **`full_v2` (`DeformConv`) 対応**: ORT `1.32.0` により `tablecenternet_s_800_v3.onnx` を含め全 3 シナリオを実測済み。

### 7.2 Accuracy Gate・並行一貫性結果

| 実行構成 | Accuracy Gate / 一貫性 | ピーク RSS (MB) |
| :--- | :---: | ---: |
| `gpu_engine_cuda_no_iobinding.json`（IOBinding OFF） | **15 / 15 PASS（差分 0 件）** | 1567.23 MB |
| `gpu_engine_cuda_iobinding.json`（IOBinding ON） | **15 / 15 PASS（差分 0 件）** | **1545.86 MB** |
| `gpu_engine_trt_fp32.json`（TensorRT FP32 有効化） | **15 / 15 PASS（差分 0 件）** | 1558.43 MB |
| `gpu_api_cuda.json`（HTTP API `c=1,2,4,8` + 非同期ジョブ 8 件） | **一貫性エラー 0 件** | 1155.11〜1226.59 MB |

（CPU 4 vCPU `final_engine.json` のピーク RSS は `2350.36 MB` のため、GPU 実行ではホスト側ピーク RSS も **-34.2%（約 805 MB 削減）** されています。）

### 7.3 Layer 1 エンジン比較（CPU Final vs GPU 3 構成、中央値 ms）

| シナリオ | サンプル | 行数 | CPU (4 vCPU) | GPU CUDA (IO OFF) | GPU CUDA (IO ON) | GPU TRT FP32 | CPU → GPU (IO ON) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `default` | `digidepo_3048008_0025` | 137 | 5022.26 | **2651.55** | 2871.73 | 3137.32 | **1.75x**（OFF 比 1.89x） |
| `default` | `digidepo_11048278_po_geppo1803_00021` | 52 | 2541.36 | 1010.68 | 1017.22 | **974.53** | **2.50x**（TRT 2.61x） |
| `default` | `digidepo_2531162_0024` | 25 | 2014.62 | 912.95 | **887.81** | 903.66 | **2.27x** |
| `default` | `tategaki2026-04-24-094138` | 6 | 1204.38 | **191.82** | 268.15 | 195.69 | **4.49x**（OFF 比 6.28x） |
| `default` | `yokogaki2026-04-24-103617` | 5 | 1218.25 | 170.16 | **169.96** | 174.58 | **7.17x** |
| `full_v2` | `digidepo_3048008_0025` | 137 | 5973.50 | **2741.16** | 2789.48 | 2805.35 | **2.14x** |
| `full_v2` | `digidepo_11048278_po_geppo1803_00021` | 52 | 2615.75 | 1548.96 | 1530.80 | **1099.96** | **1.71x**（TRT 2.38x） |
| `full_v2` | `digidepo_2531162_0024` | 25 | 1965.39 | **597.15** | 607.43 | 619.06 | **3.24x** |
| `full_v2` | `tategaki2026-04-24-094138` | 6 | 1241.20 | **191.33** | 195.92 | 204.11 | **6.34x** |
| `full_v2` | `yokogaki2026-04-24-103617` | 5 | 1156.32 | **172.51** | 174.48 | 186.93 | **6.63x** |
| `tcy` | `digidepo_3048008_0025` | 137 | 5089.72 | 2402.85 | 2340.15 | **2313.04** | **2.17x** |
| `tcy` | `digidepo_11048278_po_geppo1803_00021` | 52 | 2503.09 | 1389.51 | **1375.24** | 1502.51 | **1.82x** |
| `tcy` | `digidepo_2531162_0024` | 25 | 1876.95 | 596.79 | 594.57 | **588.94** | **3.16x** |
| `tcy` | `tategaki2026-04-24-094138` | 6 | 2530.19 | **730.06** | 737.34 | 723.39 | **3.43x** |
| `tcy` | `yokogaki2026-04-24-103617` | 5 | 1166.93 | 232.86 | 255.29 | **231.41** | **4.57x** |

#### フェーズ別内訳（`digidepo_3048008_0025`, 中央値 ms）

| シナリオ | フェーズ | CPU (4 vCPU) | GPU CUDA (IO OFF) | GPU CUDA (IO ON) | GPU TRT FP32 | CPU → GPU (IO ON) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `default` | `deim_detect_ms` | 1270.24 | 236.43 | **163.72** | 171.68 | **7.76x** |
| `default` | `parseq_cascade_ms` | 3550.03 | **2143.53** | 2547.85 | 2728.35 | **1.39x** |
| `default` | `xml_and_ro_ms` | 160.53 | 239.14 | **132.64** | 139.35 | 1.21x |
| `full_v2` | `deim_detect_ms` | 1255.34 | 160.39 | **160.08** | 161.44 | **7.84x** |
| `full_v2` | `parseq_cascade_ms` | 3489.30 | **1955.37** | 1973.07 | 1998.72 | **1.77x** |
| `full_v2` | `table_structure_ms` | 1010.32 | **475.10** | 483.02 | 479.04 | **2.09x** |
| `tcy` | `deim_detect_ms` | 1327.62 | 165.78 | **165.77** | 167.91 | **8.01x** |
| `tcy` | `parseq_cascade_ms` | 3586.25 | 1999.45 | 2020.01 | **1969.86** | **1.78x** |

### 7.4 Layer 2 & 3 HTTP API 比較（CPU Final vs GPU CUDA + IOBinding）

#### 単発エンドポイント E2E（中央値 ms）

| エンドポイント | サンプル | CPU (4 vCPU) | GPU (CUDA + IO ON) | 高速化倍率 |
| :--- | :--- | ---: | ---: | :--- |
| `/v1/ocr` (multipart) | `digidepo_3048008_0025` | 4838.47 | **2313.61** | **2.09x** (-52.2%) |
| `/v1/ocr` (multipart) | `digidepo_11048278_po_geppo1803_00021` | 2513.51 | **1031.04** | **2.44x** (-59.0%) |
| `/v1/ocr` (multipart) | `tategaki2026-04-24-094138` | 1297.76 | **199.01** | **6.52x** (-84.7%) |
| `/v1/ocr` (Base64 JSON) | `digidepo_3048008_0025` | 4774.27 | **2306.34** | **2.07x** (-51.7%) |
| `/v1/ocr` (Base64 JSON) | `digidepo_11048278_po_geppo1803_00021` | 2599.73 | **1599.06** | **1.63x** (-38.5%) |
| `/v1/ocr` (Base64 JSON) | `tategaki2026-04-24-094138` | 1569.32 | **214.98** | **7.30x** (-86.3%) |
| `/v1/chat/completions` | `digidepo_3048008_0025` | 4842.61 | **2359.33** | **2.05x** (-51.3%) |
| `/v1/chat/completions` | `digidepo_11048278_po_geppo1803_00021` | 3005.44 | **1020.53** | **2.94x** (-66.0%) |
| `/v1/chat/completions` | `tategaki2026-04-24-094138` | 1253.85 | **212.03** | **5.91x** (-83.1%) |

#### 混在解像度・同時実行負荷（`workers=1`）

| 同時数 `c` | CPU req/s | GPU req/s | CPU p50 (ms) | GPU p50 (ms) | 高速化倍率 | CPU p95 (ms) | GPU p95 (ms) | GPU `/health` p95 | 一貫性エラー |
| ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :---: |
| 1 | 0.405 | **0.942** (**2.33x**) | 2027.7 | **668.6** | **3.03x** (-67.0%) | 5043.1 | **2938.5** (-41.7%) | 8.78 ms | 0 / **0** |
| 2 | 0.388 | **1.140** (**2.94x**) | 3857.5 | **1364.7** | **2.83x** (-64.6%) | 8363.5 | **3415.3** (-59.2%) | 6.88 ms | 0 / **0** |
| 4 | 0.360 | **0.847** (**2.35x**) | 9889.7 | **4006.8** | **2.47x** (-59.5%) | 11542.4 | **5816.3** (-49.6%) | 9.28 ms | 0 / **0** |
| 8 | 0.392 | **0.914** (**2.33x**) | 19037.0 | **8078.6** | **2.36x** (-57.6%) | 22068.7 | **10671.8** (-51.6%) | 9.53 ms | 0 / **0** |

#### 非同期ジョブワークフロー（`workers=1`, `num_jobs=8`）

| 指標 | CPU (4 vCPU) | GPU (CUDA + IO ON) | 変化 |
| :--- | ---: | ---: | :--- |
| ジョブ投入 p95 (`submit_latency`) | 68.33 ms | 100.50 ms | +47.1%（Colab 2 vCPU 環境差） |
| ステータス確認 p95 (`poll_latency`) | 15.26 ms | **14.74 ms** | **-3.4% (1.04x)** |
| ジョブ完了 E2E 中央値 (`job_e2e_latency`) | 13020.08 ms | **6060.76 ms** | **-53.5% (2.15x 高速化)** |
| 一貫性エラー数 | 0 件 | **0 件** | 完全一致 |

### 7.5 GPU 実測から得られた重要な知見

1. **`DEIM` は GPU 化で約 7.8〜8.0 倍高速化（1.27 秒 → 0.16 秒）**: 少量行ページ（`yokogaki` / `tategaki`）では E2E で **5.9〜7.3 倍（約 0.2 秒）** まで短縮されました。
2. **多行ページ（137 行）は PARSEQ の固定バッチ `[1, 3, 24, W]` が主ボトルネック**: `parseq_cascade_ms` は GPU でも約 `1.95〜2.55 秒`（CPU 比 **1.4〜1.8 倍**）に留まっています。理由は、ONNX モデルがバッチサイズ `1` 固定のため 137 回分の個別カーネル起動とホスト間転送（`copy_outputs_to_cpu`）が直列／2 スレッドで繰り返されているためです。
3. **IOBinding の効果は限定的（モデルによって誤差〜逆転あり）**: 今回の `_IOBindingSessionProxy` は毎回 `io_binding()` 生成・入力転送・`copy_outputs_to_cpu()` を行うため、`DEIM`（`default`）は `236.43 → 163.72 ms` に短縮したものの、137 回呼び出す `PARSEQ` では `ORT_CUDA_IO_BINDING=false` の方が速いケースがありました（`default`: 2651.55 vs 2871.73 ms）。
4. **TensorRT FP32 は `onnxruntime-gpu 1.32.0` 環境で初期化時間を含めほぼ CUDA と同等（約 0.92〜1.39x）**: エンジン起動時間も `7.1〜7.9 秒` と同水準であり、実運用では **ON/OFF とも精度完全一致** が確認できているものの、今回のバッチ 1 固定モデルでは TensorRT の劇的な優位性は出ませんでした（さらなる GPU 高速化の余地は **PARSEQ の動的バッチ化 ONNX 再エクスポート** が最大です）。

### 7.6 案 A（モデル別 CUDA IOBinding: DEIM/Table ON・PARSEQ OFF）同一ランタイム A/B 検証

[`NDLOCREngine._maybe_wrap_iobinding`](../src/core/engine.py#L405-L430) に `model_kind`（`detector` / `table` / `recognizer`）を追加し、既定値を **`DEIM`/`Table` ON・`PARSEQ` OFF** に変更したうえで、Colab GPU ランタイム（`onnxruntime-gpu 1.32.0`, `repeats=5`, `heavy_repeats=5`）上で同一ランタイム A/B 比較を実施しました。

#### Accuracy Gate・並行一貫性（全構成完全一致）

| 構成 | Accuracy Gate / 一貫性 | ピーク RSS (MB) |
| :--- | :---: | ---: |
| `gpu_engine_io_all_off.json`（全モデル OFF） | **15 / 15 PASS（差分 0 件）** | 1414.71 MB |
| `gpu_engine_io_selective.json`（案 A: `DEIM`/`Table` ON, `PARSEQ` OFF） | **15 / 15 PASS（差分 0 件）** | 1408.57 MB |
| `gpu_engine_io_all_on.json`（旧既定: 全モデル ON） | **15 / 15 PASS（差分 0 件）** | 1404.02 MB |
| `gpu_api_cuda_selective.json`（HTTP API `c=1,2,4,8` + 非同期 8 件） | **一貫性エラー 0 件** | 1164.85〜1234.31 MB |

#### Layer 1 同一ランタイム A/B 比較（中央値 ms / p95 ms）

| シナリオ | サンプル | 行数 | 全 OFF | 案 A (selective) | 全 ON | 案 A vs 全 ON (中央値) | p95（OFF / 案 A / 全 ON） |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `default` | `digidepo_3048008_0025` | 137 | 2345.09 | **2337.87** | 2339.07 | -0.1% | 2762.53 / 2908.10 / 3373.57 |
| `default` | `digidepo_11048278_po_geppo1803_00021` | 52 | **999.38** | 1000.89 | 1000.22 | +0.1% | 1494.45 / 1303.72 / 1024.73 |
| `default` | `digidepo_2531162_0024` | 25 | **593.54** | 599.11 | 603.45 | -0.7% | 593.82 / 614.40 / 615.34 |
| `default` | `tategaki2026-04-24-094138` | 6 | **190.68** | 197.93 | 198.10 | -0.1% | 193.75 / 210.76 / 258.12 |
| `default` | `yokogaki2026-04-24-103617` | 5 | **169.45** | 177.37 | 236.32 | **-24.9%** | 172.13 / 239.70 / 246.83 |
| `full_v2` | `digidepo_3048008_0025` | 137 | 2956.06 | 2956.97 | **2797.45** | +5.7% | 3868.27 / 3770.75 / 4192.70 |
| `full_v2` | `digidepo_11048278_po_geppo1803_00021` | 52 | **1299.31** | 1447.73 | 1429.96 | +1.2% | 1595.55 / 1602.54 / 1608.29 |
| `full_v2` | `digidepo_2531162_0024` | 25 | **602.41** | 613.05 | 623.11 | -1.6% | 609.50 / 627.16 / 627.20 |
| `full_v2` | `tategaki2026-04-24-094138` | 6 | **198.38** | 204.79 | 201.92 | +1.4% | 204.03 / 213.58 / 213.23 |
| `full_v2` | `yokogaki2026-04-24-103617` | 5 | **173.32** | 178.15 | 176.74 | +0.8% | 175.19 / 181.34 / 184.83 |
| `tcy` | `digidepo_3048008_0025` | 137 | 2426.17 | **2388.09** | 2399.86 | -0.5% | 3427.06 / 3264.69 / 3355.47 |
| `tcy` | `digidepo_11048278_po_geppo1803_00021` | 52 | **1003.61** | 1018.15 | 1044.52 | -2.5% | 1008.02 / 1028.52 / 1047.74 |
| `tcy` | `digidepo_2531162_0024` | 25 | 607.83 | **602.65** | 916.52 | **-34.2%** | 614.66 / 846.53 / 932.21 |
| `tcy` | `tategaki2026-04-24-094138` | 6 | 1132.38 | 788.64 | **759.01** | +3.9% | 1148.65 / 1156.92 / 764.05 |
| `tcy` | `yokogaki2026-04-24-103617` | 5 | **173.47** | 174.64 | 177.98 | -1.9% | 184.03 / 178.78 / 192.02 |

#### フェーズ別内訳（`digidepo_3048008_0025`, 同一ランタイム中央値 ms）

| シナリオ | フェーズ | 全 OFF | 案 A (selective) | 全 ON | 案 A vs 全 ON |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `default` | `deim_detect_ms` | 169.88 | **165.55** | 167.92 | -1.4% |
| `default` | `parseq_cascade_ms` | 2036.45 | **1980.11** | 2016.68 | **-1.8%** |
| `full_v2` | `deim_detect_ms` | **163.44** | 163.93 | 166.00 | -1.3% |
| `full_v2` | `parseq_cascade_ms` | 2002.93 | **1988.35** | 2009.00 | **-1.0%** |
| `full_v2` | `table_structure_ms` | 467.39 | 455.14 | **445.52** | +2.2% |
| `tcy` | `deim_detect_ms` | 172.22 | 176.58 | **170.89** | +3.3% |
| `tcy` | `parseq_cascade_ms` | 2094.86 | **2069.50** | 2092.49 | **-1.1%** |

#### Layer 2 & 3 HTTP API 比較（案 A vs 旧 GPU 全 ON・CPU Final）

| 条件 | CPU (4 vCPU) | 旧 GPU 全 ON (`gpu_api_cuda.json`) | 案 A GPU (`gpu_api_cuda_selective.json`) | 案 A vs 旧 GPU / CPU |
| :--- | ---: | ---: | ---: | :--- |
| 混在 `c=1` req/s / p50 / p95 | 0.405 / 2027.7 / 5043.1 ms | 0.942 / 668.6 / 2938.5 ms | **1.076** / **586.5** / **2739.6 ms** | p50 **-12.3%** / CPU 比 **3.46x** |
| 混在 `c=2` req/s / p50 / p95 | 0.388 / 3857.5 / 8363.5 ms | **1.140** / **1364.7** / **3415.3 ms** | 0.958 / 1418.2 / 4038.3 ms | p50 +3.9% / CPU 比 **2.72x** |
| 混在 `c=4` req/s / p50 / p95 | 0.360 / 9889.7 / 11542.4 ms | 0.847 / 4006.8 / 5816.3 ms | **0.876** / **3946.8** / **4837.2 ms** | p95 **-16.8%** / CPU 比 **2.51x** |
| 混在 `c=8` req/s / p50 / p95 | 0.392 / 19037.0 / 22068.7 ms | 0.914 / 8078.6 / 10671.8 ms | **1.038** / **7030.2** / **9991.3 ms** | req/s **+13.6%** / CPU 比 **2.71x** |
| 非同期ジョブ E2E 中央値 (8 件) | 13020.08 ms | **6060.76 ms** | 7448.31 ms | +22.9%（ランタイム差）/ CPU 比 **1.75x** |

- **案 A の結論**: 同一ランタイムでの厳密な A/B 計測の結果、`digidepo_3048008_0025` の **`parseq_cascade_ms` は全 3 シナリオで案 A が最速（-1.0%〜-1.8%）** となり、`tcy` の 25 行（`-34.2%`）や `default` の 5 行（`-24.9%`）で見られた全 ON 時のスパイクも抑制できました。API でも高負荷 `c=4`/`c=8` の p95・スループットが改善しました（`c=8`: `0.914 → 1.038 req/s`, p95 `10671.8 → 9991.3 ms`）。一方、137 行ページ全体の中央値差は `all_off` / `selective` / `all_on` で **±1% 前後**に収まっており、**モデル無改変のままでは `PARSEQ` 固定バッチ `[1, 3, 24, W]` による ~2.0 秒の壁は残る**ことが確認されました（さらに大きく縮めるには動的バッチ化 ONNX が必要）。

---

## 8. 検証結果（テスト・セキュリティ・脆弱性監査）

最終コード編集後に実施した全検証コマンドの結果は以下のとおりです。

| チェック種別 | コマンド | 結果 |
| :--- | :--- | :--- |
| **単体・統合テスト** | `PYTHONPATH=. .venv/bin/pytest -v` | **`99 passed, 3 warnings in 220.98s`**（既存 86 件 + 新規 13 件 [`tests/test_performance_optimizations.py`](../tests/test_performance_optimizations.py)、失敗・スキップ 0 件） |
| **静的セキュリティ解析** | `.venv/bin/bandit -r src/ -ll` | **`No issues identified.`**（1522 行スキャン、Medium=0, High=0, Low=3, スキップ 0） |
| **依存関係脆弱性監査** | `.venv/bin/pip-audit --desc off` | **`No known vulnerabilities found`** |
| **サブモジュール保護** | `git submodule status` | `extern/ndlocr-lite`（`1f3adc7af311af1ce4cbbd4d9089f30781d01313`）無変更・クリーン |

---

## 9. 本番チューニング指針 & GPU (`DEVICE=cuda`) 計測ランブック

### 9.1 推奨環境変数（CPU vs GPU）

| 用途 | 推奨設定 | 備考 |
| :--- | :--- | :--- |
| **CPU (4〜8 コア標準)** | `DEVICE=cpu`, `OCR_MAX_CONCURRENT_REQUESTS=1`, `OCR_MAX_WORKERS=4` (または物理コア数), `ORT_INTRA_OP_NUM_THREADS=1`, `OPENCV_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` | コンテナデフォルト適用済み。過負荷・スラッシングを抑制し、高負荷時の p95 とメモリを最小化 |
| **CPU (Intel Xeon / OpenVINO 利用可能時)** | 上記 + `ORT_EXECUTION_PROVIDER=openvino` | 内部的に `precision="FP32"` を指定して精度維持しつつ AVX-512/VNNI 最適化を適用 |
| **初期化高速化 (共通)** | `ORT_OPTIMIZED_MODEL_DIR=/path/to/opt_cache` | `ORT_ENABLE_ALL` グラフ最適化済み ONNX を永続キャッシュ |
| **GPU (`CUDAExecutionProvider`)** | `DEVICE=cuda`, `ORT_CUDA_IO_BINDING=true`, `ORT_CUDA_IO_BINDING_DETECTOR=true`, `ORT_CUDA_IO_BINDING_TABLE=true`, `ORT_CUDA_IO_BINDING_RECOGNIZER=false`, `ORT_CUDA_CONV_ALGO_SEARCH=HEURISTIC`, `OCR_MAX_WORKERS=2` | 案 A が既定値。同一ランタイム A/B で `PARSEQ` 中央値が全 3 シナリオ最速（-1.0〜-1.8%）かつスパイク抑制。`all_off`/`all_on` との全体中央値差は ±1% 程度のため環境に応じ切替可能 |
| **GPU + TensorRT (FP32 厳守)** | 上記 + `ORT_ENABLE_TENSORRT=true`, `ORT_TRT_CACHE_DIR=~/.cache/ndlocr-lite/trt_cache` | `trt_fp16_enable=False` を強制し精度劣化を防止。初回ビルド後はキャッシュから高速ロード |
| **非同期ジョブキュー（低メモリ環境）** | `OCR_JOB_QUEUE_MAX_SIZE=10`〜`20`（既定 `100`） | `/v1/ocr/jobs` はキュー投入前に RGB 展開済み `PIL.Image` をメモリ保持するため、高解像度画像やメモリ制約環境では小さめに調整（飽和時は HTTP 503 を返却） |

### 9.2 実 GPU ホストでの計測コマンド（GPU 実機向け）

GPU 搭載マシン（[`Dockerfile.gpu`](../Dockerfile.gpu) 等）では、以下の手順で Before/After および Golden 一致検証を実行できます。

```bash
# 1. Golden ベースラインを取得（CPU または未最適化 GPU で取得済みなら流用可）
PYTHONPATH=. uv run python benchmarks/capture_golden.py

# 2. Layer 1: GPU エンジン単体ベンチマーク（Accuracy Gate 付き）
DEVICE=cuda ORT_CUDA_IO_BINDING=true PYTHONPATH=. uv run python benchmarks/bench_engine.py \
  --device cuda --output benchmarks/results/gpu_engine.json

# 3. (任意) TensorRT FP32 有効化時のベンチマーク
DEVICE=cuda ORT_ENABLE_TENSORRT=true ORT_CUDA_IO_BINDING=true PYTHONPATH=. uv run python benchmarks/bench_engine.py \
  --device cuda --output benchmarks/results/gpu_trt_engine.json

# 4. Layer 2 & 3: 実 HTTP API + 混在負荷ベンチマーク
DEVICE=cuda ORT_CUDA_IO_BINDING=true OCR_MAX_CONCURRENT_REQUESTS=1 PYTHONPATH=. uv run python benchmarks/bench_api.py \
  --workers 1 --single-repeats 3 --concurrency 1 2 4 8 --num-jobs 8 \
  --output benchmarks/results/gpu_api.json

# 5. レポート比較出力
uv run python benchmarks/compare_results.py benchmarks/results/baseline_engine.json benchmarks/results/gpu_engine.json
```
