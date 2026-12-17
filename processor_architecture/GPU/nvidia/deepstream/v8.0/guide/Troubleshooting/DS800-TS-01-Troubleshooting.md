---
title: "DeepStream 8.0 疑難排解與 FAQ"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_troubleshooting.html
author: NVIDIA
published: 2025-01-01
created: 2026-11-20
description: DeepStream 8.0 常見問題與解決方案，涵蓋遷移、推論、追蹤器、Triton、效能調校、雜項錯誤與 FAQ
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/Troubleshooting
tags:
  - DeepStream
  - Troubleshooting
  - FAQ
  - NVIDIA
  - GStreamer
---

## 遷移（7.1 → 8.0）

舊版 7.1 函式庫殘留問題：

- **dGPU**：進入 `/opt/nvidia/deepstream/deepstream/`，編輯 `uninstall.sh`，將 `PREV_DS_VER` 設為 `7.1`，以 `sudo` 執行
- **Jetson**：用最新版 JetPack 重新刷機

---

## 推論問題

### 更換神經網路後應用程式失敗

**解法**：
1. 更新 `[GIE]` 群組內對應的網路參數
2. 更新 Gst-nvinfer 設定檔
3. 刪除舊的 engine 檔，避免載入過期版本

---

## Tracker（gst-nvtracker）

### Bbox 閃爍

| 情況 | 解法 |
|------|------|
| `interval=0` | 提高 `minTrackerConfidence`（原值過低） |
| `interval>0` | 非推論幀出現閃爍屬正常；啟用 past-frame data 並用自訂模組合併即時與過去影格 metadata |

### 追蹤 ID 無故改變

- 降低 `minTrackerConfidence`（例如設為 0.5）
- 調整狀態估計器，或暫時停用以方便除錯

### ID 跳到附近物件

- 調高以下參數：
  - `minMatchingScore4SizeSimilarity`
  - `minMatchingScore4Iou`
  - `minMatchingScore4VisualSimilarity`

### "Unable to acquire a user meta buffer"

- 將 `user-meta-pool-size` 從預設 32 提高至 64 或更高

### "VPI_ERROR_INVALID_ARGUMENT Input maxFrames must be <= 128"

VPI 後端最多支援 128 路串流。

**解法**：用 `sub-batches` 分割批次，例如：
```
sub-batches=65:65
```
兩個條目的 `ll-config-file` 設定為相同設定檔。

---

## Re-ID 模型

### "!![ERROR] TAO model file does not exist"

使用 `config_tracker_NvDCF_accuracy.yml` 或 `config_tracker_NvDeepSORT.yml` 時出現。

**解法**：依照 `sources/tracker_ReID/README` 完成 Re-ID 模型設置。

---

## ONNX / Explicit Batch 網路（Jetson）

### "Network has dynamic or shape inputs, but no optimization profile has been defined."

TensorRT 升級後可能出現。

**解法**：從 `sources/libs/nvdsinfer` 重新編譯 `libnvds_infer.so`。

---

## Triton / nvinferserver

### `libnvdsgst_inferserver.so` 無法載入（缺少 `libtrtserver.so`）

- **不使用 Triton**：此警告無害，可忽略
- **使用 Triton**：
  - 拉取 deepstream-triton Docker image 後重試
  - **dGPU**：從原始碼建置 Triton server library，手動修正動態連結
  - **Jetson**：依照 `samples/configs/deepstream-app-triton/README` 步驟安裝

---

## 效能調校

### Jetson 效能低落

```bash
sudo nvpmodel -m 0    # 最大效能模式
sudo jetson_clocks    # 鎖定最高時脈
```

### 通用效能問題診斷

```bash
# 啟用延遲量測
export NVDS_ENABLE_LATENCY_MEASUREMENT=1
export NVDS_ENABLE_COMPONENT_LATENCY_MEASUREMENT=1
```

| 情境 | 建議 |
|------|------|
| dGPU | 使用最高匯流排頻寬的 PCI 插槽 |
| streammux 設定 | `batched-push-timeout = 1/max_fps` |
| streammux 解析度 | `width`/`height` 設為實際串流解析度 |
| RTSP 輸入 | `live-source=1`（streammux）+ `sync=0`（所有 sink） |
| 次要推論 | `batch-size` 需大於場景中的物件數 |
| Jetson 顯示 | 改用 `Gst-nvdrmvideosink` 取代 `Gst-nv3dsink` |
| GPU 為瓶頸 | 提高主要偵測器的 `interval` |
| 緩衝區不足 | 提高來源或解碼器的 `num-extra-surfaces` |
| Docker / 無顯示器低 FPS | `qos=0`（sink0） |
| RTSP 抖動封包遺失 | 增加 `latency`；或在 `deepstream_source_bin.c` 關閉 `drop-on-latency` |
| Jetson GPU 未滿載 | gst-nvinfer 設定加 `scaling-compute-hw=1` |
| dGPU CUDA 解碼 | `cudadec-memtype=0`（Gst-nvv4l2decoder） |

---

## 雜項錯誤

| 錯誤 / 症狀 | 解法 |
|------------|------|
| "NvDsBatchMeta not found for input buffer" | 加入 [[Gst-nvstreammux]]（DS 4.0 起必要） |
| 參考應用程式無法啟動 / 插件載入失敗 | 刪除 `~/.cache/gstreamer-1.0`；用 `gst-inspect-1.0` 與 `ldd` 診斷 |
| 超過 100 路串流發生 GStreamer-CRITICAL | `ulimit -Sn 4096` |
| 移除所有來源後當機（muxer + tiler） | 在 tiler sink 加入 pad probe，丟棄 `num_frames_in_batch==0` 的 buffer |
| Jetson RGB pipeline 失敗（DS 6.1 起） | [[Gst-nvvideoconvert]] 加 `compute-hw=GPU` |
| Jetson UYVP pipeline 失敗 | `nvvideoconvert` 加 `nvbuf-memory-type=nvbuf-mem-cuda-device compute-hw=GPU`；dGPU 移除 `nvegltransform` |
| RTSP 輸出出現殘格 | 更改設定中的 `rtsp-port` 與 `udp-port`（例如 8660 / 5500） |
| VLC 播放 RTSP 畫面不順 | 強制 TCP：`vlc --rtsp-tcp <url>` |
| "No EGL Display; nvbufsurftransform: Could not get EGL display connection" | 有顯示器：設定 `DISPLAY` 並執行 `xhost +`；無顯示器：取消設定 `DISPLAY` |
| "nvidia-drm 核心模組已載入" | 解除安裝衝突驅動（依安裝方式選擇 runfile 或 Debian 套件移除） |
| Jetson "No cameras available"（CSI） | 執行 `sudo python jetson-io.py`（路徑：`/opt/nvidia/jetson-io/`） |
| Jetson "Failed in mem copy" / "cuGraphicsEGLRegisterImage failed : 700" | `nvvideoconvert` 使用 `nvbuf-mem-surface-array` 時加 `copy-hw=VIC` |

---

## Graph Composer 問題

| 問題 | 解法 |
|------|------|
| 元件註冊後在 Composer 中看不到 | 執行 `registry extn info -n <extn-name>` 確認元件存在；若不存在，在 `GXF_EXT_FACTORY` 中加入 `GXF_EXT_FACTORY_ADD()` 呼叫 |
| 元件被識別為抽象型別 | 實作所有純虛擬方法（嘗試實體化物件可顯示缺少哪些方法） |
| "No system specified. Nothing to do" | 在 Graph 中加入 `NvDsScheduler` 元件 |

---

## 常見問題（FAQ）

### 解除安裝

- **dGPU（DS 4.0+）**：在 `/opt/nvidia/deepstream/deepstream/uninstall.sh` 設定 `PREV_DS_VER`，以 `sudo` 執行
- **Jetson**：用最新 JetPack 重新刷機

### 支援的輸入格式

**DS 8.0 支援**：H.264、H.265、JPEG、MJPEG

10-bit / 12-bit 支援：
- 4:2:0 半平面格式：x86 與 Jetson 皆支援
- 10/12-bit 4:4:4 平面格式：**僅 x86 / dGPU**
- 下游元件需 8-bit 時，用 `nvvideoconvert` 轉換

### 效能數據

H.264 / H.265 解碼吞吐量：參考 [NVIDIA Video Codec SDK](https://developer.nvidia.com/nvidia-video-codec-sdk)

### 範例應用程式位置

```
<DeepStream dir>/sources/apps/sample_apps/     # 應用程式原始碼
<DeepStream dir>/samples/configs/deepstream-app/  # 設定檔
```

### 除錯模式

```bash
deepstream-app -c <config> --gst-debug=<level>
```
> 注意：SSH X11 轉送不支援圖形視窗

### 驗證 CUDA 安裝

```bash
nvcc --version
```

### FPS 輸出說明

```
FPS: 28.5 (avg: 29.1)
```
- 第一個數字：最近 5 秒的平均 FPS（每路）
- 括號數字：全程平均 FPS（每路）
- 量測間隔由 `perf-measurement-interval-sec` 設定

### RTSP 輸出設定

在設定檔中啟用 RTSP sink（如 `[sink2]`），應用程式啟動後會印出 URL。

```bash
# VLC 播放（強制 TCP 減少封包遺失）
vlc --rtsp-tcp rtsp://<host>:8554/ds-test
```

### 遠端顯示 / 無顯示器

| 情境 | Sink 類型 |
|------|-----------|
| VNC / X11 顯示 | type 2（EGL） |
| 無顯示器（伺服器） | type 1（fakesink）或 type 3（檔案輸出） |
| Compute-only Tesla GPU | type 4（RTSP 輸出） |

### Docker 相關

- 官方映像：從 [NGC](https://catalog.ngc.nvidia.com/orgs) 下載
- 自訂映像：以 DeepStream 容器為基底加入層；或建置 Triton 基底映像後修改 Dockerfile 的 `FROM`
- **注意**：`nvdrmvideosink` 不支援 Docker 環境（需無 compositor 執行）

### 光流（Optical Flow）硬體需求

`deepstream-nvof-test` 需要：
- Jetson AGX Orin / Orin NX
- Turing 架構 GPU（T4、RTX 2080 等）
