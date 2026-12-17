---
title: DeepStream 6.4 官方文件 - Troubleshooting & FAQ
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_troubleshooting.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: 常見錯誤排除(效能緩慢/RTSP抖動/記憶體累積/NvDsBatchMeta未找到)與FAQ(GPU記憶體估算/CUDA_VER未設定/X11遠端顯示)。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide
tags:
  - DeepStream
  - deepstream-6.4
  - Troubleshooting
  - FAQ
  - nvidia
---

# DeepStream 6.4 官方文件 - Troubleshooting & FAQ

## Troubleshooting（疑難排解）

### 應用程式運作緩慢（僅Jetson）

- **方法1**：確保 Jetson 時脈已設為最高：
  ```bash
  sudo nvpmodel -m 0   # 最大效能/功耗模式
  sudo jetson_clocks
  ```
- **方法2（GPU為效能瓶頸）**：提高 `[primary-gie]` 的 `interval` 屬性，降低主要偵測器的推論頻率
- **方法3**：於 `gst-nvinfer` 設定檔中設定 `scaling-compute-hw=1`（當GPU使用率未達100%時）
- **方法4（dGPU）**：於 [[DS640-PG-Gst-nvvideo4linux2]]（`Gst-nvv4l2decoder`）設定 `cudadec-memtype=0`，改用裝置記憶體輸出

### RTSP 輸入抖動（high jitter）造成掉幀

GStreamer 的 `rtpjitterbuffer` 元件在高抖動情況下可能丟棄遲到封包：
- 提高 `rtspsrc` 的 `latency` 屬性（`deepstream-app` 則設定對應的 `latency` 參數）
- 注意：此調整會為畫面到達渲染端增加**累積延遲**，若管線處理速度不足也可能在 `rtpjitterbuffer` 中造成記憶體累積
- 若使用 RTSP 類型來源（`type=4`）搭配 `deepstream-app`，可在 `deepstream_source_bin.c` 中關閉 `drop-on-latency`

### 長時間容器化檔案（mp4/mkv）記憶體持續增加

GStreamer 的 **Base Parse 類別**存在一個記憶體累積的已知缺陷，可能影響所有基於此類別的 GStreamer codec parser（非DeepStream本身問題）。

### 使用 NvDCF Tracker 搭配多路RTSP串流時出現錯誤

可嘗試調整 PGIE 的 `interval` 參數，同時微調 tracker 相關參數。

### Bbox 閃爍（Flickering Bbox）

輸出畫面中偵測框閃爍，通常與 [[DS640-PG-Gst-nvtracker]]（NvMultiObjectTracker）的資料關聯（data association）參數相關；可嘗試**提高**以下參數的最低門檻值以使關聯判定更嚴格：
- `minMatchingScore4SizeSimilarity`
- `minMatchingScore4Iou`
- `minMatchingScore4VisualSimilarity`

### "NvDsBatchMeta not found for input buffer" 錯誤

**原因**：管線中缺少 [[DS640-PG-Gst-nvstreammux]]。自 **DeepStream 4.0** 起，`Gst-nvstreammux` 為**必要插件**。正確管線範例：
```
Gst-nvv4l2decoder → Gst-nvstreammux → Gst-nvinfer → Gst-nvtracker → Gst-nvmultistreamtiler → Gst-nvvideoconvert → Gst-nvdsosd → Gst-nveglglessink
```

### Triton 相關錯誤

- `deepstream-app` 載入 `Gst-nvinferserver` 失敗：若不需要 Triton 支援可忽略；否則需拉取 `deepstream-triton` docker image 並於容器內重試
- TensorFlow 模型遇到 OOM（記憶體不足）：調整 `tf_gpu_memory` 相關參數

## FAQ（常見問題）

### 如何解除安裝 DeepStream？

編輯 `/opt/nvidia/deepstream/deepstream/uninstall.sh`，設定 `PREV_DS_VER` 為對應版本號，再以 `sudo ./uninstall.sh` 執行。

### 編譯範例程式出現 `"CUDA_VER is not set"` 錯誤？

需先匯出環境變數（DS 6.4 對應 CUDA 版本）：
```bash
export CUDA_VER=12.2
sudo -E make
```

### 如何估算 1080p 串流在 dGPU 上的記憶體用量？

管線為 `decoder → nvstreammux → nvinfer → fakesink`，[[DS640-PG-Gst-nvstreammux]] 的寬高若設為與輸入解析度相同，則**不會額外配置GPU記憶體**；若不同，配置公式為：

```
mismatches 數量 × (1.5 × width × height) × buffers
```

例如 16 路 1920×1080 輸入、`nvstreammux` 設為 1280×720：`4 × (1.5×1280×720) × 16 ≈ 84 MB`。

### 如何遠端顯示圖形輸出（VNC / X11）？

- 可在應用程式設定檔新增 RTSP sink（參考範例設定 `source30_1080p_dec_infer-resnet_tiled_display.txt` 的 `[sink2]` 群組）
- 或建立虛擬顯示（virtual display）並透過 VNC 檢視輸出
- 透過 SSH（PuTTY）做 X11 forwarding 執行 `deepstream-app` **不受支援**

### 為何執行 `deepstream-nvof-test` 出現 "Device Does NOT support Optical Flow Functionality"？

此為硬體限制：部分平台（如 Tesla P4、Jetson Nano/TX2/TX1）**不支援光流（Optical Flow）功能**。

## 相關筆記

- [[DS640-PG-Gst-nvstreammux]] — NvDsBatchMeta相關錯誤與記憶體估算所涉及的核心插件
- [[DS640-PG-Gst-nvtracker]] — Bbox閃爍與ID切換調校所屬的追蹤插件
- [[DS640-Migration-Guide]] — 升級相關注意事項（PyDS凍結、Tracker ReID等）
