---
title: "DeepStream 8.0 — Getting Started Ch4：Quickstart Guide"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_Quickstart.html
author:
published:
created: 2026-11-20
description: DeepStream 8.0 快速啟動參考應用程式 deepstream-app，涵蓋 dGPU 與 Jetson 平台
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GettingStarted
tags:
  - DeepStream
  - NVIDIA
  - Quickstart
  - deepstream-app
  - Triton
  - Jetson
  - dGPU
---

## Jetson 快速啟動

### 1. 提升時脈（建議執行）
```bash
sudo nvpmodel -m 0
sudo jetson_clocks
```

### 2. 執行參考應用程式
```bash
cd /opt/nvidia/deepstream/deepstream-8.0/samples/configs/deepstream-app
deepstream-app -c <config_file>
```

常用設定檔範例：

| 設定檔 | 說明 |
|--------|------|
| `source30_1080p_dec_infer-resnet_tiled_display.txt` | 30 路 1080p 解碼推論 |
| `source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display.txt` | 4 路含追蹤與 SGIE |
| `source1_usb_dec_infer_resnet.txt` | USB 攝影機輸入 |
| `source1_csi_dec_infer_resnet.txt` | CSI 攝影機輸入 |
| `source2_dewarper_test.txt` | 魚眼鏡頭校正 |

### 3. 預編譯範例
```bash
cd /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps
# 參照各子目錄 README 執行
```

### 疑難排解
首次執行新模型會花數分鐘建立 TensorRT engine 檔案，屬正常現象。

若 GStreamer 元件建立失敗：
```bash
rm ~/.cache/gstreamer-1.0/registry.aarch64.bin
# 重新執行
```

---

## dGPU（x86）快速啟動

### 執行參考應用程式
```bash
cd /opt/nvidia/deepstream/deepstream-8.0/samples/configs/deepstream-app
deepstream-app -c <config_file>
```

含第二顆 GPU 的設定檔：
- `source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display_gpu1.txt`

若 GStreamer 元件建立失敗：
```bash
rm ~/.cache/gstreamer-1.0/registry.x86_64.bin
```

---

## Triton Inference Server 使用

### dGPU x86
```bash
docker pull nvcr.io/nvidia/deepstream:8.0-triton-multiarch
# 啟動時掛載 GPU 與 X11
docker run --gpus "device=0" -v /tmp/.X11-unix:/tmp/.X11-unix \
  -e DISPLAY=$DISPLAY nvcr.io/nvidia/deepstream:8.0-triton-multiarch
```
基於 Triton 2.56.0（NGC 25.03），Ubuntu 24.04。首次啟動需時間建立 compute cache。

### dGPU ARM（GH200/GB200）
```bash
docker pull nvcr.io/nvidia/deepstream:8.0-triton-arm-sbsa
docker run --runtime=nvidia --gpus all \
  nvcr.io/nvidia/deepstream:8.0-triton-arm-sbsa
```
僅支援 `nv3dsink` 顯示輸出。

### Jetson
```bash
# 裸機安裝 Triton backends（預設安裝 Triton 2.60.0）
sudo ./triton_backend_setup.sh

# backends 位置
/opt/nvidia/deepstream/deepstream/lib/triton_backends
```
或使用 `nvcr.io/nvidia/deepstream:8.0-triton-multiarch` 容器。

---

## 進階執行選項

### 多設定檔同一程序
```bash
export CUDA_DEVICE_MAX_CONNECTIONS=32
deepstream-app -c gpu_config.txt -c dla_config.txt
```

### DLA 加速
Jetson AGX Thor **不支援** DLA，其餘 Jetson 平台可用。

### 儲存 TensorRT Engine 檔案
首次執行需 `sudo` 才能將 engine 檔案寫入：
```bash
sudo deepstream-app -c source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display.txt
```

### 無顯示器（Headless）模式
在設定檔中啟用 RTSP sink，並停用 EGL sink：
```ini
[sink-group]
enable=0   # 停用 nveglglessink
# 另啟用 RTSP sink group
```

## 相關筆記

- [[Ch3-Installation]] — 安裝步驟
- [[Ch5-Docker-Containers]] — 容器清單
