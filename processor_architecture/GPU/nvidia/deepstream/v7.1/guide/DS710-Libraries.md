---
title: DeepStream 7.1 DeepStream Libraries (Developer Preview)
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Libraries.html
author: NVIDIA
published:
created: 2026-11-28
description: DeepStream Libraries（Developer Preview）：以 Python 提供 CV-CUDA、NvImageCodec、PyNvVideoCodec，安裝、範例 repo 設定、影像縮放範例與範例應用清單。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide
tags:
  - DeepStream
  - deepstream-7.1
  - CV-CUDA
  - nvImageCodec
  - PyNvVideoCodec
---

# DeepStream 7.1 DeepStream Libraries（Developer Preview）

把 **CV-CUDA**、**NvImageCodec**、**PyNvVideoCodec** 以 Python API 提供，可用在自訂框架（不依賴 GStreamer）；三者共用 CUDA 版本並以指定驅動驗證。

## 一、安裝

```bash
# 從 NGC 下載 wheel
pip3 install deepstream_libraries-1.1-cp310-cp310-linux_x86_64.whl
```

## 二、範例 repo

```bash
git clone https://github.com/NVIDIA-AI-IOT/deepstream_libraries.git
cd deepstream_libraries
sudo sh scripts/install_dependencies.sh
sh scripts/download_data.sh          # 測試影像與影片
```

## 三、入門：GPU 影像縮放

```python
import cvcuda
from nvidia import nvimgcodec

# 1. NvImageCodec 解碼（GPU）
decoder = nvimgcodec.Decoder()
inputImage = decoder.read("path/to/image.jpg")

# 2. 零拷貝轉成 CV-CUDA tensor（__cuda_array_interface__）
nvcvInputTensor = cvcuda.as_tensor(inputImage, "HWC")

# 3. CV-CUDA 縮放到 320x240（cubic）
cvcuda_stream = cvcuda.Stream()
with cvcuda_stream:
    nvcvResizeTensor = cvcuda.resize(nvcvInputTensor, (320, 240, 3), cvcuda.Interp.CUBIC)

# 4. NvImageCodec 編碼寫檔（同一 CUDA stream）
encoder = nvimgcodec.Encoder()
encoder.write("output.jpg",
              nvimgcodec.as_image(nvcvResizeTensor.cuda(), cuda_stream=cvcuda_stream.handle))
```

整條流程影像都留在 GPU，沒有 host ↔ device 複製。

## 四、範例應用

| 應用 | 內容 |
|------|------|
| Classification | 影像 / 影片分類（PyTorch 或 TensorRT） |
| Object-Detection | CV-CUDA 前處理 + TensorFlow / TensorRT 偵測 |
| Segmentation | CV-CUDA + PyTorch / TensorRT 語意分割 |
| Resize-Image | CV-CUDA + NvImageCodec 解碼、縮放、編碼 |
| Decode-Video | PyNvVideoCodec 解碼 |
| Encode-Video | PyNvVideoCodec 編碼 raw YUV |
| Transcode-Video | PyNvVideoCodec 轉碼 |

## 相關筆記

- [[DS710-SM-07-Python-AdvancedFeatures]]
