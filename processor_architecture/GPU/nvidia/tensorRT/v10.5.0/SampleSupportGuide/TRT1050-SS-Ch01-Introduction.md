---
title: TensorRT 10.5.0 Sample Support Guide Ch01 - Introduction
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/sample-support-guide/index.html#samples
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Sample Support Guide 第 1 章：sample 一覽，以及 C++ 與 Python sample 的建置與執行方式。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/SampleSupportGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - sample-support-guide
---

# 1. Introduction

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/sample-support-guide/index.html#samples>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Sample-Support-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[trtexec_help]]

## 重點

這些 sample 示範 TensorRT 在多種情境的用法，並凸顯介面的不同能力。

> 官方提醒：TensorRT sample 僅供示範說明，**不是量產等級的程式碼，也不應視為量產範例**。

### Sample 一覽

| 主題 | Sample 名稱 | 說明 |
|------|-------------|------|
| `trtexec` | `trtexec` | 不必自己寫應用程式就能快速使用 TensorRT 的工具（見 [[trtexec_help]]） |
| Hello World（ONNX） | sampleOnnxMNIST | 把 ONNX 格式、以 MNIST 訓練的模型轉成 TensorRT 網路 |
| 逐層建 RNN | sampleCharRNN | 用 TensorRT API 逐層建 RNN、設定權重與 I/O 後推論 |
| INT8 推論 | sampleINT8API | 設定每個 tensor 的動態範圍與 layer 的運算精度 |
| 指定 I/O 格式 | sampleIOFormats | 以 MNIST ONNX 模型建 engine 與推論，並與標準答案比對 |
| 動態形狀手寫數字辨識 | sampleDynamicReshape | 以 engine 把動態形狀輸入縮放成 MNIST 模型所需大小 |
| 演算法選擇 API | sampleAlgorithmSelector | 以 MNIST 示範演算法選擇 API 的端對端用法 |
| 匯入 ONNX（Python） | introductory_parser_samples | 以 ONNX parser 對各框架訓練的 ResNet-50 推論 |
| Hello World（PyTorch） | network_api_pytorch_mnist | 在 PyTorch 訓練、在 TensorRT 重建網路、匯入權重並推論 |
| 自訂 layer plugin | onnx_custom_plugin | 以 TensorRT plugin 實作 Hardmax，執行含該運算的 ONNX BiDAF 問答模型 |
| YOLOv3 物件偵測 | yolov3_onnx | 完整 ONNX pipeline（含前後處理）執行 YOLOv3-608 |
| PackNet 自訂層 | onnx_packnet | 示範 ONNX 圖中的自訂 layer，並以 ONNX-graphsurgeon 處理 |
| Refit（ONNX） | engine_refit_onnx_bidaf | 由 ONNX BiDAF 建 engine 並 refit |
| EfficientDet | efficientdet | Google EfficientDet 模型的轉換與執行 |
| EfficientNet | efficientnet | Google EfficientNet 模型的轉換與執行 |
| CoordConv plugin | sampleOnnxMnistCoordConvAC | 含自訂 CoordConv layer 的 MNIST ONNX 模型 |
| TF Object Detection API | tensorflow_object_detection_api | TensorFlow Object Detection API Model Zoo 模型的轉換與執行 |
| Detectron 2 | detectron2 | Detectron 2 Model Zoo 的 Mask R-CNN R50-FPN 3x 模型 |
| 具名輸入維度 | sampleNamedDimensions | 解析含具名輸入維度的 ONNX 模型並建 engine |
| Progress Monitor | sampleProgressMonitor（C++）、simple_progress_reporter（Python） | 建 engine 時使用 Progress Monitor |
| Python plugin | python_plugin | 以 Python 定義 TensorRT plugin |
| Weight-stripping | sample_weight_stripping | 由 ONNX 建構並 refit weight-stripped engine |
| 資料相依輸出形狀（C++） | sampleNonZeroPlugin | 以 NonZero 示範資料相依輸出形狀的 plugin |
| 資料相依輸出形狀（Python） | non_zero_plugin | 同上的 Python 版 |
| Aliased I/O | aliased_io_plugin | 示範具 aliased I/O 的 plugin（原地更新） |

## 1.1 C++ sample 入門

- 位置：`/usr/src/tensorrt/samples`（套件目錄），也可在 GitHub 取得。隨 TensorRT 出貨的 C++ sample 有：sampleOnnxMNIST、sampleCharRNN、sampleINT8API、sampleIOFormats、sampleDynamicReshape、sampleAlgorithmSelector、sampleOnnxMnistCoordConvAC、sampleNamedDimensions、sampleProgressMonitor、sampleNonZeroPlugin。
- 每個 C++ sample 在 GitHub 都附 `README.md`，說明運作方式、程式碼與逐步的執行與驗證。

### 在 Linux 上執行

若以 Debian 檔安裝，請先把 `/usr/src/tensorrt` 複製到新目錄再編譯；若以 tar 安裝，sample 在 `{TAR_EXTRACT_PATH}/samples`。建置全部 sample 並執行其中之一：

```bash
cd <samples_dir>
make -j4          # 以 4 個工作並行編譯
cd ../bin
./<sample_bin>
```

### 在 Windows 上執行

所有 C++ sample 都以 Visual Studio Solution 檔提供：開啟對應 Solution 並建置，執行檔會輸出到 `(ZIP_EXTRACT_PATH)\bin`，可直接執行或在 Visual Studio 中執行。

## 1.2 Python sample 入門

- 位置：`/usr/src/tensorrt/samples/python`；隨出貨的 Python sample 包含 introductory_parser_samples、network_api_pytorch_mnist、onnx_custom_plugin、yolov3_onnx、onnx_packnet、engine_refit_onnx_bidaf、efficientdet、efficientnet、tensorflow_object_detection_api、detectron2、simple_progress_reporter、python_plugin、sample_weight_stripping、non_zero_plugin、aliased_io_plugin。

### 執行 Python sample

通常為兩步：

```bash
python3 -m pip install -r requirements.txt      # 1. 安裝該 sample 的相依套件
python3 sample.py [-d DATA_DIR]                 # 2. 執行；若 sample 資料不在預設位置，以 -d 指定
```

詳情見各 sample 的 `README.md`。

> 語言修正：官方此處寫 `python<x>` 為 `python2` 或 `python3`；TensorRT 10.5 已不支援 Python 2（見 [[TRT1050-IG-Ch03-InstallingTensorRT]]，wheel 支援 Python 3.8～3.12），實務上一律用 `python3`。另外，官方在「Getting Started With Python Samples」段落仍寫成 “Every C++ sample includes a README.md”，應為 Python sample，屬原文筆誤。

---
上一篇：[[TRT1050-SS-Intro]]｜索引：[[tensorRT/v10.5.0/SampleSupportGuide/_index|索引]]｜下一篇：[[TRT1050-SS-Ch02-CrossCompilingSamples]]
