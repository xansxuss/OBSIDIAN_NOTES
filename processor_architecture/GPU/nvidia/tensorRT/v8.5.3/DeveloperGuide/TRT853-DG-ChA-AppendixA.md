---
title: TensorRT 8.5.3 Developer Guide - Appendix A
source: https://web.archive.org/web/20230206032744/https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html
author: NVIDIA
published: 2023-01-20
created: 2026-11-20
description: TensorRT 附錄：資料格式說明（CHW/HWC/向量化格式）、trtexec 命令列工具完整旗標參考、術語表與第三方授權聲明
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/DeveloperGuide
tags:
  - TensorRT
  - trtexec
  - 資料格式
  - 命令列工具
  - NVIDIA
---

# Appendix A

> 原始文件：https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html

---

## A.1 資料格式說明

TensorRT 支援多種資料格式，分為**資料型別**與**記憶體布局**兩個面向。

### 資料型別（Data Type）

| 型別 | 說明 |
|------|------|
| FP32 | 32-bit 浮點數（單精度） |
| FP16 | 16-bit 浮點數（半精度） |
| INT32 | 32-bit 整數 |
| INT8 | 8-bit 整數 |

### 記憶體布局（Layout Format）

| 布局 | 說明 |
|------|------|
| **CHW**（NCHW） | 每個通道的所有像素連續儲存；矩陣以通道順序排列 |
| **HWC**（NHWC） | 每個像素的所有通道值連續儲存；適合 GPU 連續存取 |
| **NC/2HW2**（kCHW2） | 每兩個通道的值打包為一組，放入同一個 HxW 矩陣；適合奇數通道時補空白 |
| **NHWC8**（kHWC8） | 每個 HxW 位置包含所有通道值，以 8-tuple 打包；C 補齊為 8 的倍數 |

> `NC/2HW2` 與 `NHWC8` 是針對 FP16 推論最佳化的向量化格式，可減少記憶體存取次數。

---

## A.2 命令列工具

### A.2.1 trtexec

`trtexec` 是 TensorRT 附帶的命令列效能測試與引擎生成工具，位於 `samples` 目錄。

**主要用途：**
1. 對模型進行效能基準測試（隨機或使用者提供的輸入資料）
2. 從模型生成序列化引擎（.plan 檔案）
3. 生成序列化 Timing Cache

**效能指標說明：**

| 指標 | 說明 |
|------|------|
| **Throughput** | 查詢數 ÷ Total Host Walltime，遠低於 GPU Compute Time 倒數時表示 GPU 未充分利用 |
| **Host Latency** | H2D + GPU Compute + D2H 的總延遲（單次查詢） |
| **Enqueue Time** | 主機端下達查詢的延遲（CUDA API 呼叫 + 核心啟動）；若大於 GPU Compute Time 表示 CPU 為瓶頸 |
| **H2D Latency** | 主機到裝置的資料傳輸延遲 |
| **D2H Latency** | 裝置到主機的資料傳輸延遲 |
| **GPU Compute Time** | 實際 GPU 執行 CUDA 核心的延遲 |
| **Total Host Walltime** | 第一個查詢到最後一個查詢完成的掛鐘時間 |
| **Total GPU Compute Time** | 所有查詢的 GPU Compute Time 總和；遠小於 Total Host Walltime 表示 GPU 利用率偏低 |

#### A.2.1.1 Build 階段旗標

| 旗標 | 說明 |
|------|------|
| `--onnx=<model>` | 指定輸入 ONNX 模型 |
| `--deploy=<prototxt>` | 指定 Caffe prototxt 模型（舊格式） |
| `--uff=<model>` | 指定 UFF 模型（已棄用） |
| `--output=<tensor>` | 指定輸出張量名稱（UFF/Caffe 格式需要） |
| `--maxBatch=<BS>` | 最大批次大小（UFF/Caffe 格式用） |
| `--minShapes=<shapes>` / `--optShapes=<shapes>` / `--maxShapes=<shapes>` | 指定動態形狀範圍（ONNX 格式用） |
| `--memPoolSize=<pool_spec>` | 設定 Workspace 與 DLA 記憶體池大小（取代已棄用的 `--workspace`） |
| `--saveEngine=<file>` | 儲存序列化引擎至指定路徑 |
| `--fp16` / `--int8` / `--noTF32` / `--best` | 指定網路精度 |
| `--sparsity=[disable\|enable\|force]` | 結構化稀疏策略（force 會覆寫 ONNX 權重，僅用於效能測試） |
| `--timingCacheFile=<file>` | 指定 Timing Cache 檔案 |
| `--verbose` | 開啟詳細日誌 |
| `--buildOnly` | 只建構引擎，不執行推論 |
| `--profilingVerbosity=[layer_names_only\|detailed\|none]` | 設定分析詳細程度（NVTX 標記） |
| `--dumpLayerInfo` / `--exportLayerInfo=<file>` | 顯示/匯出每層資訊 |
| `--precisionConstraints=<spec>` | 精度限制：`none`（無）/`prefer`（盡量符合）/`obey`（必須符合）|
| `--layerPrecisions=<spec>` | 指定各層精度，例：`--layerPrecisions=*:fp16,layer_1:fp32` |
| `--layerOutputTypes=<spec>` | 指定各層輸出型別，例：`--layerOutputTypes=*:fp16,layer_1:fp32+fp16` |
| `--layerDeviceTypes=<spec>` | 指定各層裝置型別（GPU 或 DLA） |
| `--useDLACore=N` | 使用指定 DLA Core |
| `--allowGPUFallback` | 允許 DLA 不支援的層回退到 GPU |
| `--heuristic` | 啟用 Build 策略選擇啟發式（Ampere+） |

#### A.2.1.2 Inference 階段旗標

| 旗標 | 說明 |
|------|------|
| `--loadEngine=<file>` | 從序列化 PLAN 檔載入引擎 |
| `--batch=<N>` | 推論批次大小（UFF/Caffe 格式用） |
| `--shapes=<shapes>` | 指定推論輸入形狀（ONNX/Explicit Batch 用） |
| `--warmUp=<ms>` / `--duration=<sec>` / `--iterations=<N>` | 暖機時間、推論持續時間、迭代次數 |
| `--useCudaGraph` | 使用 CUDA Graph 捕捉並啟動推論（含迴圈/條件分支的模型不支援） |
| `--noDataTransfers` | 停用 H2D/D2H 資料傳輸 |
| `--streams=<N>` | 以多串流並行執行推論 |
| `--verbose` | 開啟詳細日誌 |
| `--dumpProfile` / `--exportProfile=<file>` | 顯示/匯出每層效能分析結果 |
| `--separateProfileRun` | 分開進行效能分析執行 |
| `--useSpinWait` | 以 SpinWait 方式同步（較穩定，但耗 CPU） |

> 完整旗標說明：`trtexec --help`

**常用情境範例：**

```bash
# 基準測試（ONNX 模型，FP16，動態形狀）
trtexec --onnx=model.onnx --fp16 \
  --minShapes=input:1x3x224x224 \
  --optShapes=input:8x3x224x224 \
  --maxShapes=input:16x3x224x224

# 生成引擎並儲存
trtexec --onnx=model.onnx --int8 --calib=calib.cache --saveEngine=model.plan

# 載入引擎進行推論效能測試
trtexec --loadEngine=model.plan --warmUp=500 --duration=10 --useCudaGraph

# 效能問題診斷（詳細輸出）
trtexec --onnx=model.onnx --verbose --profilingVerbosity=detailed \
  --dumpLayerInfo --dumpProfile --separateProfileRun \
  --useCudaGraph --noDataTransfers --useSpinWait --duration=60
```

---

## A.3 術語表

| 術語 | 定義 |
|------|------|
| **Device（裝置）** | 特定 GPU；相同型號且相同配置的兩張 GPU 視為相同裝置 |
| **Platform（平台）** | 架構 + OS 的組合（如：x86 Linux、AArch64 QNX）；不同架構或 OS 視為不同平台 |

---

## A.4 第三方授權聲明（摘要）

TensorRT 使用以下第三方軟體：

| 軟體 | 授權 |
|------|------|
| Google Protobuf | BSD 3-Clause |
| Google Flatbuffers | Apache License 2.0 |
| BVLC Caffe | BSD 2-Clause |
| half.h | MIT License |
| jQuery.js | MIT License |
| FreeBSD CRC | BSD |
| ONNX Model Zoo | MIT License |
| ResNet-50 Caffe Models | MIT License |
| OpenSSL | Apache License 2.0 |

---

## 導覽

← [[TRT853-DG-Ch14-Troubleshooting]] | [[TRT853-DG-Notices]] →
