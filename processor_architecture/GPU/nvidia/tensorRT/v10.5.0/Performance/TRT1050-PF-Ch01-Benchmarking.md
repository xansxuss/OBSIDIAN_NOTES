---
title: TensorRT 10.5.0 – Performance Benchmarking using trtexec
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/benchmarking.html
author: 
published: 
created: 2026-11-20
description: 使用 trtexec 進行 TensorRT 效能基準測試：ONNX 直接測試、INT8/FP8 量化流程、逐層延遲分析，以及 Plan 檔案測試指令。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/Performance
tags:
  - TensorRT
  - benchmarking
  - trtexec
  - performance
  - INT8
  - nvidia
---

# Performance Benchmarking using trtexec

---

## 基本 ONNX 測試

```bash
trtexec --onnx=resnet50-v1-12.onnx \
  --shapes=data:4x3x224x224 \
  --fp16 \
  --noDataTransfers \
  --useCudaGraph \
  --useSpinWait
```

**常用旗標：**

| 旗標 | 說明 |
|------|------|
| `--onnx` | 指定 ONNX 檔案路徑 |
| `--shapes=name:shape` | 設定輸入 tensor 形狀（逗號分隔多個）|
| `--fp16` | 啟用 FP16 tactic |
| `--noDataTransfers` | 排除 H2D/D2H 傳輸時間（純 GPU 計算）|
| `--useCudaGraph` | 使用 CUDA Graph 減少 kernel launch overhead |
| `--useSpinWait` | SpinWait 同步（結果更穩定）|
| `--loadEngine` | 直接載入已建好的 Plan 檔案 |

**查詢模型輸入名稱：**
```bash
polygraphy inspect model resnet50-v1-12.onnx
```

**效能摘要輸出重點：**
- `Throughput`：每秒推論次數（QPS）
- `Latency median`：中位數延遲（最具代表性）
- `GPU Compute Time`：排除 H2D/D2H 的純 GPU 時間

---

## INT8 量化測試

```bash
# 1. 安裝 ModelOptimizer
pip3 install --extra-index-url https://pypi.nvidia.com nvidia-modelopt

# 2. 量化 ONNX
python3 -m modelopt.onnx.quantization \
  --onnx_path resnet50-v1-12.onnx \
  --quantize_mode int8 \
  --output_path resnet50-v1-12-quantized.onnx

# 3. 測試量化模型（使用 --stronglyTyped 嚴格遵循量化型別）
trtexec --onnx=resnet50-v1-12-quantized.onnx \
  --shapes=data:4x3x224x224 \
  --stronglyTyped \
  --noDataTransfers --useCudaGraph --useSpinWait
```

> INT8 相比 FP16 可提升約 60% 吞吐量（ResNet-50 實測：811 vs 507 QPS）。

---

## 逐層延遲分析

```bash
trtexec --onnx=model.onnx \
  --shapes=data:4x3x224x224 \
  --stronglyTyped \
  --profilingVerbosity=detailed \  # 啟用詳細層資訊
  --dumpLayerInfo \                # 顯示每層的輸入/輸出/tactic
  --dumpProfile \                  # 顯示每層延遲
  --separateProfileRun             # 額外執行一次以取得穩定 profile 數據
```

**輸出範例（每層延遲）：**
```
Time(ms)  Avg.(ms)  Median(ms)  Time(%)  Layer
   34.64    0.0156      0.0154      1.1  resnetv17_pool1_fwd
 3142.40    1.4149      1.4162    100.0  Total
```

> ⚠️ 逐層 Total 通常比端到端延遲略長（有 profiling overhead）。

---

## 使用已建立的 Plan 檔案測試

```bash
trtexec --loadEngine=model.plan \
  --shapes=data:4x3x224x224 \
  --noDataTransfers --useCudaGraph --useSpinWait
```

---

## 測試時間設定

| 旗標 | 說明 | 預設值 |
|------|------|--------|
| `--warmUp=N` | 暖機時間（ms）| 200 ms |
| `--iterations=N` | 最少推論次數 | 10 次 |
| `--duration=N` | 最少測試時間（秒）| 3 秒 |

預設：至少 10 次迭代**或** 3 秒，取較長者。

---

## 相關參考

- [[TRT1050-PF-Ch02-MeasurementTechniques]] — 進階量測技術
- [[TRT1050-IL-Ch11-QuantizedTypes]] — INT8/FP8 量化型別
