---
title: TensorRT 8.5.3 Developer Guide - Ch13 Performance Best Practices
source: https://web.archive.org/web/20230206032744/https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html
author: NVIDIA
published: 2023-01-20
created: 2026-11-20
description: TensorRT 效能最佳化實務，含效能量測（Latency/Throughput/CUDA Events/Nsight）、批次處理、CUDA Graphs、層融合、Tensor Core 對齊與 Builder 最佳化
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/DeveloperGuide
tags:
  - TensorRT
  - 效能最佳化
  - CUDA-Graphs
  - Nsight
  - Profiling
  - NVIDIA
---

# Ch13 Performance Best Practices

> 原始文件：https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#performance

相關筆記：[[TRT853-DG-Ch05-HowTensorRTWorks]] | [[TRT853-DG-Ch07-WorkingWithINT8]] | [[TRT853-DG-Ch08-WorkingWithDynamicShapes]]

---

## 13.1 效能量測

### 13.1.1 Wall-Clock 計時

使用 C++11 `<chrono>` 量測主機端推論時間：

```cpp
#include <chrono>
auto startTime = std::chrono::high_resolution_clock::now();
context->enqueueV2(&buffers[0], stream, nullptr);
cudaStreamSynchronize(stream); // 必須同步，推論為非同步
auto endTime = std::chrono::high_resolution_clock::now();
float totalTime = std::chrono::duration<float, std::milli>(endTime - startTime).count();
```

### 13.1.2 CUDA Events（推薦）

避免主機端同步帶來的雜訊，使用 CUDA Event API 在 GPU 端計時：

```cpp
cudaEvent_t start, end;
cudaEventCreate(&start);
cudaEventCreate(&end);

cudaEventRecord(start, stream);
context->enqueueV2(&buffers[0], stream, nullptr);
cudaEventRecord(end, stream);

cudaEventSynchronize(end);
float totalTime;
cudaEventElapsedTime(&totalTime, start, end);
```

### 13.1.3 TensorRT 內建 Profiler

實作 `IProfiler` 介面，可取得每層的執行時間，用於識別瓶頸：

```cpp
// 在 setProfiler() 後呼叫 enqueueV2()，完成後 Profiler 會被回呼
context->setProfiler(&myProfiler);
context->reportToProfiler();
```

> 注意：迴圈內的層會被編譯為單一整體層，因此無法取得個別計時。

### 13.1.4 CUDA 效能分析工具（Nsight Systems）

**推薦工具：NVIDIA Nsight Systems**（`nsys`，取代已棄用的 nvprof）

**基本用法：**
```bash
# 建構並序列化引擎（第一階段）
trtexec --onnx=foo.onnx --profilingVerbosity=detailed --saveEngine=foo.plan

# 分析推論階段（第二階段）
nsys profile -o foo_profile --capture-range cudaProfilerApi \
  trtexec --loadEngine=foo.plan --warmUp=0 --duration=0 --iterations=50
```

**ProfilingVerbosity 設定（NVTX 標記詳細程度）：**

| 等級 | 設定 | 說明 |
|------|------|------|
| kNONE | `ProfilingVerbosity::kNONE` | 停用 NVTX 標記 |
| kDETAILED | `ProfilingVerbosity::kDETAILED` | 顯示輸入/輸出尺寸、操作、策略編號等詳細資訊 |

**DLA 效能分析：**
```bash
nsys profile -t cuda,nvtx,nvmedia,osrt --accelerator-trace=nvmedia \
  /usr/src/tensorrt/bin/trtexec --loadEngine=alexnet_int8.plan --iterations=20
```

### 13.1.5 記憶體追蹤

建立自訂 GPU 分配器（實作 `IGpuAllocator`），設定給 `IBuilder` 或 `IRuntime`，以統計記憶體使用：

```bash
# 行動平台（記憶體不足時）增加 Swap
sudo fallocate -l 4G /swapfile && sudo mkswap /swapfile && sudo swapon -a
```

---

## 13.2 效能量測的軟硬體環境

| 議題 | 說明 |
|------|------|
| **GPU 資訊查詢** | `nvidia-smi -q` 查詢硬體資訊；`nvidia-smi dmon` 監控時鐘/功耗/溫度 |
| **時鐘鎖定** | `sudo nvidia-smi -lgc <freq>` 鎖定時鐘；`-rgc` 解除鎖定 |
| **功率降頻** | 平均功耗超過上限時自動降頻，建議鎖定較低頻率以穩定量測 |
| **溫度降頻** | 超過約 85°C 時降頻；被動冷卻 GPU 需確保氣流通過裝置 |
| **PCIe 頻寬（dGPU）** | H2D/D2H 資料傳輸，建議用 Pinned Memory、`cudaHostAlloc()` |
| **TCC vs WDDM（Windows）** | TCC 模式禁用圖形，推論效能更穩定；`sudo nvidia-smi -dm [0|1]` |

**Enqueue-Bound 工作負載：**
- 若 `Enqueue Time ≈ GPU Compute Time`，表示工作負載受限於核心啟動延遲
- 解決方法：增大批次大小，或使用 **CUDA Graphs** 減少啟動開銷
- 含迴圈或條件分支的模型無法使用 CUDA Graphs

**BlockingSync vs SpinWait：**
- `cudaEventBlockingSync`：阻塞同步，省 CPU 但量測較不穩定
- `cudaEventDefault`（spin-wait）：持續輪詢，量測更穩定但耗 CPU
- trtexec 預設 BlockingSync；`--useSpinWait` 切換為 SpinWait

---

## 13.3 TensorRT 效能最佳化策略

### 13.3.1 批次處理（Batching）

- **最重要的最佳化：** 盡量並行計算，大批次更能分攤層間同步開銷
- 批次大小為 32 的倍數對 FP16/INT8 的 Tensor Core 最有利
- 極大批次（`N > 2^16`）可能增加索引計算開銷，應盡量避免
- **Opportunistic Batching：** 伺服器端等待時間 T，聚合請求後一次推論

### 13.3.2 CUDA 串流（Streaming）

```
1. 識別獨立批次
2. 為每個獨立批次建立一個 cudaStream_t 與 IExecutionContext
3. 以 enqueueV2() 非同步送入工作
4. 最後統一 cudaStreamSynchronize()
```

> 多串流共享計算資源，可能導致引擎選用的策略在實際執行時不是最佳。可在建構引擎時用 CUDA MPS 限制可用計算資源（見 13.3.5）。

### 13.3.3 CUDA Graphs

CUDA Graph 可將核心啟動序列預先組成圖，大幅減少 CPU 下達指令的開銷：

```cpp
// 1. 先呼叫一次 enqueueV3() 以更新內部狀態
context->enqueueV3(stream);

// 2. 捕捉 CUDA Graph
cudaGraph_t graph;
cudaGraphExec_t instance;
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
context->enqueueV3(stream);
cudaStreamEndCapture(stream, &graph);
cudaGraphInstantiate(&instance, graph, NULL, NULL, 0);

// 3. 後續推論使用 Graph 啟動
for (int i = 0; i < iterations; ++i) {
    cudaGraphLaunch(instance, stream);
    cudaStreamSynchronize(stream);
}
```

> 注意：含迴圈或條件分支的模型不支援 CUDA Graph 捕捉。

### 13.3.4 層融合（Fusions）

TensorRT 在 Build 階段自動嘗試各種融合最佳化，可用 `kINFO` 等級 Logger 查看融合結果。

**常見層融合：**

| 融合類型                                | 說明                                       |
| ----------------------------------- | ---------------------------------------- |
| Conv + ReLU/GELU/Clip               | 卷積輸出直接計算激勵，省一次核心呼叫                       |
| Conv + ElementWise（Sum/Min/Max）     | 融合加法/最大/最小操作                             |
| Padding + Conv/Deconv               | 合併成單一層（非負 padding）                       |
| Shuffle + Reduce                    | 無 reshape 的 Shuffle + keepDims Reduce 融合 |
| Shuffle + Shuffle                   | 兩個連續 Shuffle 合為一個                        |
| Scale + Activation                  | Scale 後的激活融合                             |
| Conv + Pooling                      | 同精度時融合                                   |
| SoftMax + Log                       | 融合為單一 SoftMax                            |
| SoftMax + TopK                      | 融合為單一層                                   |
| FullyConnected                      | 轉換為卷積層後套用卷積融合                            |
| GELU/L1Norm/L2Norm/LogSum/LogSumExp | 多元素運算識別並融合                               |

**PointWise Fusion：** 相鄰 PointWise 層（Activation、Constant、ElementWise、Scale、Unary）可融合為單一層。

**Q/DQ Fusion（量化圖）：** `[DQ, DQ] > Node > Q` 序列融合為量化節點；自動交換/插入/消除多餘 Q/DQ 節點。

### 13.3.5 限制計算資源

在建構引擎時限制可用計算資源，使引擎更符合實際執行環境：

```bash
# 1. 啟動 CUDA MPS
nvidia-cuda-mps-control -d

# 2. 限制為 50% 計算資源
export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50

# 3. 建構引擎

# 4. 停止 MPS
echo quit | nvidia-cuda-mps-control
```

### 13.3.6 決定性策略選擇

TensorRT 的策略選擇基於延遲量測，可能因測量誤差導致不同建構結果。改善方式：

| 方法 | 說明 |
|------|------|
| 鎖定 GPU 時鐘 | `sudo nvidia-smi -lgc <freq>` 減少時鐘浮動帶來的策略選擇差異 |
| 增加平均計時迭代 | `builderConfig->setAvgTimingIterations(8)` 預設 4 次 |
| 使用 Timing Cache | 跨建構執行重用計時結果，確保相同策略選擇 |

### 13.3.7 Transformer 效能

TensorRT 加速 Transformer（BERT/GPT/T5 等）的技術：
- 自注意力區塊與 Layer Norm 的激進 PointWise 融合
- 消除 Transpose 操作
- K/V/Q 的 GEMM 融合為單一大型 GEMM

**三種 Transformer 推論方案比較：**

| 特性 | 原生 TensorRT (ONNX) | TensorRT OSS demoBERT | FasterTransformer |
|------|--------------------|-----------------------|-------------------|
| 模型支援 | 大多數 ONNX 模型 | 僅 BERT | 僅特定模型 |
| 完整 MHA 融合 | 否（未來版本改善） | 是 | 是 |
| 可變序列長度 | 否 | 是 | 是 |
| KV Cache | 否 | 不適用 | 是 |
| 多 GPU/節點 | 否 | 否 | 是 |

> TRT 8.5.3 僅加速顯式量化模式的 Transformer；T4 GPU 例外，隱式量化仍保留 INT8 GEMM。

---

## 13.4 各層效能最佳化重點

| 層 | 最佳化建議 |
|----|-----------|
| **Concatenation** | 隱式批次模式下，輸出 concat 無法跨批次廣播，強制複製資料 |
| **Gather** | 使用 axis=0 效能最佳 |
| **Reduce** | 優先對最後維度做 Reduce（尾部規約），記憶體存取連續 |
| **RNN** | 使用 RNNv2 或 Loop API；批次大小盡量為 64 的倍數；避免雙向 RNN |
| **TopK** | 使用小 K 值，對最後維度操作，記憶體存取最優 |

---

## 13.5 Tensor Core 對齊要求

Tensor Core 對齊特定維度對效能有關鍵影響：

| Tensor Core 操作類型 | 建議對齊（元素數） |
|--------------------|----------------|
| TF32 | 4 |
| FP16（稠密） | 8 |
| FP16（稀疏） | 16 |
| INT8 | 32 |

- Convolution/Deconvolution：I/O **通道維度**對齊
- MatrixMultiply/FullyConnected：矩陣的 **K** 和 **N** 維度對齊

> 若不對齊，TensorRT 會自動補齊（padding）以利用 Tensor Core，但直接符合對齊要求效能更佳。

---

## 13.6 自訂 Plugin 效能最佳化

- 盡量支援多種 I/O 格式，減少 TensorRT 插入重新格式化層的需求
- 先在獨立 CUDA 程式中驗證正確性，再整合為 Plugin
- 適用標準 CUDA 最佳化實務（coalesced access、shared memory、warp 利用率等）

---

## 13.7 Python API 效能注意事項

- 推論時間 C++ 與 Python API 幾乎相同
- 使用 `pycuda` 或 `cupy` 傳輸資料到 GPU
- 建議分配 Pinned Memory：`pycuda.driver.pagelocked_empty()`

---

## 13.8 改善模型精確度

| 步驟 | 方法 |
|------|------|
| 驗證層輸出 | 使用 Polygraphy `--validate` 檢查 NaN/Inf；與 ONNX Runtime 對比 |
| 控制層精度 | `setOutputType()`、`setPrecision()` 指定特定層使用更高精度 |
| 重新校準 | 更換更具代表性的校準資料集；PyTorch 嘗試 QAT |
| Algorithm Selector | 比較不同建構執行的策略選擇，停用不穩定策略 |

---

## 13.9 最佳化 Builder 效能

### 13.9.1 Timing Cache

TensorRT 自動建立層計時快取，相同層配置直接重用而無需重新計時：

```cpp
// 載入現有快取
ITimingCache* cache = config->createTimingCache(cacheFile.data(), cacheFile.size());
config->setTimingCache(*cache, false);

// 建構後序列化快取
IHostMemory* serializedCache = cache->serialize();

// 停用快取（若需要）
config->setFlag(BuilderFlag::kDISABLE_TIMING_CACHE);
```

### 13.9.2 策略選擇啟發式（Ampere+）

使用啟發式方法在正式計時前預先剪枝，減少 Build 時間（僅限 Ampere 或更新 GPU）：

```cpp
config->setFlag(BuilderFlag::kENABLE_TACTIC_HEURISTIC);
```

---

## 導覽

← [[TRT853-DG-Ch12-WorkingWithDLA]] | [[TRT853-DG-Ch14-Troubleshooting]] →
