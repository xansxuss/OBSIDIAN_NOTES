---
title: TensorRT 10.5.0 Performance - 效能最佳化策略
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/optimization.html
author:
published:
created: 2026-11-20
description: TensorRT 推論效能最佳化核心策略：Batching、Multi-Streaming、CUDA Graphs、Layer Fusion、資源限制與確定性戰術選擇。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/Performance
tags:
  - TensorRT
  - 效能最佳化
  - Batching
  - CUDA-Graphs
  - LayerFusion
  - Multi-Streaming
---

# TensorRT 效能最佳化策略

---

## 1. Batching（批次推論）

**最重要的最佳化手段**：在 GPU 上最大化平行計算結果數量。

| 重點 | 說明 |
|------|------|
| 增大 batch size | 分攤每層的 overhead；向量-矩陣乘變成矩陣-矩陣乘，效率大幅提升 |
| FP16/INT8 最佳 batch | batch size 為 **32 的倍數**時，Tensor Core 利用率最高 |
| 超大 batch（N > 2^16） | 可能需要額外的索引計算，建議避免 |
| Ada Lovelace 以上 | **較小** batch 有時可讓 L2 cache 命中率更高，需實測 |
| 無法批次時的策略 | 機會性批次（Opportunistic Batching）：等待固定時間 T，收集同時到達的請求一起批次處理 |

> NVIDIA Triton Inference Server 提供動態批次（Dynamic Batching）功能，可搭配 TensorRT Engine 使用。

---

## 2. Within-Inference Multi-Streaming（推論內多 Stream）

讓同一次推論中不同層並行執行於多個 CUDA Stream。

```cpp
// 設定最多可用的輔助 stream 數（此例為 7 個輔助 + 1 個主 stream = 8 個）
config->setMaxAuxStreams(7);

// 查詢實際使用的輔助 stream 數
int32_t nbAuxStreams = engine->getNbAuxStreams();

// 自訂輔助 stream（可選）
std::vector<cudaStream_t> streams(nbAuxStreams);
for (int32_t i = 0; i < nbAuxStreams; ++i)
    cudaStreamCreate(&streams[i]);
context->setAuxStreams(streams.data(), nbAuxStreams);
```

**同步保證：**
- `enqueueV3()` 開始時：所有輔助 stream 等待主 stream
- `enqueueV3()` 結束時：主 stream 等待所有輔助 stream

> **注意：** 啟用輔助 stream 會增加記憶體使用量（部分 activation buffer 無法重複利用）。

---

## 3. Cross-Inference Multi-Streaming（跨推論多 Stream）

多個 Execution Context 在不同 stream 並行呼叫 `enqueueV3()`。

**注意事項：**
- 多 stream 共享 GPU 計算資源，可能導致每個 stream 可用資源少於 build 時假設的量
- TensorRT 可能因此選擇次優戰術
- 解法：**Build 時限制可用計算資源**（見第 6 節），使選出的戰術更貼近實際執行條件
- 常見 Pattern：Worker thread pool，每個 thread 持有獨立的 Execution Context 和 CUDA stream

---

## 4. CUDA Graphs

將一系列 kernel 打包成 graph，讓 CUDA 最佳化排程，**減少 CPU Enqueue 開銷**。

```cpp
// 先執行一次更新內部狀態（尤其 dynamic shape 時必要）
context->enqueueV3(stream);

// 捕獲 Graph
cudaGraph_t graph;
cudaGraphExec_t instance;
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
context->enqueueV3(stream);
cudaStreamEndCapture(stream, &graph);
cudaGraphInstantiate(&instance, graph, 0);

// 推論時改用 Graph Launch
for (int i = 0; i < iterations; ++i) {
    cudaGraphLaunch(instance, stream);
    cudaStreamSynchronize(stream);
}
```

### 限制

| 不支援 | 說明 |
|--------|------|
| Loops / Conditionals | `cudaStreamEndCapture()` 會回傳 `cudaErrorStreamCapture*` |
| Data-dependent shape 的層 | 同上；但 context 仍可繼續正常推論 |
| Legacy default stream | 隱式同步會破壞 capture；改用 `cudaStreamNonBlocking` |
| `cudaMemcpy()`（同步版） | 改用 `cudaMemcpyAsync()` |

**最佳實務：** 每個捕獲的 Graph 對應一個 Execution Context；使用 `createExecutionContextWithoutDeviceMemory()` 讓多個 Context 共享 activation 記憶體。

---

## 5. Layer Fusion（層融合）

TensorRT Build 階段自動嘗試融合相鄰的層以減少 kernel 啟動次數。

### 常見融合類型

| 融合組合 | 條件 |
|---------|------|
| Convolution + ReLU | 任意 Conv，Activation 型別為 kRELU |
| Convolution + GELU | 輸入輸出同精度（FP16 或 INT8）；需 Turing+ 且 CUDA ≥ 10.0 |
| Convolution + Clip | 任意 Conv，Activation 型別為 Clip |
| Convolution + ElementWise（sum/min/max） | Sum 不可跨 batch size 廣播 |
| Scale + Activation | Scale 後接 Activation |
| Padding + Conv/Deconv | 所有 padding 值需非負 |
| Shuffle + Reduce | Shuffle 只含 permute（無 reshape），Reduce 需設 keepDimensions |
| Shuffle + Shuffle | 兩個 Shuffle 可合併為一；需滿足轉置逆運算條件 |
| Convolution + Scale（kUNIFORM/kCHANNEL） | 透過調整 conv weights 融合；若 scale 有非常數 power 則停用 |
| Softmax + Log / TopK | Softmax 可選加 Log 後再接 TopK |
| Reduce → Pooling（kAVG） | Reduce 在 CHW 格式下對 H+W 做 kAVG，keepDimensions 需設定 |
| Depthwise + Pointwise Conv | 兩者精度均需 INT8；compute capability ≥ 7.2 |

### Reduction Operation Fusions

| 融合結果 | 組成 |
|---------|------|
| GELU | Unary + ElementWise 組合（tanh 或 erf 版） |
| L1Norm | kABS（Unary）+ kSUM（Reduce） |
| Sum of Squares | 相同輸入的 ElementWise Product + kSUM |
| L2Norm | Sum of Squares + kSQRT |
| LogSum | kSUM + kLOG |
| LogSumExp | kEXP + LogSum |

### Pointwise Fusion

相鄰的 Pointwise 層可合併。支援類型：Activation（所有類型）、Constant（僅 size==1）、ElementWise（所有類型）、Scale（kUNIFORM）、Unary（所有類型）。

融合後的層名稱範例：`fusedPointwiseNode(add1, relu1)`

---

## 6. 限制可用計算資源（Limiting Compute Resources）

用於模擬實際部署環境（如多個 stream 並行或目標 GPU 資源較少）。

```bash
# 啟動 CUDA MPS 控制 daemon
nvidia-cuda-mps-control -d

# 設定可用計算資源比例（此例 50%）
export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50

# 建立 Engine（此環境下選出的戰術更貼近實際執行條件）
trtexec --onnx=model.onnx ...

# 停止 CUDA MPS
echo quit | nvidia-cuda-mps-control
```

---

## 7. 確定性戰術選擇（Deterministic Tactic Selection）

TensorRT 在 Build 時評測所有可能戰術並選最快的；若多個戰術延遲相近，不同執行結果可能不同。

### 改善確定性的方法

| 方法 | API / 指令 |
|------|-----------|
| 鎖定 GPU 時脈頻率 | `sudo nvidia-smi -lgc <freq>`（見 Ch03） |
| 增加平均計時迭代次數 | `builderConfig->setAvgTimingIterations(8)`（預設 4） |
| 使用 Timing Cache | 重複使用同一 cache 跨多次 build，確保相同戰術選擇 |

> 增加迭代次數可提升確定性，但 Build 時間會相應延長。

---

## 相關筆記

- [[TRT1050-PF-Ch01-Benchmarking]] — trtexec 基準測試
- [[TRT1050-PF-Ch03-HWSWEnvironment]] — GPU 時脈與環境設定
- [[TRT1050-PF-Ch05-OverheadLayerOptimization]] — Shape 切換與 Layer 開銷最佳化
- [[TRT1050-IL-Ch02-WorkWithDynamicShapes]] — 動態形狀與 Optimization Profile
