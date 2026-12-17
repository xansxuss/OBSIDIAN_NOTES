---
title: TensorRT 10.5.0 Performance - Shape 切換開銷與逐層最佳化
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/overhead-layer-optimization.html
author:
published:
created: 2026-11-20
description: Shape 切換與 Optimization Profile 切換的開銷說明，以及各層（Gather/Reduce/RNN/TopK等）、Tensor Core 與 Plugin 的效能最佳化建議。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/Performance
tags:
  - TensorRT
  - 效能最佳化
  - TensorCore
  - 動態形狀
  - Plugin
  - LayerOptimization
---

# Shape 切換開銷與逐層最佳化

---

## Shape 切換與 Profile 切換的開銷

**觸發條件：** `IExecutionContext` 切換至新的 Optimization Profile，或輸入 binding 的 shape 變更時。

TensorRT 需要重新計算整個網路的 tensor shape 和部分戰術所需資源，因此：
- **第一次 `enqueueV3()` 呼叫**（shape/profile 變更後）比後續呼叫慢
- 後續相同 shape 的推論不受影響

---

## 逐層效能最佳化建議

| Layer | 最佳化要點 |
|-------|----------|
| **Gather** | 使用 `axis=0` 可最大化效能；無可用融合 |
| **Reduce** | 對最後維度（tail）做 Reduction，確保記憶體循序存取；以支援融合的方式表達（見 [[TRT1050-PF-Ch04-Optimization]] Reduction Fusions） |
| **RNN** | 使用 Loop-based API（`ILoopLayer`）；TRT 自動套用 Loop Fusion、Unrolling、Loop-Invariant Code Motion；多個相同 MatrixMultiply 在 Unroll 後合併效果最佳；避免沿 sequence 維度的 MatrixMultiply 有循環資料相依 |
| **Shuffle** | 若 Shuffle 等效於 identity 操作（輸入輸出非網路 I/O），TRT 自動省略該層（無額外 kernel 或記憶體複製） |
| **TopK** | 使用較小的 K 值；沿最後維度做 reduction 以確保循序記憶體存取；多維同時 Reduction 可用 Shuffle 先 reshape 再操作 |

---

## 最佳化 Tensor Core 使用

Tensor Core 是 NVIDIA GPU 高效能推論的核心技術，支援 MatrixMultiply、Convolution、Deconvolution 等計算密集層。

### 建議的維度對齊要求

| Tensor Core 操作類型 | 建議對齊大小（元素數） |
|-------------------|------------------|
| TF32 | 4 |
| FP16（Dense） | 8 |
| FP16（Sparse 2:4） | 16 |
| INT8 | 32 |

**對齊說明：**
- Convolution/Deconvolution：I/O channel 維度需對齊
- MatrixMultiply（M×K × K×N）：K 與 N 維度需對齊

> 若不符合對齊要求，TRT 會隱式 padding 到最近的倍數（不增加計算量或記憶體流量）。

### 驗證 Tensor Core 使用率

```bash
# 使用 Nsight Systems 採樣 GPU metrics
nsys profile --gpu-metrics-device all ...
```

在 Nsight Systems UI 中查看：**SM instructions / Tensor Active** 行。

> 實際使用率不可能達到 100%（DRAM 讀寫、指令 stall 等 overhead 不可避免）；計算密集度越高的操作，Tensor Core 使用率越高。

---

## 最佳化自訂 Plugin

1. **先用獨立 CUDA 程式驗證正確性**，再加入效能量測與單元測試
2. **支援盡量多的輸入格式**，減少 TRT 在執行時插入 Reformat 操作
3. 遵循 CUDA 最佳實踐（memory coalescing、warp efficiency 等）
4. 整合後參考 [[TRT1050-IL-Ch18-PluginsAPIMigration]] 完成 Plugin 注冊

---

## Python API 效能注意事項

- Build Engine 階段的效能瓶頸通常在最佳化本身，API 呼叫開銷可忽略
- 推論時延遲與 C++ API **幾乎相同**
- 輸入 buffer 傳輸建議使用 `pycuda` 或 `cupy`，透過 Python Buffer Protocol 高效存取 numpy array
- 更高效能：使用 `pycuda` 分配 **Page-locked（Pinned）buffer** 存放預處理後的輸入

---

## 相關筆記

- [[TRT1050-PF-Ch04-Optimization]] — 通用最佳化策略（Batching、CUDA Graphs、Fusion）
- [[TRT1050-PF-Ch06-AccuracyBuilder]] — 模型精度提升
- [[TRT1050-IL-Ch18-PluginsAPIMigration]] — Plugin API 完整說明
- [[TRT1050-IL-Ch02-WorkWithDynamicShapes]] — 動態形狀與 Optimization Profile
