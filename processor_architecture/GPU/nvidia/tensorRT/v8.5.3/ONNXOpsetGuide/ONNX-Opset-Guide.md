---
title: TensorRT 8.5.3 ONNX Opset Guide
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/onnx-graphsurgeon/docs/index.html
author: NVIDIA
published: 2022-12-01
created: 2026-11-20
description: TRT 8.5.3 ONNX Opset 支援指南：TRT 8.5 支援的 ONNX 算子版本、限制與 ONNX GraphSurgeon 工具說明。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3
tags:
  - TensorRT
  - ONNX
  - Opset
  - GraphSurgeon
  - v8.5.3
---

# TensorRT 8.5.3 ONNX Opset Guide

## Opset 版本概覽

| 項目 | 版本 |
|------|------|
| TRT 8.5 Parser 測試 Opset | **16**（ONNX 1.12.0） |
| TRT 8.5 支援算子 Opset | 最高 **17** |
| 建議匯出 Opset | 11–16 |

## 重要算子支援狀態

### 完整支援（opset 11+）

| 算子 | 最低 Opset |
|------|-----------|
| Conv | 1 |
| Relu / Sigmoid / Tanh | 1 |
| BatchNormalization | 9 |
| MaxPool | 1 |
| AveragePool | 1 |
| Gemm / MatMul | 1 |
| Reshape | 5 |
| Transpose | 1 |
| Gather / GatherND | 1 / 12 |
| Flatten | 1 |
| Softmax | 1 |
| Add / Sub / Mul / Div | 1 |
| Concat | 1 |
| Resize（Bilinear/Nearest） | 11 |
| NonMaxSuppression | 11 |
| ScatterElements | 11 |
| Pad | 2 |
| Slice | 10 |
| Squeeze / Unsqueeze | 1 / 13 |
| Cast | 1 |
| Clip | 1 |
| Expand | 8 |
| Tile | 6 |
| TopK | 10 |
| ArgMax / ArgMin | 1 |
| ReduceMax / ReduceMin / ReduceMean | 1 |

### 部分支援或有限制

| 算子 | 限制說明 |
|------|---------|
| LSTM / GRU / RNN | 有方向、隱藏層大小限制 |
| ConvInteger | INT8 量化整合使用 |
| QLinearConv | QAT 使用，需正確 Q/DQ 節點 |
| Einsum | 僅支援部分 equation 格式 |
| Loop | 有迴圈次數限制 |
| If | 條件支線有限制 |

### 不支援（需 Plugin 或替換）

| 算子 | 建議處理方式 |
|------|-----------|
| DeformableConv | 使用自訂 Plugin |
| SparseMatMul | 不支援稀疏矩陣算子 |
| StringNormalizer | 字串處理不支援 |
| TfIdfVectorizer | 不支援 |

## 匯出建議

```python
# PyTorch 匯出 ONNX（建議 opset=16 或更低）
torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    opset_version=16,          # TRT 8.5 測試版本
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}}  # 動態 batch
)
```

## ONNX GraphSurgeon

GraphSurgeon 是 NVIDIA 提供的 ONNX 圖形編輯工具，可用於：

- 刪除不需要的節點
- 替換不支援的算子為 Custom Plugin 節點
- 折疊常數（Constant Folding）
- 插入 Q/DQ 節點（QAT 使用）

```bash
pip install onnx_graphsurgeon
```

```python
import onnx_graphsurgeon as gs
import onnx

graph = gs.import_onnx(onnx.load("model.onnx"))

# 折疊常數
graph.fold_constants()
graph.cleanup()

onnx.save(gs.export_onnx(graph), "model_cleaned.onnx")
```

## Polygraphy ONNX 工具

```bash
# 以 Surgeon 自動清理並優化 ONNX 模型
polygraphy surgeon sanitize model.onnx \
    --fold-constants \
    --output model_sanitized.onnx

# 確認 TRT 是否可解析
polygraphy inspect model --show layers --model-type onnx
```

## 相關筆記

- [[TensorRT 8.5.3 Developer Guide Ch13 - Appendix]]
- [[TensorRT 8.5.3 Support Matrix]]
- [[TensorRT 8.5.3 Developer Guide Ch10 - Extending TensorRT with Custom Layers]]
