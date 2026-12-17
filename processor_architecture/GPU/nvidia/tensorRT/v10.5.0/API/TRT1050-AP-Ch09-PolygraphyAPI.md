---
title: TensorRT 10.5.0 API — Ch09 Polygraphy API
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/api/polygraphy-api.html
author:
published:
created: 2026-11-20
description: Polygraphy API 入口：用於執行與偵錯深度學習模型的工具套件，支援多框架比較與精度驗證
categorization: AI_system/tensorRT
tags:
  - TensorRT
  - Polygraphy
  - 偵錯
  - 精度驗證
  - Python
---

## 章節概覽

Polygraphy 是協助在各框架中執行與偵錯深度學習模型的工具套件，主要用於：

- 跨框架精度比較（TensorRT vs ONNX Runtime vs PyTorch）
- 模型精度問題定位與診斷
- 效能基準測試
- 搭配 ONNX GraphSurgeon 修改模型後驗證

> 📌 **注意**：本頁為索引頁，詳細 API 文件請參閱外部資源。

---

## 官方資源

| 資源 | 連結 | 說明 |
|------|------|------|
| API 介面文件 | [Interface — Polygraphy API](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/api/polygraphy-api.html) | 官方 API 參考 |
| GitHub 原始碼 | [TensorRT > tools > Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/polygraphy) | 原始碼、CLI 工具、範例 |

---

## 核心功能概覽

### 安裝

```bash
pip install polygraphy --index-url https://pypi.ngc.nvidia.com
# 或
pip install /path/to/tensorrt/python/polygraphy-*.whl
```

### 主要使用場景

#### 1. 精度比較（TensorRT vs ONNX Runtime）

```bash
polygraphy run model.onnx \
    --trt \
    --onnxrt \
    --atol 1e-3 --rtol 1e-3
```

#### 2. 定位精度問題層（二分法搜尋）

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --check polygraphy run polygraphy_debug.engine --trt
```

#### 3. 模型剪枝（配合稀疏化）

```bash
polygraphy surgeon prune model.onnx \
    -o model_pruned.onnx
```

#### 4. 模型資訊查詢

```bash
polygraphy inspect model model.onnx
polygraphy inspect model engine.trt --mode=full
```

### Python API 使用範例

```python
from polygraphy.backend.trt import TrtRunner, engine_from_network
from polygraphy.backend.onnxrt import OnnxrtRunner
from polygraphy.comparator import Comparator

# 建立兩個後端進行比較
runners = [
    TrtRunner(engine_from_network(...)),
    OnnxrtRunner("model.onnx"),
]

# 執行比較
results = Comparator.run(runners)
Comparator.compare_accuracy(results)
```

---

## 常用 Polygraphy CLI 指令速查

| 指令 | 說明 |
|------|------|
| `polygraphy run` | 執行模型並比較輸出 |
| `polygraphy convert` | 轉換模型格式 |
| `polygraphy inspect` | 查看模型/引擎資訊 |
| `polygraphy surgeon` | 修改 ONNX 圖（prune/sanitize） |
| `polygraphy debug` | 偵錯精度或穩定性問題 |
| `polygraphy template` | 產生程式碼範本 |

---

## 相關筆記

- [[TRT1050-AP-Ch08-ONNXGraphSurgeonAPI]] — 搭配使用的 ONNX 圖修改工具
- [[TRT1050-PF-Ch06-AccuracyBuilder]] — 精度與 Builder 問題診斷（含 Polygraphy 指令）
- [[TRT1050-AP-Ch03-MigrationGuide]] — 遷移路徑總覽
