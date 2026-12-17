---
title: TensorRT 10.5.0 API — Ch08 ONNX GraphSurgeon API
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/api/onnx-graphsurgeon-api.html
author:
published:
created: 2026-11-20
description: ONNX GraphSurgeon API 入口：用於建立與修改 ONNX 模型的工具，詳細 API 文件位於 GitHub
categorization: AI_system/tensorRT
tags:
  - TensorRT
  - ONNX
  - GraphSurgeon
  - 模型編輯
  - Python
---

## 章節概覽

ONNX GraphSurgeon 提供便利的方式來建立與修改 ONNX 模型，常用於：

- 修改模型圖結構（新增、刪除、替換節點）
- 插入自訂算子（Custom Op）
- 折疊常數節點（Constant Folding）
- 清理未連接的節點與 tensor

> 📌 **注意**：本頁為索引頁，詳細 API 文件請參閱外部資源。

---

## 官方資源

| 資源 | 連結 | 說明 |
|------|------|------|
| API 介面文件 | [Interface — ONNX GraphSurgeon API](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/api/onnx-graphsurgeon-api.html) | 官方 API 參考 |
| GitHub 原始碼 | [TensorRT > tools > onnx-graphsurgeon](https://github.com/NVIDIA/TensorRT/tree/main/tools/onnx-graphsurgeon) | 原始碼、範例、說明 |

---

## 核心功能概覽

### 安裝

```bash
pip install onnx-graphsurgeon --index-url https://pypi.ngc.nvidia.com
# 或從 TensorRT 套件目錄安裝
pip install /path/to/tensorrt/python/onnx_graphsurgeon-*.whl
```

### 基本使用流程

```python
import onnx
import onnx_graphsurgeon as gs

# 載入 ONNX 模型
graph = gs.import_onnx(onnx.load("model.onnx"))

# 修改圖結構...
# （刪除節點、折疊常數、插入自訂算子等）

# 清理並儲存
graph.cleanup()
onnx.save(gs.export_onnx(graph), "modified_model.onnx")
```

### 主要類別

| 類別 | 說明 |
|------|------|
| `gs.Graph` | ONNX 圖物件，包含所有節點與 tensor |
| `gs.Node` | 圖中的算子節點 |
| `gs.Variable` | 動態 tensor（輸入/中間/輸出） |
| `gs.Constant` | 靜態常數 tensor（權重等） |

---

## 相關筆記

- [[TRT1050-AP-Ch09-PolygraphyAPI]] — Polygraphy 偵錯工具 API
- [[TRT1050-AP-Ch03-MigrationGuide]] — 遷移路徑總覽
- [[TRT1050-PF-Ch06-AccuracyBuilder]] — 精度問題診斷（搭配 Polygraphy 使用）
