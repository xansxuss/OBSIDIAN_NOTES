---
title: TensorRT 10.5.0 API — Ch06 從 TRT 8.x 遷移 trtexec 至 10.x
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/api/tensorrt-8x-to-10x-trtexec.html
author:
published:
created: 2026-11-20
description: trtexec 指令從 TRT 8.x 遷移至 10.x：移除與棄用的旗標、替代方案速查表
categorization: AI_system/tensorRT
tags:
  - TensorRT
  - trtexec
  - 遷移
  - CLI
  - 效能調校
---

## 章節概覽

本章整理 `trtexec` 命令列工具從 TensorRT 8.x 遷移至 10.x 的所有變更：

- `--workspace` / `--minTiming` 遷移範例
- 已移除的旗標（使用會造成錯誤）
- 已棄用的旗標（未來版本將移除）

---

## --workspace 與 --minTiming 遷移

### 指令對比

**Before（TensorRT 8.x）**

```bash
trtexec \
    --onnx=/path/to/model.onnx \
    --saveEngine=/path/to/engine.trt \
    --optShapes=input:$INPUT_SHAPE \
    --workspace=1024 \
    --minTiming=1
```

**After（TensorRT 10.x）**

```bash
trtexec \
    --onnx=/path/to/model.onnx \
    --saveEngine=/path/to/engine.trt \
    --optShapes=input:$INPUT_SHAPE \
    --memPoolSize=workspace:1024
```

### 變更摘要

| 8.x 旗標 | 10.x 替代 |
|---------|----------|
| `--workspace=N` | `--memPoolSize=workspace:N` |
| `--minTiming=N` | 移除，改用 `--avgTiming` |

---

## 移除的 trtexec 旗標

> ⚠️ 以下旗標在 10.x 已完全移除，使用會造成錯誤，需更新腳本。

### Caffe / UFF / 隱式批次（全部移除）

TensorRT 10.x 不再支援 Caffe 輸入、UFF 輸入與隱式批次維度模式，以下旗標全部移除：

| 移除旗標 | 說明 |
|---------|------|
| `--deploy` | Caffe 部署檔案 |
| `--model` | Caffe 模型檔案 |
| `--output` | Caffe 輸出名稱 |
| `--uff` | UFF 模型檔案 |
| `--uffInput` | UFF 輸入名稱 |
| `--uffNHWC` | UFF NHWC 格式 |
| `--batch` | 隱式批次大小 |
| `--maxBatch` | 最大隱式批次 |

### 其他移除旗標

| 移除旗標 | 替代方案 |
|---------|---------|
| `--minTiming` | `--avgTiming` |
| `--workspace=N` | `--memPoolSize=workspace:N` |
| `--explicitPrecision` | 已移除（明確精度支援移除） |
| `--nativeInstanceNorm` | 已移除 |
| `--heuristic` | `--builderOptimizationLevel=<0\|1\|2>` |
| `--buildOnly` | `--skipInference` |
| `--nvtxMode` | `--profilingVerbosity` |
| `--preview=features` | `disableExternalTacticSourcesForCore0805` 或 `fasterDynamicShapes0805` |

---

## 棄用的 trtexec 旗標

> 📌 以下旗標在 10.x 中仍可用，但已棄用，未來版本將移除。

| 棄用旗標 | 替代方案 |
|---------|---------|
| `--sparsity=force` | 先用 `polygraphy surgeon prune` 重寫權重為稀疏模式，再搭配 `--sparsity=enable` |
| `--plugins` | `--staticPlugins` |
| `--preview=profileSharing0806` | 預設已啟用，無效果 |
| `--profilingVerbosity=default` | `--profilingVerbosity=layer_names_only` |
| `--profilingVerbosity=verbose` | `--profilingVerbosity=detailed` |
| `--streams` | `--infStreams` |
| `--weightless` | `--stripWeights` |

---

## 快速遷移檢查清單

遷移現有 trtexec 腳本時，逐一確認：

- [ ] `--workspace=N` → `--memPoolSize=workspace:N`
- [ ] `--minTiming` → 移除或改用 `--avgTiming`
- [ ] `--buildOnly` → `--skipInference`
- [ ] `--nvtxMode` → `--profilingVerbosity`
- [ ] `--heuristic` → `--builderOptimizationLevel=2`
- [ ] `--profilingVerbosity=verbose` → `--profilingVerbosity=detailed`
- [ ] `--streams` → `--infStreams`
- [ ] `--weightless` → `--stripWeights`
- [ ] 移除所有 Caffe/UFF 相關旗標

---

## 相關筆記

- [[TRT1050-AP-Ch03-MigrationGuide]] — 遷移路徑總覽
- [[TRT1050-AP-Ch05-TRT8to10CAPI]] — C++ API 遷移
- [[TRT1050-AP-Ch04-TRT8to10PythonAPI]] — Python API 遷移
- [[TRT1050-PF-Ch07-BuilderPerformance]] — Builder 效能與 Timing 設定
