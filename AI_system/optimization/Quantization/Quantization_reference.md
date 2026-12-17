---
title: 模型量化參考資源
source: https://hackmd.io/riYLcrp1RuKHpVI22oEAXA
author: 
published: 
created: 2026-11-05
description: 神經網路模型量化技術的筆記與資源整理，含 INT8/FP16 量化原理與工具鏈。
categorization: AI_system/optimization/Quantization
tags:
  - 量化
  - Quantization
  - INT8
  - FP16
  - 模型壓縮
  - TensorRT
  - 推論加速
---

## 量化核心概念

**量化（Quantization）** 是把模型權重和/或啟動值從浮點數（FP32）轉換成低比特整數（INT8、INT4）或半精度（FP16），以降低：
- 記憶體佔用
- 頻寬需求
- 推論延遲

### 量化公式（線性均勻量化）

$$x_q = \text{round}\left(\frac{x}{s}\right) + z$$

$$x_{\text{dequant}} = s \cdot (x_q - z)$$

- $s$：scale factor（縮放比例）
- $z$：zero point（零點偏移）

---

## 量化類型比較

| 類型 | 說明 | 精度損失 | 速度提升 |
|---|---|---|---|
| **FP16** | 半精度浮點，大多硬體原生支援 | 極小 | ~2× |
| **INT8 PTQ** | 訓練後量化（Post-Training Quantization），需校準資料集 | 小 | ~3-4× |
| **INT8 QAT** | 量化感知訓練（Quantization-Aware Training），精度最高 | 最小 | ~3-4× |
| **INT4 / GPTQ** | 極低位元量化（主要用於 LLM） | 中 | ~6-8× |

---

## 常用工具

| 工具 | 適用場景 |
|---|---|
| TensorRT | NVIDIA GPU 部署，支援 INT8/FP16 |
| NVIDIA ModelOpt | 量化 + 剪枝統一工具 |
| OpenVINO | Intel 平台 INT8 量化 |
| ONNX Runtime | 跨平台，支援多種量化後端 |
| llama.cpp / GGUF | LLM 量化（GGUF 格式，CPU/GPU 通用） |

---

## 參考資源

- [Model Quantization Note 模型量化筆記（HackMD）](https://hackmd.io/riYLcrp1RuKHpVI22oEAXA)

---

## 相關筆記

- [[optimization/pruning/Pruning_Ultralytics_YOLO_Models_with_NVIDIA_Model_Optimizer|YOLO Pruning with ModelOpt]]
- [[optimization/pruning/神經網路模型壓縮技術—剪枝|神經網路剪枝演算法]]
- [[generate_language_model/LLM_LoRA微調_程式專用模型與NIM部署|LLM LoRA 與 NIM 部署]]
