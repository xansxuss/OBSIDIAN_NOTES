---
title: TensorRT 8.5.3 Developer Guide Ch07 - Working with INT8
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/pdf/TensorRT-Developer-Guide.pdf
author: NVIDIA Corporation
published: 2024-04-01
created: 2026-12-12
description: TensorRT 8.5.3 Developer Guide第7章：INT8量化推論，含PTQ校正流程、校正器類型、Calibration Cache、QAT與動態範圍手動設定。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/DeveloperGuide
tags:
  - TensorRT
  - INT8
  - 量化
  - developer-guide
  - v8-5-3
---

# Ch07 Working with INT8

> 官方 PDF：`TensorRT-Developer-Guide.pdf`（PG-08540-001_v8.5.3）；章號與官方一致。本篇取代舊版非前綴的 `Ch8-Working-with-INT8.md`（舊章號有誤）。

相關筆記：[[tensorRT]]、[[TRT853-DG-Ch08-WorkingWithDynamicShapes]]、[[TRT853-DG-Ch02-TensorRTCapabilities]]

## 7.1 INT8 量化概覽

- INT8 推論可在 Compute Capability 6.1（Pascal）以上 GPU 使用，相較 FP16 可再提升約 1.5~2× 吞吐量。
- 兩種量化方式：
  - **PTQ（Post Training Quantization）**：訓練後量化，需代表性校正資料。
  - **QAT（Quantization-Aware Training）**：訓練時插入模擬量化節點（Q/DQ），精度通常較佳。
- 兩種模式：**隱式量化（implicit）**——tensor 視為量化整數並附帶 scale；**顯式量化（explicit）**——由 ONNX 中明確的 Q/DQ layer 定義，TRT 8.x 起建議新模型用顯式量化（QAT 流程）。

## 7.2 PTQ 校正流程

```text
FP32 Engine → 餵入代表性資料 → 收集 Activation 統計 → 決定 Scale → INT8 Engine
```

### 校正步驟（C++）

```cpp
// 1. 實作 IInt8Calibrator 介面
class MyCalibrator : public nvinfer1::IInt8EntropyCalibrator2 {
    int getBatchSize() const noexcept override { return BATCH_SIZE; }
    bool getBatch(void* bindings[], const char* names[], int nbBindings) noexcept override;
    const void* readCalibrationCache(size_t& length) noexcept override;
    void writeCalibrationCache(const void* cache, size_t length) noexcept override;
};

// 2. 注入 BuilderConfig
auto calibrator = std::make_unique<MyCalibrator>();
config->setInt8Calibrator(calibrator.get());
config->setFlag(nvinfer1::BuilderFlag::kINT8);
```

### 校正步驟（Python）

```python
class MyCalibrator(trt.IInt8EntropyCalibrator2):
    def get_batch_size(self):
        return BATCH_SIZE
    def get_batch(self, names):
        ...   # 回傳校正資料的 GPU 指標列表
    def read_calibration_cache(self):
        ...   # 若存在快取則回傳
    def write_calibration_cache(self, cache):
        ...   # 寫入快取檔案

config.set_flag(trt.BuilderFlag.INT8)
config.int8_calibrator = MyCalibrator()
```

## 7.3 校正器類型比較

| 校正器類型 | 適用場景 | 說明 |
|-----------|---------|------|
| `IInt8EntropyCalibrator2` | 一般 CNN | 以資訊熵最小化決定 scale，建議首選；也是 DLA 推論必用的校正器 |
| `IInt8MinMaxCalibrator` | NLP / Transformer | 以最大最小值決定 scale，適合分佈不均情形 |
| `IInt8EntropyCalibrator` | 舊版相容 | 已被 V2 取代 |
| `IInt8LegacyCalibrator` | 舊版相容 | 需手動設定分位數，不建議使用 |

## 7.4 Calibration Cache（校正快取）

- 校正過程耗時，結果可序列化為快取檔案；相同模型再次建立 engine 時直接載入快取，跳過校正步驟。
- 快取只與模型結構相關，與 GPU 型號無關（但不同 GPU 架構建議重新校正以取得最佳結果）。

```bash
trtexec --onnx=model.onnx --int8 \
        --calib=calibration.cache \
        --saveEngine=model_int8.engine
```

## 7.5 QAT（量化感知訓練）與顯式量化

- 在訓練圖中插入 Q/DQ（Quantize/Dequantize）節點；TRT 解析後以顯式量化模式建立 engine。
- ONNX 匯出時需保留 Q/DQ 節點（`opset >= 10`）。
- `[DQ, DQ] -> Node -> Q` 這類序列會在 build 時被融合為量化節點（Q/DQ fusion），詳見 [[TRT853-DG-Ch13-PerformanceBestPractices]]。

## 7.6 動態範圍手動設定

```python
# 直接對 tensor 設定 scale（不使用 calibrator）
network.get_input(0).set_dynamic_range(-8.0, 8.0)
layer.get_output(0).set_dynamic_range(-4.0, 4.0)
```

## 7.7 注意事項

- INT8 不支援部分層（如 `Gather` 若輸入為非整數 index）。
- 建議至少 100~500 筆代表性資料以獲得可靠的 scale；資料分布應涵蓋實際推論時的輸入範圍。
- DLA + INT8：僅能使用 `IInt8EntropyCalibrator2` 做校正（見 [[TRT853-DG-Ch12-WorkingWithDLA]]）。

## 相關筆記

- [[TRT853-DG-Ch06-AdvancedTopics]]
- [[TRT853-DG-Ch08-WorkingWithDynamicShapes]]
- [[TRT853-DG-Ch12-WorkingWithDLA]]
