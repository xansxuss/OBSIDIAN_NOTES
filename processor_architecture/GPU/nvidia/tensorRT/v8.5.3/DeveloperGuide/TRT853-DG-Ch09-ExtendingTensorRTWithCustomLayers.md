---
title: TensorRT 8.5.3 Developer Guide Ch09 - Extending TensorRT with Custom Layers
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/pdf/TensorRT-Developer-Guide.pdf
author: NVIDIA Corporation
published: 2024-04-01
created: 2026-12-12
description: TensorRT 8.5.3 Developer Guide第9章：自訂層（Plugin）實作，含IPluginV2DynamicExt介面、PluginCreator、Registry與ONNX整合。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/DeveloperGuide
tags:
  - TensorRT
  - Plugin
  - 自訂層
  - developer-guide
  - v8-5-3
---

# Ch09 Extending TensorRT with Custom Layers

> 官方 PDF：`TensorRT-Developer-Guide.pdf`（PG-08540-001_v8.5.3）；章號與官方一致。本篇取代舊版非前綴的 `Ch10-Extending-TensorRT-with-Custom-Layers.md`（舊章號有誤）。

相關筆記：[[tensorRT]]、[[TRT853-DG-Ch02-TensorRTCapabilities]]、[[TRT853-DG-Ch05-HowTensorRTWorks]]

## 9.1 Plugin 概覽

- 當 TensorRT 內建層不滿足需求時，可實作 **Plugin（自訂層）**。
- TRT 8.x 推薦使用 `IPluginV2DynamicExt`（支援動態形狀）；舊版 `IPluginV2Ext` 仍可用，但不支援動態形狀。

## 9.2 主要介面

| 介面 | 說明 |
|------|------|
| `IPluginV2DynamicExt` | 動態形狀 plugin（TRT 8.x 推薦） |
| `IPluginV2Ext` | 靜態形狀 plugin（舊版相容） |
| `IPluginCreator` | plugin 工廠，負責建立 plugin 實例與反序列化 |
| `IPluginRegistry` | 全域 plugin 登錄表，以名稱查找 plugin |

## 9.3 實作 Plugin 步驟

### 1. 繼承 `IPluginV2DynamicExt`

```cpp
class MyPlugin : public nvinfer1::IPluginV2DynamicExt {
public:
    // 形狀推導
    nvinfer1::DimsExprs getOutputDimensions(
        int outputIndex, const nvinfer1::DimsExprs* inputs,
        int nbInputs, nvinfer1::IExprBuilder& exprBuilder) noexcept override;

    // 宣告支援的 I/O 格式與精度組合
    bool supportsFormatCombination(
        int pos, const nvinfer1::PluginTensorDesc* inOut,
        int nbInputs, int nbOutputs) noexcept override;

    // 宣告所需 workspace 大小
    size_t getWorkspaceSize(
        const nvinfer1::PluginTensorDesc* inputs, int nbInputs,
        const nvinfer1::PluginTensorDesc* outputs, int nbOutputs) const noexcept override;

    // 執行推論
    int enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                const nvinfer1::PluginTensorDesc* outputDesc,
                const void* const* inputs, void* const* outputs,
                void* workspace, cudaStream_t stream) noexcept override;

    // 序列化（儲存 plugin 參數）
    void serialize(void* buffer) const noexcept override;
    size_t getSerializationSize() const noexcept override;
};
```

### 2. 實作 `IPluginCreator`

```cpp
class MyPluginCreator : public nvinfer1::IPluginCreator {
    const char* getPluginName() const noexcept override { return "MyPlugin"; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    nvinfer1::IPluginV2* createPlugin(
        const char* name, const nvinfer1::PluginFieldCollection* fc) noexcept override;
    nvinfer1::IPluginV2* deserializePlugin(
        const char* name, const void* data, size_t length) noexcept override;
};
```

### 3. 登錄 Plugin

```cpp
// 程式啟動時登錄
REGISTER_TENSORRT_PLUGIN(MyPluginCreator);
// 或手動登錄
auto& registry = *nvinfer1::getPluginRegistry();
registry.registerCreator(creator, "");
```

## 9.4 ONNX 整合

- ONNX 模型中的 custom op 需對應到 TRT plugin；ONNX parser 以 `op_type` 名稱比對 plugin 名稱。
- 建議在 ONNX custom op 的 `domain` 欄位標示 plugin namespace，避免與其他 plugin 名稱衝突。

## 9.5 Plugin 注意事項

| 注意事項 | 說明 |
|---------|------|
| Workspace 記憶體 | 透過 `getWorkspaceSize()` 宣告所需暫存空間，由 TensorRT 統一配置 |
| FP16 / INT8 支援 | 需在 `supportsFormatCombination()` 中明確宣告支援的格式組合 |
| 執行緒安全 | `enqueue()` 可能被多個 context 並行呼叫，需注意共享狀態的保護 |
| 序列化 | plugin 參數必須完整序列化，才能從 engine 正確恢復 |
| cuDNN/cuBLAS handle | 若 plugin 需要，透過 `IPluginV2Ext::attachToContext()` 取得（需對應 tactic source 設定） |

## 9.6 Python Plugin

```python
import tensorrt as trt

class MyPlugin(trt.IPluginV2DynamicExt):
    def get_output_dimensions(self, output_index, inputs, expr_builder):
        return inputs[0]   # 輸出形狀同輸入

    def enqueue(self, input_desc, output_desc, inputs, outputs, workspace, stream):
        # 自訂 CUDA 核心呼叫，通常透過 PyCUDA 或 ctypes 包裝的 C++/CUDA 函式庫
        return 0
```

## 相關筆記

- [[TRT853-DG-Ch08-WorkingWithDynamicShapes]]
- [[TRT853-DG-Ch10-WorkingWithLoops]]
