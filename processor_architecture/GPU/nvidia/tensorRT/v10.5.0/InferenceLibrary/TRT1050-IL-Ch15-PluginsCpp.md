---
title: TensorRT 10.5.0 – Adding Custom Layers Using the C++ API
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/plugins-cpp.html
author: 
published: 
created: 2026-11-20
description: TensorRT C++ Plugin 實作指南：IPluginV3 三大能力介面（Core/Build/Runtime）、Plugin Creator 注冊流程、動態形狀 Plugin 範例與資料相依輸出形狀處理。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - plugin
  - custom-layer
  - IPluginV3
  - CPP
  - dynamic-shapes
  - nvidia
---

# Adding Custom Layers Using the C++ API

## Plugin 實作四步驟

1. 實作 Plugin 類別（繼承 `IPluginV3`）
2. 實作 Plugin Creator 類別（繼承 `IPluginCreatorV3One`）
3. 向 Plugin Registry 注冊 Creator
4. 將 Plugin 加入 TensorRT 網路

---

## IPluginV3：三大能力介面

`IPluginV3` 是三種能力介面的包裝，各負責不同生命週期階段：

| 能力介面 | 說明 |
|---------|------|
| `IPluginV3OneCore` | 核心屬性，Build 與 Runtime 階段共用 |
| `IPluginV3OneBuild` | Build 階段所需屬性（輸出數、形狀、型別、格式支援） |
| `IPluginV3OneRuntime` | 執行階段（Auto-tuning 與 Inference）所需屬性 |
| `IPluginV3OneBuildV2` | Build 能力的超集，額外支援 I/O aliasing |

**多重繼承實作範例（PadPlugin）：**
```cpp
class PadPlugin : public IPluginV3,
                  public IPluginV3OneCore,
                  public IPluginV3OneBuild,
                  public IPluginV3OneRuntime
{
    // ... 覆寫繼承的虛擬方法
};

// getCapabilityInterface：消除編譯器的型別歧義
IPluginCapability* PadPlugin::getCapabilityInterface(PluginCapabilityType type) noexcept override {
    try {
        if (type == PluginCapabilityType::kBUILD)
            return static_cast<IPluginV3OneBuild*>(this);
        if (type == PluginCapabilityType::kRUNTIME)
            return static_cast<IPluginV3OneRuntime*>(this);
        return static_cast<IPluginV3OneCore*>(this);
    } catch(...) { /* log error */ }
    return nullptr;
}
```

### 關鍵方法實作（以 PadPlugin 為例）

```cpp
// 輸出數量
int32_t getNbOutputs() const noexcept override { return 1; }

// 輸出資料型別（與輸入相同）
int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs,
    DataType const* inputTypes, int32_t nbInputs) const noexcept override {
    outputTypes[0] = inputTypes[0];
    return 0;
}

// 輸出形狀：用 IExprBuilder 定義符號運算式
int32_t getOutputShapes(DimsExprs const* inputs, int32_t nbInputs,
    DimsExprs const* shapeInputs, int32_t nbShapeInputs,
    DimsExprs* outputs, int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept {
    outputs[0].nbDims = 4;
    outputs[0].d[0] = inputs[0].d[0]; // B
    outputs[0].d[1] = inputs[0].d[1]; // C
    outputs[0].d[2] = exprBuilder.constant(32);  // 固定 32
    outputs[0].d[3] = exprBuilder.constant(32);  // 固定 32
    return 0;
}

// 格式支援（此例只支援 kLINEAR + kFLOAT）
bool supportsFormatCombination(int32_t pos,
    DynamicPluginTensorDesc const* inOut,
    int32_t nbInputs, int32_t nbOutputs) noexcept override {
    return inOut[pos].desc.format == PluginFormat::kLINEAR
        && inOut[pos].desc.type == DataType::kFLOAT;
}

// configurePlugin：Auto-tuning 前的設定（無需操作則直接 return 0）
int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
    DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override { return 0; }

// onShapeChange：每次 enqueue 前通知實際形狀（無需操作則直接 return 0）
int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs,
    PluginTensorDesc const* out, int32_t nbOutputs) noexcept override { return 0; }

// enqueue：實際執行 CUDA kernel
int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
    void const* const* inputs, void* const* outputs,
    void* workspace, cudaStream_t stream) noexcept override {
    // 填充輸出並返回狀態碼
}
```

> `configurePlugin` vs `onShapeChange`：
> - `configurePlugin`：Auto-tuning 準備前呼叫，DynamicPluginTensorDesc 含 min/max/opt 範圍
> - `onShapeChange`：每次 `enqueue` 前呼叫，傳遞即將執行的實際形狀

---

## Plugin Creator 實作

```cpp
// IPluginCreatorV3One 是 IPluginV3 的 Factory 類別
IPluginV3* createPlugin(AsciiChar const* name,
    PluginFieldCollection const* fc, TensorRTPhase phase);
```

- **Build Phase**：返回的 IPluginV3 物件必須同時具備 Build + Runtime 能力
- **Runtime Phase**：只需 Runtime 能力（Build 能力會被忽略）

---

## 注冊 Plugin Creator

**方式一：靜態注冊**（固定使用預設命名空間 `""`）
```cpp
REGISTER_TENSORRT_PLUGIN(MyPluginCreator);
```

**方式二：動態注冊**（推薦，可自訂命名空間避免命名衝突）
```cpp
// 在類似 initLibNvInferPlugins 的進入點中
getPluginRegistry()->registerCreator(myCreator, "my_namespace");
```

**序列化機制：** Engine 儲存 plugin 名稱、版本、命名空間，以及 `getFieldsToSerialize()` 返回的欄位。反序列化時從 Registry 查找對應 Creator 並呼叫 `createPlugin()`。

> ⚠️ 只序列化執行期需要的 Plugin 參數，建構期參數可省略。

---

## 將 Plugin 加入網路

```cpp
// 1. 從 Registry 查找 Creator
auto creator = static_cast<IPluginCreatorV3One*>(
    getPluginRegistry()->getCreator(pluginName, pluginVersion, pluginNamespace));

// 2. 填充參數
PluginFieldCollection const* pluginFC = creator->getFieldNames();
PluginFieldCollection* pluginData = parseAndFillFields(pluginFC, layerFields);

// 3. 建立 Plugin 物件（Build Phase）
IPluginV3* pluginObj = creator->createPlugin(layerName, pluginData, TensorRTPhase::kBUILD);

// 4. 加入網路
auto layer = network.addPluginV3(inputs.data(), inputs.size(),
    shapeInputs.data(), shapeInputs.size(), pluginObj);

// 5. 完成後釋放（Engine 會管理自己複製的版本）
delete pluginObj;
```

---

## 資料相依輸出形狀（Data-Dependent Shapes, DDS）

TRT 10.0 新功能（V2 Plugin 不支援）：
- **DDS**：輸出形狀依賴輸入 tensor 的值（如 `INonZeroLayer`）
- **Shape Input-Dependent Shapes**：輸出形狀依賴額外的 shape input tensor

在 `getOutputShapes()` 中使用 `IExprBuilder::declareSizeTensor()` 指定資料相依維度，並搭配 `IOutputAllocator` 動態分配輸出記憶體。

---

## 安全用途注意事項

Automotive Safety 用戶需使用：
- `getSafePluginRegistry()`（取代 `getPluginRegistry()`）
- `REGISTER_SAFE_TENSORRT_PLUGIN`（取代 `REGISTER_TENSORRT_PLUGIN`）

---

## 相關參考

- [[TRT1050-IL-Ch16-PluginsPython]] — Python API Plugin 實作
- [[TRT1050-IL-Ch17-PluginsAdvanced]] — Plugin 進階主題（共享資源、Shared Library）
- [[TRT1050-IL-Ch14-DynamicShapesAdvanced]] — Shape Tensor 分類規則
