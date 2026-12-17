---
title: TensorRT 10.5.0 Developer Guide Ch10 - Extending TensorRT with Custom Layers
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#extending
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Developer Guide 第 10 章：以 IPluginV3 實作自訂 plugin（C++ 與 Python）、timing cache、資源共用、V2 遷移與共享函式庫。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/DeveloperGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - developer-guide
---

# 10. Extending TensorRT with Custom Layers

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#extending>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Developer-Guide.pdf` 未能取得（官方站已移除舊版，Wayback 無完整存檔），故此資料夾無 PDF。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]、[[TensorRT_reference]]

## 本章重點

當 TensorRT 內建 layer 無法滿足模型需求時，可實作**自訂 layer（通常稱為 plugin）**擴充 TensorRT。TensorRT 也提供可載入的標準 plugin（開源 plugin 清單見 GitHub：TensorRT plugins）。

- 要使用標準 plugin，須載入 `libnvinfer_plugin.so`（Windows 為 `nvinfer_plugin.dll`），並在程式中呼叫 `initLibNvInferPlugins` 註冊所有 plugin；詳見 `NvInferPlugin.h`。
- 內建 plugin 不夠用時，可自行撰寫。TensorRT 10.0 起，**唯一建議的 plugin 介面是 `IPluginV3`**，其餘已棄用（遷移見 10.7）。

## 10.1 使用 C++ API 新增自訂 layer

要讓 TensorRT 正確辨識 plugin，需四個步驟：

1. 從 TensorRT 的 plugin 基底類別實作 plugin 類別（目前只建議 `IPluginV3`）。
2. 繼承 plugin creator 基底類別，實作與 plugin 綁定的 creator 類別（目前只建議 `IPluginCreatorV3One`）。
3. 把 plugin creator 的實例註冊到 TensorRT 的 plugin registry。
4. 把 plugin 實例加入 TensorRT network：直接用 network API，或用 ONNX parser 載入 ONNX 模型。

### 10.1.1 實作 Plugin 類別

`IPluginV3` 是一組**能力介面（capability interfaces）**的包裝，定義三種能力：

| 能力 | 說明 | 基底類別 |
|------|------|----------|
| Core | plugin 生命週期中建構期與執行期共通的屬性與行為 | `IPluginV3OneCore` |
| Build | plugin 對 TensorRT builder 必須具備的屬性與行為 | `IPluginV3OneBuild`（需要 I/O aliasing 時用超集的 `IPluginV3OneBuildV2`） |
| Runtime | plugin 要能被執行（建構期 auto-tuning 或執行期推論）所需的屬性與行為 | `IPluginV3OneRuntime` |

### 10.1.2 實作 Plugin Creator 類別

- plugin 要先註冊到 `PluginRegistry` 才能用於 network。註冊的不是 plugin 本身，而是 plugin 的**工廠類別（factory）**實例，它衍生自 `IPluginCreatorInterface` 的子類別；creator 也提供 plugin 的名稱、版本與欄位參數。
- `IPluginCreatorV3One` 是 `IPluginV3` 的工廠，`createPlugin()` 回傳 `IPluginV3` 物件：

```cpp
IPluginV3* createPlugin(AsciiChar const *name, PluginFieldCollection const *fc, TensorRTPhase phase)
```

```python
create_plugin(self: trt.IPluginCreatorV3, name: str, field_collection: trt.PluginFieldCollection, phase: trt.TensorRTPhase) -> trt.IPluginV3
```

- `createPlugin()` 在建構期或執行期都可能被呼叫，由 `phase`（`TensorRTPhase`）告知：兩個階段回傳的物件都必須有有效的 core 能力；建構期還必須同時有 build 與 runtime 能力；執行期必須有 runtime 能力（build 能力不需要，會被忽略）。

### 10.1.3 向 Plugin Registry 註冊 Creator

兩種方式：

- 巨集 `REGISTER_TENSORRT_PLUGIN`：靜態註冊，一律註冊在預設 namespace（`""`）。
- 動態註冊：建立類似 `initLibNvInferPlugins` 的進入點，對 plugin registry 呼叫 `registerCreator`。**較建議**，因為可註冊在獨立的 namespace，避免不同 plugin 函式庫在建構期的名稱衝突。

序列化時，engine 內部會儲存每個 plugin 的名稱、版本與 namespace（若有），以及 `IPluginV3OneRuntime::getFieldsToSerialize()` 回傳的 `PluginFieldCollection` 中的欄位；反序列化時，TensorRT 以相同名稱、版本、namespace 在 registry 中找到 creator，並以序列化時的 `PluginFieldCollection` 呼叫 `IPluginCreatorV3One::createPlugin()`。

### 10.1.4 把 Plugin 實例加入 Network

用 `addPluginV3()` 建立一個含給定 plugin 的 network layer：

```cpp
// 在 registry 中查找 plugin，轉型成 IPluginCreatorInterface 的適當子類別
auto creator = static_cast<IPluginCreatorV3One*>(
    getPluginRegistry()->getCreator(pluginName, pluginVersion, pluginNamespace));
PluginFieldCollection const* pluginFC = creator->getFieldNames();
// 填入 plugin layer 的欄位參數
// PluginFieldCollection *pluginData = parseAndFillFields(pluginFC, layerFields);
// 以 layerName 與 plugin metadata 建立 plugin 物件，供 TensorRT builder 使用
IPluginV3 *pluginObj = creator->createPlugin(layerName, pluginData, TensorRTPhase::kBUILD);
// 把 plugin 加入 network
auto layer = network.addPluginV3(inputs.data(), int(inputs.size()),
                                 shapeInputs.data(), int(shapeInputs.size()), pluginObj);
// …（建構 network 其餘部分並序列化 engine）
delete pluginObj;   // 釋放 plugin 物件，避免記憶體洩漏
// …（釋放配置的 pluginData）
```

- `createPlugin` 會在 heap 上建立新物件並回傳指標，務必自行 `delete`；engine 被刪除時，會銷毀建構期間建立的 plugin 複本，而你建立的物件在加入 network 後要自己確保釋放。
- 不要序列化所有 plugin 參數，只序列化執行期正確運作所需的；建構期參數可省略。
- 車用安全（automotive safety）使用者必須改用 `getSafePluginRegistry()` 與巨集 `REGISTER_SAFE_TENSORRT_PLUGIN`。

### 10.1.5 範例：C++ 新增支援動態形狀的自訂 layer

情境：需要一個類 padding 運算，把輸入 batch 中每張影像 reshape 成 32×32；輸入 X 形狀 `(B,C,H,W)`，輸出 Y 形狀 `(B,C,32,32)`。以 `IPluginV3` 實作 `PadPlugin`。因 `IPluginV3` 要有多個能力，可用組合或多重繼承；多數情況（建構與執行能力放在同一個類別可接受時）多重繼承較簡單：

```cpp
class PadPlugin : public IPluginV3, public IPluginV3OneCore,
                  public IPluginV3OneBuild, public IPluginV3OneRuntime
{
    // ...覆寫繼承來的虛擬函式
};
```

`getCapabilityInterface` 必須回傳各能力介面的指標；對每個 `PluginCapabilityType`，要透過對應的能力介面轉型以消除編譯器的歧義：

```cpp
IPluginCapability* PadPlugin::getCapabilityInterface(PluginCapabilityType type) noexcept override
{
    TRY
    {
        if (type == PluginCapabilityType::kBUILD)
            return static_cast<IPluginV3OneBuild*>(this);
        if (type == PluginCapabilityType::kRUNTIME)
            return static_cast<IPluginV3OneRuntime*>(this);
        ASSERT(type == PluginCapabilityType::kCORE);
        return static_cast<IPluginV3OneCore*>(this);
    }
    CATCH
    {
        // 記錄錯誤
    }
    return nullptr;
}
```

本例重要的方法：`INetworkDefinition::addPluginV3`、`getNbOutputs`、`getOutputDataTypes`、`getOutputShapes`、`supportsFormatCombination`、`configurePlugin`、`IPluginV3OneRuntime::onShapeChange`、`enqueue`。

```cpp
// 加入 network
std::vector<ITensor*> inputs{X};
auto pluginLayer = network->addPluginV3(inputs.data(), inputs.size(), nullptr, 0, *plugin);

// 單一輸出
int32_t PadPlugin::getNbOutputs() const noexcept override { return 1; }

// 輸出資料型別與輸入相同
int32_t PadPlugin::getOutputDataTypes(
        DataType* outputTypes, int32_t nbOutputs, DataType const* inputTypes, int32_t nbInputs) const noexcept override
{
    outputTypes[0] = inputTypes[0];
    return 0;
}
```

- `getOutputShapes` 回傳以輸入維度表示的**符號表達式（symbolic expressions）**（資料相依的輸出形狀例外，見 10.1.6）。本例前兩維等於輸入前兩維，後兩維是常數 32：

```cpp
int32_t PadPlugin::getOutputShapes(DimsExprs const* inputs, int32_t nbInputs,
        DimsExprs const* shapeInputs, int32_t nbShapeInputs,
        DimsExprs* outputs, int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept
{
    outputs[0].nbDims = 4;
    outputs[0].d[0] = inputs[0].d[0];            // 前兩維等於輸入前兩維
    outputs[0].d[1] = inputs[0].d[1];
    outputs[0].d[2] = exprBuilder.constant(32);  // 後兩維為常數 32
    outputs[0].d[3] = exprBuilder.constant(32);
    return 0;
}
```

- `supportsFormatCombination`：TensorRT 以它詢問 plugin 是否接受某位置 `pos` 的「連線（connection）」的型別與格式組合（同時給定索引較小的連線的格式 / 型別）。介面把輸入與輸出統一編號為連線：第一個輸入是 0，其餘輸入依序，接著是輸出。本例輸入是連線 0、輸出是連線 1，為簡化只支援 linear 格式與 FP32：

```cpp
bool PadPlugin::supportsFormatCombination(
        int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
{
    assert(0 <= pos && pos < 2);
    return inOut[pos].desc.format == PluginFormat::kLINEAR && inOut[pos].desc.type == DataType::kFLOAT;
}
```

- TensorRT 在 `enqueue()` 前（建構期 auto-tuning 與執行期都會）呼叫兩個方法讓 plugin 做設定選擇：
  - `IPluginV3OneBuild::configurePlugin`：plugin 準備 profiling（auto-tuning）但尚未針對特定輸入大小時呼叫；`DynamicPluginTensorDesc` 的 `min`、`max`、`opt` 對應 tensor 形狀的界限與 auto-tuning 的形狀；`desc.dims` 是建立 network 時指定的維度，動態維度為萬用字元（-1）。
  - `IPluginV3OneRuntime::onShapeChange`：建構期與執行期在 `enqueue()` 之前呼叫，告知接下來 `enqueue()` 的輸入與輸出形狀；經 `getOutputShapes()` 指定為資料相依的維度，輸出的 `PluginTensorDesc` 內會是萬用字元（-1）。
- 本例兩者都不需要做事，直接回傳 0：

```cpp
int32_t PadPlugin::configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
        DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override { return 0; }

int32_t PadPlugin::onShapeChange(PluginTensorDesc const* in, int32_t nbInputs,
        PluginTensorDesc const* out, int32_t nbOutputs) noexcept override { return 0; }
```

- 最後由 `enqueue` 實際做事。因形狀是動態的，`enqueue` 會收到描述每個輸入 / 輸出維度、型別與格式的 `PluginTensorDesc`：

```cpp
int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
        void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept override
{
    // 填入輸出並回傳狀態碼
}
```

### 10.1.6 範例：資料相依與 shape input 相依的形狀

- **資料相依形狀（Data-Dependent Shapes, DDS）**：plugin 輸出的形狀取決於輸入 tensor 的**值**。
- **Shape inputs**：plugin 可接受 shape tensor 與 device tensor 輸入；這些輸入只作為 `IPluginV3OneBuild::getOutputShapes()` 的參數對 plugin 可見，唯一用途是協助計算輸出形狀。
- 這兩者是 V2 plugin 沒有的新功能。

例：`BarPlugin` 有一個 device 輸入 X、一個 shape 輸入 S、一個輸出 Y：Y 的第 1 維取決於 S 的值；第 2 維是靜態；第 3 維取決於 X 的形狀；第 4 維取決於資料（data-dependent）。同樣採多重繼承。

```cpp
// device tensor 輸入之後，addPluginV3 再多兩個參數指定 shape tensor 輸入
std::vector<ITensor*> inputs{X};
std::vector<ITensor*> shapeInputs{S};
auto pluginLayer = network->addPluginV3(inputs.data(), inputs.size(),
                                        shapeInputs.data(), shapeInputs.size(), *plugin);
```

- TensorRT ONNX parser 內建把 shape input 傳給 `IPluginV3` plugin 所支援的自訂運算子的功能：以節點屬性 `tensorrt_plugin_shape_input_indices`（整數列表）標示哪些輸入索引要當作 shape input；例如自訂運算子有四個輸入，要把第二與第四個當作 shape input 傳給 plugin，就加上該屬性。
- 在 `getOutputShapes` 中，plugin 必須宣告每個輸出 tensor 每個資料相依維度的**位置與界限**；界限用一種特殊輸出——**size tensor**——表示：它是 INT32 或 INT64 的純量，以「auto-tuning 用的值」與「上限」表達，兩者可為常數，或用 `IExprBuilder` 依 device 輸入形狀、shape 輸入值計算。
- 此例只有一個資料相依維度，用一個 size tensor 表示；size tensor 也算 plugin 的輸出，所以 plugin 共有兩個輸出：

```cpp
int32_t getNbOutputs() const noexcept override { return 2; }

// Y 與 device 輸入 X 同型別，size tensor 為 INT32
int32_t getOutputDataTypes(
        DataType* outputTypes, int32_t nbOutputs, DataType const* inputTypes, int32_t nbInputs) const noexcept override
{
    outputTypes[0] = inputTypes[0];
    outputTypes[1] = DataType::kINT32;
    return 0;
}

int32_t BarPlugin::getOutputShapes(DimsExprs const* inputs, int32_t nbInputs,
        DimsExprs const* shapeInputs, int32_t nbShapeInputs,
        DimsExprs* outputs, int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept
{
    outputs[0].nbDims = 4;
    // 第一維取決於 S 的值（S 的值以虛構維度編碼）
    outputs[0].d[0] = shapeInputs[0].d[0];
    // 第三維取決於 X 的形狀
    outputs[0].d[2] = inputs[0].d[0];
    // 第二維是靜態
    outputs[0].d[1] = exprBuilder.constant(3);
    auto upperBound = exprBuilder.operation(DimensionOperation::kPROD, *inputs[0].d[2], *inputs[0].d[3]);
    auto optValue = exprBuilder.operation(DimensionOperation::kFLOOR_DIV, *upperBound, *exprBuilder.constant(2));
    // 索引 1 的輸出是 size tensor；size tensor 必須明確宣告為 0-D
    outputs[1].nbDims = 0;
    auto sizeTensor = exprBuilder.declareSizeTensor(1, *optValue, *upperBound);
    // 第四維是資料相依
    outputs[0].d[3] = sizeTensor;
    return 0;
}
```

- `supportsFormatCombination` 的條件：device 輸入 X 必須是 `kFLOAT` 或 `kHALF`；輸出 Y 與 X 同型別；size tensor 輸出為 `kINT32`。透過 `addPluginV3` 傳入的 shape inputs 只會出現在 `getOutputShapes()` 的參數中，在其他 plugin 介面方法中不計入、不包含於 plugin 輸入。

```cpp
bool BarPlugin::supportsFormatCombination(
        int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
{
    assert(0 <= pos && pos < 3);
    auto const* in = inOut;
    auto const* out = inOut + nbInputs;   // 以輸入 / 輸出編號而非連線編號檢視 inOut
    bool typeOk{false};
    switch (pos)
    {
    case 0: typeOk = in[0].desc.type == DataType::kFLOAT || in[0].desc.type == DataType::kHALF; break;
    case 1: typeOk = out[0].desc.type == in[0].desc.type; break;
    case 2: typeOk = out[1].desc.type == DataType::kINT32; break;
    }
    return inOut[pos].desc.format == PluginFormat::kLINEAR && typeOk;
}
```

- **重要**：此覆寫可以檢視索引**小於** `pos` 的連線的格式 / 型別，但**絕不能**檢視索引大於 `pos` 的連線。例如用 `case 1` 拿連線 1 對照連線 0，而不是用 `case 0` 對照連線 1。
- `configurePlugin` 與 `onShapeChange` 在此同樣是空操作；注意 `onShapeChange` 中，輸出的 `PluginTensorDesc` 在資料相依維度會是萬用字元（-1）。
- 資料相依輸出形狀的 `enqueue` 實作與靜態、動態形狀情況有很大不同：與任何其他輸出一樣，傳給 `enqueue` 的輸出緩衝區保證足以容納對應輸出 tensor（依 `getOutputShapes` 指定的上限）。

### 10.1.7 範例：C++ 新增支援 INT8 I/O 的自訂 layer

`PoolPlugin` 示範以 `IPluginV3` 為自訂 pooling layer 加入 INT8 I/O；與前兩例相同採多重繼承。影響 INT8 I/O 的主要方法是 `supportsFormatCombination` 與 `configurePlugin`。本例支援的 I/O 格式為 linear CHW，資料型別為 FP32、FP16、BF16、FP8 或 INT8，但 I/O tensor 必須是同一型別：

```cpp
bool PoolPlugin::supportsFormatCombination(
        int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
{
    assert(nbInputs == 1 && nbOutputs == 1 && pos < nbInputs + nbOutputs);
    bool condition = inOut[pos].desc.format == PluginFormat::kLINEAR;
    condition &= (inOut[pos].desc.type == DataType::kFLOAT ||
                  inOut[pos].desc.type == DataType::kHALF  ||
                  inOut[pos].desc.type == DataType::kBF16  ||
                  inOut[pos].desc.type == DataType::kFP8   ||
                  inOut[pos].desc.type == DataType::kINT8);
    condition &= inOut[pos].desc.type == inOut[0].desc.type;   // 輸入輸出同型別
    return condition;
}
```

重要注意事項：

- 若網路含 INT8 I/O plugin 且需要 INT8 校正，plugin 必須支援 FP32 I/O，因為 TensorRT 以 FP32 校正計算圖。
- 若不支援 FP32 I/O 變體，或不使用 INT8 校正，必須明確設定所有需要的 INT8 I/O tensor scale。
- 校正無法決定 plugin **內部** tensor 的動態範圍；操作量化資料的 plugin 必須自行計算內部 tensor 的動態範圍。
- plugin 可設計成同時接受 FP8 與 INT8 I/O 型別，但 TensorRT 9.0 的 builder 不允許網路中混用 INT8 與 FP8。

`configurePlugin` 或 `onShapeChange` 傳來的資訊可用來取得 pooling 參數與輸入 / 輸出 scale，存成成員變數、序列化，推論時再反序列化使用；每個 tensor 的 INT8 I/O scale 取自 `PluginTensorDesc::scale`：

```cpp
int32_t PoolPlugin::configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
        DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override
{
    // ...
    mPoolingParams.mC = in.desc.d[1];
    mPoolingParams.mH = in.desc.d[2];
    mPoolingParams.mW = in.desc.d[3];
    mPoolingParams.mP = out.desc.d[2];
    mPoolingParams.mQ = out.desc.d[3];
    mInHostScale  = in[0].desc.scale  >= 0.0F ? in[0].desc.scale  : -1.0F;
    mOutHostScale = out[0].desc.scale >= 0.0F ? out[0].desc.scale : -1.0F;
}
```

（量化背景見 [[TRT1050-DG-Ch07-WorkingWithQuantizedTypes]]。）

## 10.2 使用 Python API 新增自訂 layer

- TensorRT 9.0 之前，自訂 layer 只能用 C++ 實作；在 Python 加入這類 plugin 必須載入含 plugin 的函式庫，並由 plugin registry 取得 creator。現在可**完全用 Python** 實作自訂 layer，不需額外的 C++ 程式。
- Python 實作與 C++ 類似：仍需實作 `IPluginV3` 與 `IPluginCreatorV3One`，介面方法的 API 大多相似，差異多半很小。幾個重點：
  - 部分 plugin API 改為讀寫適當命名的屬性：

| 類別 | 方法 | 改用屬性 |
|------|------|----------|
| `IPluginV3OneCore` | `getPluginName()` | `plugin_name [str]` |
| `IPluginV3OneCore` | `getPluginNamespace()` | `plugin_namespace [str]` |
| `IPluginV3OneCore` | `getPluginVersion()` | `plugin_version [str]` |
| `IPluginV3OneBuild` | `getNbOutputs()` | `num_outputs [int]` |
| `IPluginV3OneBuild` | `getTimingCacheID()` | `timing_cache_id [str]` |
| `IPluginV3OneBuild` | `getMetadataString()` | `metadata_string [str]` |
| `IPluginV3OneBuild` | `getFormatCombinationLimit()` | `format_combination_limit [int]` |
| `IPluginCreatorV3One` | `getPluginNamespace()` | `plugin_namespace [str]` |
| `IPluginCreatorV3One` | `getFieldNames()` | `field_names [PluginFieldCollection]` |
| `IPluginCreatorV3One` | `getPluginName()` | `name [str]` |
| `IPluginCreatorV3One` | `getPluginVersion()` | `plugin_version [str]` |

  - 部分方法有預設實作，可不實作：

```python
class trt.IPluginV3:
    def destroy(self):
        pass

class trt.IPluginV3OneBuild:
    def get_valid_tactics(self):
        return []
    def get_workspace_size(self, input_desc, output_desc):
        return 0
```

  - 在 C++ 必須回傳整數狀態碼的方法（`IPluginV3OneBuild`、`IPluginV3OneRuntime`），在 Python 應改為**丟出例外**（例如 `enqueue` 時輸入值不合法就丟 `ValueError`）。例：C++ `int32_t configurePlugin(...)` 對應 Python `configure_plugin(self, in, out) -> None`。
  - Python 的 `IPluginV3.destroy()` 在 C++ 沒有直接對應；原本放在 C++ 解構函式的邏輯，在 Python plugin 中應放在 `destroy()`。
- 完整範例見 `python_plugin` sample。

### 10.2.1 註冊 Python Plugin

Python plugin 必須透過 `IPluginRegistry.register_creator()` **動態註冊**；沒有類似 `REGISTER_TENSORT_PLUGIN` 的靜態註冊方式。

### 10.2.2 建構與執行含 Python Plugin 的 Engine

- 可以用 Python plugin 建構 TensorRT engine，但目前**無法在 Python 之外執行**這類 engine，因為 plugin 必須存在於 engine 被反序列化的範圍內。例如無法直接用 `trtexec` 之類的工具。

### 10.2.3 實作 Python Plugin 的 `enqueue`

C++ 與 Python 的 `IPluginV3OneRuntime::enqueue()` 簽名：

```cpp
int32_t enqueue(PluginTensorDesc const *inputDesc, PluginTensorDesc const *outputDesc,
                void const *const *inputs, void *const *outputs, void *workspace, cudaStream_t stream)
```

```python
enqueue(self: trt.IPluginV3OneRuntime, input_desc: List[trt.PluginTensorDesc],
        output_desc: List[trt.PluginTensorDesc], inputs: List[int], outputs: List[int],
        workspace: int, stream: int) -> None
```

- `inputs`、`outputs`、`workspace` 以對應 device 指標的 `intptr_t` 轉型傳入，`stream` 同樣是 CUDA stream handle 指標的 `intptr_t` 轉型。Python 讀寫這些緩衝區的方式很彈性，視使用情境而定；例如用 CUDA Python 時可很簡單地透過 `cuda.cuLaunchKernel` 啟動 kernel：

```python
d_input = np.array([inputs[0]], dtype=np.uint64)
d_output = np.array([outputs[0]], dtype=np.uint64)
stream_ptr = np.array([stream], dtype=np.uint64)
args = [d_input, d_output]
kernel_args = np.array([arg.ctypes.data for arg in args], dtype=np.uint64)
# …
checkCudaErrors(cuda.cuLaunchKernel(_float_kernel,
                                    num_blocks, 1, 1,     # grid 大小
                                    block_size, 1, 1,     # block 大小
                                    0,                    # shared memory
                                    stream_ptr,
                                    kernel_args, 0))
```

### 10.2.4 把 `enqueue` 內的 Device 緩衝區 / CUDA Stream 指標轉成其他框架

可用 CuPy 的 `UnownedMemory` 在 device 緩衝區上建構 CuPy 陣列：

```python
def enqueue(self, input_desc, output_desc, inputs, outputs, workspace, stream):
    # ...
    inp_dtype = trt.nptype(input_desc[0].type)
    inp_mem = cp.cuda.UnownedMemory(
        inputs[0], volume(input_desc[0].dims) * cp.dtype(inp_dtype).itemsize, self)
    out_mem = cp.cuda.UnownedMemory(
        outputs[0], volume(output_desc[0].dims) * cp.dtype(inp_dtype).itemsize, self)
    inp_ptr = cp.cuda.MemoryPointer(inp_mem, 0)
    out_ptr = cp.cuda.MemoryPointer(out_mem, 0)
    inp = cp.ndarray((volume(input_desc[0].dims)), dtype=inp_dtype, memptr=inp_ptr)
    out = cp.ndarray((volume(output_desc[0].dims)), dtype=inp_dtype, memptr=out_ptr)
```

- 需要時可再用 `torch.as_tensor()` 建構 Torch tensor：`inp_t = torch.as_tensor(inp_d, device='cuda')`（`inp_d` 為依 `input_desc[0].dims` 形狀建立的 `cp.ndarray`）。
- CuPy 的 stream handle 可由傳入的 `stream` 指標透過 `ExternalStream` 建構：`cuda_stream = cp.cuda.ExternalStream(stream)`。

### 10.2.5 自動向下轉型（Automatic Downcasting）

TensorRT Python binding 會對你用 Python 實作的自訂型別（例如實作 `IPluginCreatorV3One`、`IPluginResource` 的類別）做自動向下轉型。例：`IPluginRegistry.get_creator(...)` 標示回傳 `IPluginCreatorInterface`，但若你寫了實作 `IPluginCreatorV3One` 的 `MyPluginCreator`，實際回傳的就是自動轉型後的 `MyPluginCreator`。`trt.IPluginRegistry.all_creators` 也一樣：註冊過 `MyPluginCreator` 與 `MyOtherPluginCreator` 時，列表中各自會是對應的型別。

### 10.2.6 範例：Python 為 Network 新增自訂 layer

Python API 的 `add_plugin_v3` 可把 plugin 節點加入 network。下例建立簡單 network，並由 plugin registry 查找一個假想的 plugin 節點加入：

```python
import tensorrt as trt
import numpy as np

TRT_LOGGER = trt.Logger()
trt.init_libnvinfer_plugins(TRT_LOGGER, '')

def get_trt_plugin(plugin_name, plugin_version, plugin_namespace):
    plugin = None
    plugin_creator = trt.get_plugin_registry().get_creator(plugin_name, plugin_version, plugin_namespace)
    # TensorRT 會自動向下轉型成 IPluginCreator 或 IPluginCreatorInterface，
    # 可檢查 plugin_creator.interface_info 確認
    if plugin_creator is not None:
        lrelu_slope_field = trt.PluginField("epsilon", np.array([0.00000001], dtype=np.float32),
                                            trt.PluginFieldType.FLOAT32)
        field_collection = trt.PluginFieldCollection([lrelu_slope_field])
        plugin = plugin_creator.create_plugin(name=plugin_name, field_collection=field_collection,
                                              phase=trt.TensorRTPhase.BUILD)
    return plugin

def main():
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network()
    config = builder.create_builder_config()
    config.max_workspace_size = 2**20
    input_layer = network.add_input(name="input_layer", dtype=trt.float32, shape=(1, 1))
    plugin = network.add_plugin_v3(inputs=[input_layer], shape_inputs=[],
                                   plugin=get_trt_plugin("MY_PLUGIN", "1", ""))
    plugin.get_output(0).name = "outputs"
    network.mark_output(plugin.get_output(0))
```

## 10.3 啟用 Timing Cache 與使用自訂 Tactic

`IPluginV3` 對自訂 layer 的 profiling 提供比 V2 plugin 更多的控制。

### Timing cache

- 若 network 含多個**相同設定**（plugin 屬性值相同）、處理相同輸入輸出形狀與型別的同一種 plugin，只需對其中一個計時（量測延遲），其餘重用結果，可縮短建構時間。
- `IPluginV3` 的 timing caching 是**選擇性加入**：plugin 必須提供非空的 timing cache ID：

```cpp
char const* FooPlugin::getTimingCacheID() noexcept override
{
    // 回傳 nullptr 停用 timing caching（預設行為）
    // 回傳非空字串啟用 timing caching
}
```

```python
class FooPlugin(trt.IPluginV3, trt.IPluginV3OneBuild, ...):
    def __init__(self):
        # 設為 None 停用 timing caching
        self.timing_cache_id = value
```

- timing cache ID 的注意事項：使用者提供的 ID 視為較大 cache ID 的**後綴**，TensorRT 會自動依 plugin 的輸入 / 輸出形狀與格式資訊組成前綴；通常 ID 可由 plugin 屬性與其值組成。它只能反映 plugin 的建立狀態，plugin 建立後不得再變動。

### 自訂 Tactic

- V2 plugin 只會針對它宣稱支援的（多組）型別 / 格式組合計時；`IPluginV3` 還能讓自訂 tactic 被計時，TensorRT 會使用最快的 tactic。例如 plugin 可能有兩種 kernel 計算輸出，而無法預先知道在特定平台與輸入維度下哪個最快。
- 若 plugin 只支援一種型別 / 格式組合，且不使用自訂 tactic 或只宣告一個，TensorRT 可能選擇不對該 plugin 計時。`IPluginV3OneBuild` 對**每個 tactic**最多計時 `getFormatCombinationLimit()` 種型別 / 格式組合；可覆寫此方法增減上限。

向 TensorRT 宣告自訂 tactic：

```cpp
int32_t FooPlugin::getNbTactics() noexcept override
{
    return 2;   // 回傳 0 停用自訂 tactic（預設行為）
}

int32_t FooPlugin::getValidTactics(int32_t* tactics, int32_t nbTactics) noexcept override
{
    tactics[0] = 1;
    tactics[1] = 2;
    return 0;
}
```

```python
def get_valid_tactics(self):
    return [1, 2]   # 回傳空 list 停用自訂 tactic（預設行為）
```

- 任何**嚴格為正**的整數都可作為自訂 tactic 值（0 為 TensorRT 保留的預設 tactic）。
- plugin 被計時時，保證在 `getValidTactics()` 之前，會先以目前的 I/O 格式組合呼叫 `configurePlugin()`，因此可針對不同的 I/O 格式組合宣告不同的 tactic 集合。例：同時支援 FP32 與 FP16 的 plugin，可限制 tactic 1 只用於 FP16，而 FP32 同時支援 tactic 1 與 2。
- engine 建構期間 auto-tuning plugin 時，TensorRT 以呼叫 `IPluginV3OneRuntime::setTactic` 告知之後 `enqueue()` 要用的 tactic；engine 反序列化時，plugin 建立後也會呼叫 `setTactic` 告知選出的最佳 tactic。即使沒有使用自訂 tactic，也會以預設 tactic 呼叫 `setTactic`。

## 10.4 在 Plugin 之間共用自訂資源

- 從 TensorRT 10.0 起，plugin registry 附帶一個 key-value 儲存區，可用字串 key 存放使用者實作的 `IPluginResource` 物件，用來在不同 plugin 間共用狀態或資源。注意它不綁定 `IPluginV3`（甚至不綁定 plugin 介面）。

### 10.4.1 範例：在多個 Plugin 間共用透過網路下載的權重

情境：多個 plugin 需要存取相同權重 `W`；因授權限制希望 engine 執行時才下載，又因 `W` 很大，只想下載一份供所有需要的 plugin 共用。

1. 實作實作 `IPluginResource` 的 `SharedWeights` 類別。
2. 每個需要權重的 plugin 呼叫 `IPluginRegistry::acquirePluginResource(...)` 取得已初始化（已下載）的 `SharedWeights`。對某個 `key` 第一次呼叫時，TensorRT 註冊的是**所提供 resource 的複本（clone）**，而不是傳入的物件本身；該複本由呼叫 `resource->clone()` 取得。

```cpp
IPluginResource* acquirePluginResource(char const* key, IPluginResource* resource)
```

```python
acquire_plugin_resource(self: trt.IPluginRegistry, key: str, resource: trt.IPluginResource) -> trt.IPluginResource
```

3. plugin 用完權重後，呼叫 `IPluginRegistry::releasePluginResource()` 表示不再使用。TensorRT 對同一 key 的 `acquirePluginResource` / `releasePluginResource` 呼叫做**參考計數**，計數歸零時呼叫 `IPluginResource::release()`。

```cpp
int32_t releasePluginResource(char const* key)
```

```python
release_plugin_resource(self: trt.IPluginRegistry, key: str) -> None
```

4. `SharedWeights` 的實作：所有需要權重的 plugin 都可使用相同程式碼，參考計數機制會確保權重可用並被正確釋放。

```cpp
class SharedWeights : public IPluginResource
{
public:
    SharedWeights(bool init = false)
    {
        if (init)
        {
            PLUGIN_CHECK(cudaMalloc((void**) &cloned->mWeights, ...));
        }
    }

    int32_t release() noexcept override
    {
        TRY
        {
            if (mWeights != nullptr)
            {
                PLUGIN_CHECK(cudaFree(mWeights));
                mWeights = nullptr;
            }
        }
        CATCH
        {
            return -1;
        }
        return 0;
    }

    IPluginResource* clone() noexcept override
    {
        TRY
        {
            auto cloned = std::make_unique<SharedWeights>(/* init */ true);
            // 下載權重
            // 複製到 device 記憶體
            PLUGIN_CHECK(cudaMemcpy(cloned->mWeights, ...));
        }
        CATCH
        {
            return nullptr;
        }
        return cloned.release();
    }

    ~SharedWeights() override
    {
        if (mWeights) release();
    }

    float* mWeights{nullptr};
};
```

`FooPlugin` 需要權重時，可在 plugin 準備好推論時（`IPluginV3OneRuntime::onShapeChange`，建構與執行階段在 `enqueue()` 之前至少會被呼叫一次）請求：

```cpp
int32_t onShapeChange(
    PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
{
    SharedWeights w{};
    mW = static_cast<SharedWeights*>(getPluginRegistry()->acquirePluginResource("W", &w))->mWeights;
    return 0;
}
```

取得的權重 `mW` 可在之後的 `enqueue()` 使用。最後 plugin 可在解構函式表達釋放意圖（`IPluginV3` 沒有類似 `IPluginV2DynamicExt::terminate()` 的獨立釋放資源流程）：

```cpp
~FooPlugin() override
{
    TRY
    {
        PLUGIN_CHECK(getPluginRegistry()->releasePluginResource("W"));
    }
    CATCH
    {
        // 錯誤處理
    }
}
```

## 10.5 用 Parser 匯入模型時使用自訂 layer

- ONNX parser 會自動嘗試把無法辨識的節點匯入成 plugin：若 plugin registry 中有與節點 `op_type` 相同的 plugin，parser 就把節點屬性當作 plugin 欄位參數傳給 plugin creator 來建立 plugin。預設使用版本 `"1"` 與 namespace `""`，可透過節點屬性覆寫（如 `plugin_version`、`plugin_namespace`）。
- 有時需要在匯入 TensorRT 前修改 ONNX 圖（例如用 plugin 節點取代一組運算），可使用 ONNX GraphSurgeon 工具替換子圖。更多範例見 `onnx_packnet` sample。

## 10.6 Plugin API 說明

- 所有新 plugin 都應衍生自 `IPluginCreatorV3One` 與 `IPluginV3`，並註冊到 plugin registry：動態以 `IPluginRegistry::registerCreator()`，或靜態以 `REGISTER_TENSORRT_PLUGIN(...)` 巨集。自訂 plugin 函式庫也可實作等同 `initLibNvInferPlugins()` 的 `init` 函式，一次註冊多個 plugin。車用安全使用者須改用 `REGISTER_SAFE_TENSORRT_PLUGIN(...)`。

### 10.6.1 `IPluginV3` API 說明

- `IPluginV3::getCapabilityInterface` 在 plugin 生命週期的任何時刻都可能被呼叫；為建構期加入的 `IPluginV3` 物件必須對所有能力類型（core、build、runtime）回傳有效的介面；為執行期加入的物件可省略 build 能力。
- 識別資訊（生命週期任何階段都可能被呼叫）：`IPluginV3OneCore::getPluginName`（名稱）、`getPluginVersion`（版本）、`getPluginNamespace`（namespace）、`IPluginV3OneBuild::getMetadataString`（與 plugin 關聯的 metadata 字串，例如屬性值）。
- builder 為連接 plugin layer 與鄰近 layer、設定輸入輸出資料結構，會呼叫：
  - `getNbOutputs`：指定輸出 tensor 數量。
  - `getOutputShapes`：以輸入形狀或常數指定輸出形狀；資料相依形狀則指定上限與最佳調校值。
  - `supportsFormatCombination`：檢查 plugin 是否支援某資料型別與格式組合。
  - `getOutputDataType`：取得輸出 tensor 的資料型別，回傳的型別格式必須是 plugin 支援的。
- 使用 `IPluginV3OneBuildV2` 時，plugin 可告知 TensorRT 某些輸入輸出配對互為別名（共用同一資料緩衝區）：TensorRT 會查詢 `IPluginV3OneBuildV2::getAliasedInput`；須啟用 `PreviewFeature::kALIASED_PLUGIN_IO_10_03`。
- plugin layer 支援的資料格式：
  - `LINEAR`：FP32、FP16、BF16、FP8（E4M3）、INT8、INT32 tensor
  - `CHW32`：FP32、INT8 tensor
  - `CHW2`、`HWC8`、`HWC16`、`DHWC8`：FP16 tensor
  - `CHW4`：FP16、INT8 tensor
  - `HWC8`、`HWC4`、`NDHWC8`、`NC2HW`：BF16 tensor
- 並非所有運算都原地（in place）完成、除了輸入輸出 tensor 還需要額外記憶體的 plugin，可用 `IPluginV3OneBuild::getWorkspaceSize` 指定額外需求，builder 會呼叫它決定並預先配置暫存空間。
- layer 會在建構期被設定、執行、銷毀以找出最佳設定；選定最佳設定後，所選 tactic 與具體的形狀 / 格式資訊（資料相依維度除外）會在推論時告知 plugin；plugin 會在推論程式的生命週期內視需要執行多次，並在 engine 銷毀時一併銷毀。builder 透過下列方法控制這些步驟（標 `*` 者在推論時也會被呼叫，其餘只由 builder 呼叫）：
  - `IPluginV3OneBuild::attachToContext*`：要求把 plugin 的複本附加到 `ExecutionContext`，讓 plugin 存取 context 專屬資源。
  - `getTimingCacheId`：查詢 timing cache ID；提供後即啟用 timing caching（預設停用）。
  - `getNbTactics`：查詢 plugin 使用的自訂 tactic 數量。
  - `getValidTactics`：查詢 plugin 可能使用的自訂 tactic；每個 tactic 都會被 profiling，上限由 `getFormatCombinationLimit()` 指定。
  - `getFormatCombinationLimit`：每個 tactic 最多可計時的格式組合數（沒有宣告自訂 tactic 時，預設 tactic 為 `0`）。
  - `IPluginV3OneRuntime::setTactic*`：告知接下來 `enqueue()` 要用的 tactic；沒宣告自訂 tactic 時恆為 `0`。
  - `configurePlugin`：告知輸入輸出數量及其形狀、資料型別與格式；各輸入 / 輸出 `DynamicPluginTensorDesc` 的 min、opt、max 對應 plugin 目前被 profiling 的 optimization profile 的 `kMIN`、`kOPT`、`kMAX`；`desc.dims` 對應建立 network 時指定的輸入維度（可能含萬用字元）。此時 plugin 可建立內部狀態，並針對給定設定選擇最合適的演算法與資料結構。
  - `onShapeChange*`：告知輸入輸出數量及其形狀、資料型別與格式；維度為具體值，除非有資料相依維度（以萬用字元表示）。
  - `enqueue*`：封裝 plugin 實際的演算法與 kernel 呼叫，並提供輸入、輸出、暫存空間的指標，以及執行 kernel 使用的 CUDA stream。
  - `IPluginV3::clone`：每次建立含此 plugin layer 的新 builder、network 或 engine 時呼叫；必須回傳參數正確的新 plugin 物件。
- builder 完成 profiling、序列化 engine 之前，會呼叫 `IPluginV3OneRuntime::getFieldsToSerialize`，查詢需要序列化進 engine 的 plugin 欄位；這些應是 engine 反序列化後 plugin 在推論階段正確運作所需的資料。

### 10.6.2 `IPluginCreatorV3One` API 說明

用來從 plugin registry 尋找並建立合適 plugin 的方法：

| 方法 | 說明 |
|------|------|
| `getPluginName` | 回傳 plugin 名稱，應與 `IPluginV3OneCore::getPluginName` 的回傳值一致 |
| `getPluginVersion` | 回傳 plugin 版本；TensorRT 所有內部 plugin 預設為 `1` |
| `getPluginNamespace` | 回傳 plugin namespace；預設可為 `""` |
| `getFieldNames` | 要成功建立 plugin，必須知道其所有欄位參數；此方法回傳填好 `PluginField`（欄位名稱與 `PluginFieldType`，data 應指向 `nullptr`）的 `PluginFieldCollection` |
| `createPlugin` | 傳入 `PluginFieldCollection` 與 `TensorRTPhase` 建立 plugin |

- engine 反序列化時，TensorRT 以 `TensorRTPhase::kRUNTIME` 呼叫 `createPlugin`，`PluginFieldCollection` 的欄位與 `IPluginV3OneRuntime::getFieldsToSerialize()` 回傳的相同；此時 TensorRT 取得 `createPlugin` 回傳 plugin 物件的所有權。
- 也可自行呼叫 `createPlugin` 產生要加入 network 的 plugin 物件，建議 phase 設為 `TensorRTPhase::kBUILD`；隨 `PluginFieldCollection` 傳入的資料由呼叫端配置並在程式結束前釋放；回傳的 plugin 物件所有權交給呼叫端，必須由呼叫端銷毀。

## 10.7 把 V2 Plugin 遷移到 IPluginV3

- `IPluginV2`、`IPluginV2Ext` 自 TensorRT 8.5 起已棄用，`IPluginV2IOExt`、`IPluginV2DynamicExt` 在 TensorRT 10.0 棄用；新 plugin 應以 `IPluginV3` 為目標，舊的應重構。
- 把 `IPluginV2DynamicExt` plugin 遷移到 `IPluginV3` 的重點：
  - 對應的 plugin creator 必須遷移到 `IPluginCreatorV3One`（`IPluginV3` 的工廠類別；`IPluginCreator` 是 `IPluginV2` 衍生類別的工廠），主要是遷移 `IPluginCreator::deserializePlugin`（見 10.7.3）。
  - `IPluginV3` 沒有對應 `IPluginV2::initialize()`、`terminate()`、`destroy()`（見 10.7.1）。
  - `IPluginV3` 沒有對應 `IPluginV2Ext::detachFromContext()`（見 10.7.2）。
  - `IPluginV3OneRuntime::attachToContext()` 與 `IPluginV2Ext::attachToContext()` 在參數與行為上有明顯不同（見 10.7.2）。
  - `IPluginV3` 的序列化透過 `IPluginV3OneRuntime::getFieldsToSerialize()` 把 `PluginFieldCollection` 交給 TensorRT，反序列化則透過 TensorRT 傳回同一個 `PluginFieldCollection` 給 `IPluginCreatorV3One::createPlugin(...)`（見 10.7.3）。
  - `IPluginV2DynamicExt` 中回傳 void 的方法，在 `IPluginV3` 對應版本需回傳整數狀態碼（例如 `configurePlugin`）。
  - `supportsFormatCombination` 與 `getWorkspaceSize` 接收的是動態 tensor 描述（`DynamicPluginTensorDesc`），而非靜態描述（`PluginTensorDesc`）。
  - `IPluginV2DynamicExt::getOutputDimensions()` 變成 `IPluginV3OneBuild::getOutputShapes()`，簽名由回傳值改為輸出參數，並由逐輸出索引查詢改成一次查詢全部；`IPluginV2Ext::getOutputDataType` 變成 `IPluginV3OneBuild::getOutputDataTypes` 也是同樣的轉變。

### 10.7.1 Plugin 初始化與終止

- `IPluginV2` 提供 `initialize()`、`terminate()`、`destroy()`；`IPluginV3` 預期 plugin 建構時就是**已初始化**狀態——若 V2 plugin 在 `initialize` 中有延遲初始化，可延後到 `onShapeChange` 或 `configurePlugin`；原本在 `IPluginV2::terminate()` / `destroy()` 的資源釋放與終止邏輯，應移到 plugin 的解構函式。

### 10.7.2 存取 TensorRT 提供的 Context 專屬資源

- `IPluginV2Ext::attachToContext()` 讓 plugin 存取 context 專屬資源（GPU allocator、cuDNN 與 cuBLAS handle）。`IPluginV3OneRuntime::attachToContext()` 提供類似的服務，但改為提供 `IPluginResourceContext`，由它暴露 plugin 可請求的資源。
- 與 V2 不同，`IPluginResourceContext` **不再提供** cuDNN 與 cuBLAS handle；依賴它們的 plugin 應遷移成自行初始化 cuDNN / cuBLAS 資源；若想在多個 plugin 間共用，可利用 `IPluginResource` 與 plugin registry 的 key-value 儲存區達成（見 10.4）。
- `IPluginV3OneRuntime::attachToContext(...)` 是**複製並附加（clone-and-attach）**操作：要求複製整個 `IPluginV3` 物件，而不只是 runtime 能力；因此若 runtime 能力實作為獨立類別，該物件可能需要保留對所屬 `IPluginV3` 物件的參照。
- 透過 `IPluginResourceContext` 取得的任何 context 專屬資源，在 plugin 被銷毀前都可使用；原本在 `IPluginV2Ext::detachFromContext()` 的終止邏輯可移到 plugin 的解構函式。

### 10.7.3 Plugin 序列化與反序列化

- V2 plugin 的序列化由 `IPluginV2::serialize`、`getSerializationSize`、`IPluginCreator::deserializePlugin` 決定；`IPluginV3` 以 `IPluginV3OneRuntime::getFieldsToSerialize` 與 `IPluginCreatorV3One::createPlugin` 取代。流程由「寫入 / 讀取原始緩衝區」改為「建構與解析 `PluginFieldCollection`」。
- TensorRT 負責序列化 `PluginFieldType` 中定義的型別；自訂型別可序列化成 `PluginFieldType::kUNKNOWN`：

```cpp
struct DummyStruct
{
    int32_t a;
    float b;
};

DummyPlugin()
{
    // std::vector<nvinfer1::PluginField> mDataToSerialize;
    // int32_t mIntValue;
    // std::vector<float> mFloatVector;
    // DummyStruct mDummyStruct;
    mDataToSerialize.clear();
    mDataToSerialize.emplace_back(PluginField("intScalar", &mIntValue, PluginFieldType::kINT32, 1));
    mDataToSerialize.emplace_back(PluginField("floatVector", mFloatVector.data(),
                                              PluginFieldType::kFLOAT32, mFloatVector.size()));
    // 自訂型別以 kUNKNOWN 序列化，length 為位元組數
    mDataToSerialize.emplace_back(PluginField("dummyStruct", &mDummyStruct,
                                              PluginFieldType::kUNKNOWN, sizeof(DummyStruct)));
    mFCToSerialize.nbFields = mDataToSerialize.size();
    mFCToSerialize.fields = mDataToSerialize.data();
}

nvinfer1::PluginFieldCollection const* DummyPlugin::getFieldsToSerialize() noexcept override
{
    return &mFCToSerialize;
}
```

### 10.7.4 遷移更舊的 V2 Plugin

- 若從 `IPluginV2` 或 `IPluginV2Ext` 遷移到 `IPluginV3`，較容易的作法是先遷移到 `IPluginV2DynamicExt`，再依上述指引遷移到 `IPluginV3`。`IPluginV2DynamicExt` 的新功能：

```cpp
virtual DimsExprs getOutputDimensions(int outputIndex, const DimsExprs* inputs, int nbInputs, IExprBuilder& exprBuilder) = 0;
virtual bool supportsFormatCombination(int pos, const PluginTensorDesc* inOut, int nbInputs, int nbOutputs) = 0;
virtual void configurePlugin(const DynamicPluginTensorDesc* in, int nbInputs, const DynamicPluginTensorDesc* out, int nbOutputs) = 0;
virtual size_t getWorkspaceSize(const PluginTensorDesc* inputs, int nbInputs, const PluginTensorDesc* outputs, int nbOutputs) const = 0;
virtual int enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc, const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) = 0;
```

- 遷移到 `IPluginV2DynamicExt` 的指引：`getOutputDimensions` 實作「給定輸入下輸出 tensor 維度」的表達式；`supportsFormatCombination` 檢查 plugin 是否支援指定 I/O 的格式與資料型別；`configurePlugin` 行為與 `IPluginV2Ext` 的 `configurePlugin` 相同，但接收 tensor 描述；`getWorkspaceSize` 與 `enqueue` 行為與 `IPluginV2Ext` 的對應 API 相同，但接收 tensor 描述。

## 10.8 Plugin 撰寫準則

- **記憶體配置**：在 plugin 中配置的記憶體必須釋放以避免洩漏；若資源在建構函式或之後（如 `onShapeChange`）取得，必須釋放，可能放在 plugin 類別的解構函式。另一個選擇是用 `getWorkspaceSize` 請求額外的 workspace 記憶體，`enqueue` 期間即可使用。
- **加入檢查以確保設定正確並驗證輸入**：plugin 行為異常的常見原因是設定不當（如無效的 plugin 屬性）與無效輸入。開發初期應對「預期 plugin 無法運作」的情況加入檢查 / 斷言，可放在：`createPlugin`（plugin 屬性檢查）、`configurePlugin` / `onShapeChange`（輸入維度檢查）、`enqueue`（輸入值檢查）。
- **建立新 plugin 物件的方法發生錯誤時回傳 null**：`createPlugin`、`clone`、`attachToContext` 等方法預期會建立並回傳新 plugin 物件；任何錯誤或檢查失敗時務必回傳 null（C++ 為 `nullptr`），確保不會回傳設定錯誤的非空 plugin 物件。
- **避免在 `clone()` 中配置 device 記憶體**：builder 會多次呼叫 clone，device 記憶體配置可能很昂貴。一個作法是在建構函式做持久性配置，plugin 準備好時（如 `configurePlugin`）再複製到 device，並於銷毀時釋放。
- **序列化任意資料與自訂型別**：可用 `PluginFieldType::kUNKNOWN` 的 `PluginField` 表示要序列化的任意資料，此時 `length` 應為 `data` 所指緩衝區的位元組數，非基本型別可用這種方式序列化。

## 10.9 Plugin 共享函式庫

- TensorRT 含可靜態載入到應用程式的內建 plugin。你可以用 `REGISTER_TENSORRT_PLUGIN` 與 `registerCreator` 明確註冊自訂 plugin；但也可讓 TensorRT 管理 plugin 函式庫的註冊，尤其是把 plugin 函式庫與 plan 檔一起序列化，建立 engine 時自動載入。

### 10.9.1 產生 Plugin 共享函式庫

函式庫必須定義下列公開符號：

```cpp
extern "C" void setLoggerFinder(ILoggerFinder& finder);
extern "C" IPluginCreator* const* getPluginCreators(int32_t& nbCreators) const;
```

- `extern "C"` 只用來避免名稱修飾（name mangling），方法本身仍以 C++ 實作；細節請查編譯器的 ABI 文件。
- `setLoggerFinder()`：在函式庫中設定 `ILoggerFinder` 的全域指標，供 plugin 程式碼記錄 log。`getPluginCreators()`：回傳函式庫內含的 plugin creator 清單。實作範例見 `plugin/common/vfcCommon.h/cpp`。
- 要把 plugin 函式庫與 engine plan 一起序列化，用 `BuilderConfig` 的 `setPluginsToSerialize()` 提供函式庫路徑。建構 version compatible engine 時，也可把 plugin 封裝在 plan 中；封裝的 plugin 與 engine 同生命週期，執行 engine 時自動註冊 / 取消註冊。

### 10.9.2 使用 Plugin 共享函式庫

- **注意**：`IPluginRegistry` 的 `loadLibrary()` 不支援含 V3 plugin creator（`IPluginCreatorV3One`）的 plugin 共享函式庫。變通方式：在函式庫中定義進入點 `IPluginCreatorInterface* const* getCreators()`，再查詢它列舉每個 plugin creator 並手動註冊。

建構 engine 之前載入要給 builder 使用的 plugin：

```cpp
for (size_t i = 0; i < nbPluginLibs; ++i)
{
    builder->getPluginRegistry().loadLibrary(pluginLibs[i]);
}
```

```python
for plugin_lib in plugin_libs:
    builder.get_plugin_registry().load_library(plugin_lib)
```

接著決定 plugin 要隨 engine 一起包含，還是外部配送。**序列化進 plan**：

```cpp
IBuilderConfig *config = builder->createBuilderConfig();
// ...
config->setPluginsToSerialize(pluginLibs, nbPluginLibs);
```

```python
config = builder.create_builder_config()
# ...
config.plugins_to_serialize = plugin_libs
```

之後把 engine 載入 TensorRT 時，序列化的 plugin 函式庫會自動載入並註冊。**或保持在 engine 外部**：部署時需連同 engine 一起配送這些函式庫，並在反序列化 engine 之前於 runtime 明確載入：

```cpp
// getExternalPluginLibs() 為使用者實作的方法，取得 engine 要用的函式庫清單
std::vector<std::string> pluginLibs = getExternalPluginLibs();
for (auto const &pluginLib : pluginLibs)
{
    runtime->getPluginRegistry().loadLibrary(pluginLib.c_str());
}
```

```python
# get_external_plugin_libs() 為使用者實作的方法
plugin_libs = get_external_plugin_libs()
for plugin_lib in plugin_libs:
    runtime.get_plugin_registry().load_library(plugin_lib)
```

---
上一篇：[[TRT1050-DG-Ch09-WorkingWithDynamicShapes]]｜索引：[[tensorRT/v10.5.0/DeveloperGuide/_index|索引]]｜下一篇：[[TRT1050-DG-Ch11-WorkingWithLoops]]
