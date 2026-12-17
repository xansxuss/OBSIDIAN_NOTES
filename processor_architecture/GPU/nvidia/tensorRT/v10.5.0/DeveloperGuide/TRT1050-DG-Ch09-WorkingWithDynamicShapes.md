---
title: TensorRT 10.5.0 Developer Guide Ch09 - Working with Dynamic Shapes
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#work_dynamic_shapes
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Developer Guide 第 9 章：動態形狀、命名維度、optimization profile 與動態輸出配置。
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

# 9. Working with Dynamic Shapes

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#work_dynamic_shapes>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Developer-Guide.pdf` 未能取得（官方站已移除舊版，Wayback 無完整存檔），故此資料夾無 PDF。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]、[[TensorRT_reference]]

## 本章重點

Dynamic Shapes 是把部分或全部 tensor 維度延後到執行期才指定的能力，C++ 與 Python 介面皆可使用。

建構含動態形狀的 engine 的步驟：

1. network definition 不可有 implicit batch 維度（建立 network 時使用 explicit batch 旗標）。
2. 執行期才決定的輸入維度以 `-1` 當佔位符。
3. 建構時指定一個以上的 **optimization profile**，說明這些維度的允許範圍與 auto-tuner 要最佳化的維度。
4. 使用 engine：建立 execution context → 指定涵蓋輸入維度的 profile → 設定輸入維度（之後即可查詢 TensorRT 算出的輸出維度）→ enqueue。維度改變時只需重複後兩步。

```cpp
// C++：建立沒有 implicit batch 的 network
IBuilder::createNetworkV2(1U <<
    static_cast<int>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH));
```

```python
# Python：同上
create_network(1 << int(tensorrt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
```

- 啟用 preview feature `PreviewFeature::kFASTER_DYNAMIC_SHAPES_0805` 時，動態形狀網路可能縮短 engine 建置時間與執行時間，並降低 device 記憶體用量與 engine 大小；最受益的是 Transformer 類模型與含動態控制流程的模型。

## 9.1 指定執行期維度

建構 network 時以 `-1` 表示執行期維度。例：3D 輸入 `foo`，第一維建構時固定，後兩維執行期決定：

```cpp
networkDefinition.addInput("foo", DataType::kFLOAT, Dims3(3, -1, -1));
```

```python
network_definition.add_input("foo", trt.float32, (3, -1, -1))
```

選定 optimization profile 後，必須在執行期設定輸入維度（例如 `[3,150,250]`）：

```cpp
context.setInputShape("foo", Dims{3, {3, 150, 250}});
```

```python
context.set_input_shape("foo", (3, 150, 250))
```

- 向 **engine** 查詢維度，得到的是建構時的維度（執行期維度回傳 `-1`）：`engine.getTensorShape("foo")` → `{3,-1,-1}`。
- 向 **execution context** 查詢才會得到實際維度：`context.getTensorShape("foo")` → `{3,150,250}`。
- 注意：`setInputShape` 的回傳值只代表該輸入與所設 profile 是否一致。全部輸入維度設完後，要查詢輸出 binding 的維度才能確認整個網路是否一致；若 `outDims.nbDims == -1`，代表輸入形狀不一致，應中止推論：

```cpp
nvinfer1::Dims outDims = context->getTensorShape("bar");
if (outDims.nbDims == -1) {
    gLogError << "Invalid network output, this might be caused by inconsistent input shapes." << std::endl;
    // 中止推論
}
```

- 若某維度 *k* 與資料相關（例如取決於 `INonZeroLayer` 的輸出），`outDims.d[k]` 會是 -1，請見 9.5。

## 9.2 命名維度（Named Dimensions）

常數維度與執行期維度皆可命名，有兩個好處：

- 錯誤訊息會用維度名稱（例如 `m`），比 `(#2 (SHAPE foo))` 易讀。
- **同名的維度視為相等**，有助 optimizer 產生更有效率的 engine，也能在執行期偵測維度不一致。例：兩個輸入維度為 `[n,10,m]` 與 `[n,13]`，optimizer 知道首維永遠相等，若誤用不同的 `n` 會報錯。常數與執行期維度只要永遠相等，也可共用同一名稱。

```cpp
tensor.setDimensionName(2, "m");   // 為第三維命名
tensor.getDimensionName(2);        // 回傳名稱，沒有則為 nullptr
```

```python
tensor.set_dimension_name(2, "m")
tensor.get_dimension_name(2)       # 沒有名稱則為 None
```

- 從 ONNX 匯入時，ONNX parser 會自動依 ONNX 檔案內的名稱設定維度名稱；因此若預期兩個動態維度在執行期相等，匯出 ONNX 時就要給它們相同名稱。

## 9.3 用 `IAssertionLayer` 表達維度限制

兩個動態維度不一定同名，但執行期保證滿足某種關係，告訴 TensorRT 可建出更有效率的 engine。兩種方式：

- 給相同名稱（見 9.2）。
- 使用 `IAssertionLayer`：更通用，可表達較複雜的關係。

例：tensor A 的第一維保證比 B 的第一維多 1：

```cpp
// 假設 A、B 為 ITensor*，n 為 INetworkDefinition&
auto shapeA = n.addShape(*A)->getOutput(0);
auto firstDimOfA = n.addSlice(*shapeA, Dims{1, {0}}, Dims{1, {1}}, Dims{1, {1}})->getOutput(0);
auto shapeB = n.addShape(*B)->getOutput(0);
auto firstDimOfB = n.addSlice(*shapeB, Dims{1, {0}}, Dims{1, {1}}, Dims{1, {1}})->getOutput(0);
static int32_t const oneStorage{1};
auto one = n.addConstant(Dims{1, {1}}, Weights{DataType::kINT32, &oneStorage, 1})->getOutput(0);
auto firstDimOfBPlus1 = n.addElementWise(*firstDimOfB, *one, ElementWiseOperation::kSUM)->getOutput(0);
auto areEqual = n.addElementWise(*firstDimOfA, *firstDimOfBPlus1, ElementWiseOperation::kEQUAL)->getOutput(0);
n.addAssertion(*areEqual, "oops");
```

```python
# 假設 a、b 為 ITensor，n 為 INetworkDefinition
shape_a = n.add_shape(a).get_output(0)
first_dim_of_a = n.add_slice(shape_a, (0, ), (1, ), (1, )).get_output(0)
shape_b = n.add_shape(b).get_output(0)
first_dim_of_b = n.add_slice(shape_b, (0, ), (1, ), (1, )).get_output(0)
one = n.add_constant((1, ), np.ones((1, ), dtype=np.int32)).get_output(0)
first_dim_of_b_plus_1 = n.add_elementwise(first_dim_of_b, one, trt.ElementWiseOperation.SUM).get_output(0)
are_equal = n.add_elementwise(first_dim_of_a, first_dim_of_b_plus_1, trt.ElementWiseOperation.EQUAL).get_output(0)
n.add_assertion(are_equal, "oops")
```

- 執行期若維度違反斷言，TensorRT 會丟出錯誤。

## 9.4 Optimization Profile

- optimization profile 描述每個網路輸入的維度範圍，以及 auto-tuner 用來最佳化的維度。使用執行期維度時，建構時**至少要建立一個** profile；多個 profile 的範圍可互斥或重疊。
- 例：profile 1 為 min `[3,100,200]`、max `[3,200,300]`、opt `[3,150,250]`；profile 2 為 min/opt/max `[3,200,100]`/`[3,250,250]`/`[3,300,400]`。
- 注意：不同 profile 的記憶體用量可能差很多（取決於 min/opt/max）；某些運算的 tactic 只適用 `MIN=OPT=MAX`，三者不同時該 tactic 會被停用。
- profile 定義的形狀必須是網路的合法輸入形狀。

```cpp
IOptimizationProfile* profile = builder.createOptimizationProfile();
profile->setDimensions("foo", OptProfileSelector::kMIN, Dims3(3,100,200));
profile->setDimensions("foo", OptProfileSelector::kOPT, Dims3(3,150,250));
profile->setDimensions("foo", OptProfileSelector::kMAX, Dims3(3,200,300));
config->addOptimizationProfile(profile);
```

```python
profile = builder.create_optimization_profile()
profile.set_shape("foo", (3, 100, 200), (3, 150, 250), (3, 200, 300))
config.add_optimization_profile(profile)
```

- 執行期必須先設定 profile，才能設定輸入維度。profile 依加入順序從 `0` 編號；**每個 execution context 必須使用獨立的 profile**。

```cpp
context.setOptimizationProfileAsync(0, stream);
```

```python
context.set_optimization_profile_async(0, stream)
```

- `stream` 應與之後 `enqueueV3()`（或 `enqueue()`、`enqueueV2()`）使用同一個 CUDA stream，確保 context 的執行在 profile 設定之後。
- 若 engine 有動態輸入，至少要設定一次 profile，且 profile index 不能被其他 execution context 使用、也不能已被銷毀；engine 的第一個 execution context 預設使用 profile 0。
- 可用 `setOptimizationProfileAsync()` 切換 profile，必須在目前 context 的 enqueue 作業完成後呼叫；多個 context 並行時，可切到先前使用、已被其他 context 釋放的 profile，以不同的動態輸入維度執行。
- `setOptimizationProfileAsync()` 取代已棄用的 `setOptimizationProfile()`；後者切換 profile 可能在之後的 enqueue 引發 GPU 記憶體複製，應改用前者。

## 9.5 動態形狀的輸出

輸出為動態形狀時，有幾種配置輸出記憶體的策略：

- 若輸出維度可由輸入維度算出：提供輸入 tensor 維度與 shape tensor I/O 後，用 `IExecutionContext::getTensorShape()` 取得輸出維度；可用 `IExecutionContext::inferShapes()` 檢查是否漏給必要資訊。
- 否則（或不確定輸出維度能否預先算出、或使用 `enqueueV3`），要為輸出關聯一個 `IOutputAllocator`：
  1. 繼承 `IOutputAllocator`。
  2. 覆寫 `reallocateOutput`（TensorRT 需要配置輸出記憶體時呼叫，例如 `INonZeroLayer` 的輸出在該 layer 執行前配置）與 `notifyShape`（TensorRT 得知輸出維度時呼叫）。

```cpp
class MyOutputAllocator : nvinfer1::IOutputAllocator
{
public:
    void* reallocateOutput(
        char const* tensorName, void* currentMemory,
        uint64_t size, uint64_t alignment) override
    {
        // 配置輸出並記住指標供之後使用
        outputPtr = /* 依策略而定 */;
        return outputPtr;
    }
    void notifyShape(char const* tensorName, Dims const& dims)
    {
        outputDims = dims;   // 記住輸出維度
    }
    Dims outputDims{};            // 儲存輸出維度
    void* outputPtr{nullptr};     // 配置失敗時為 nullptr
};
```

使用方式（概念）：對每個輸出，若位於 device 且維度含 -1，就建立 allocator 並 `setOutputAllocator`；維度已知則直接依大小配置 device 記憶體；位於 CPU 的輸出則配置 CPU 記憶體，最後 `setTensorAddress`。

```cpp
std::unordered_map<std::string, MyOutputAllocator> allocatorMap;
for (const char* name : /* 所有輸出名稱 */)
{
    Dims extent = context->getTensorShape(name);
    void* ptr;
    if (engine->getTensorLocation(name) == TensorLocation::kDEVICE)
    {
        if (/* extent.d 含 -1 */)
        {
            auto allocator = std::make_unique<MyOutputAllocator>();
            context->setOutputAllocator(name, allocator.get());
            allocatorMap.emplace(name, std::move(allocator));
        }
        else
        {
            ptr = /* 依 extent 與格式配置 device 記憶體 */;
        }
    }
    else
    {
        ptr = /* 依 extent 與格式配置 CPU 記憶體 */;
    }
    context->setTensorAddress(name, ptr);
}
```

實作 `reallocateOutput` 的五種策略：

| 策略 | 作法 |
|------|------|
| A | 延後到大小已知才配置；不呼叫 `setTensorAddress`（或傳 `nullptr`） |
| B | 依 `getMaxOutputSize` 回報的上限預先配置足夠記憶體，保證不會因輸出記憶體不足失敗，但上限可能大到無用 |
| C | 依經驗預先配置並用 `setTensorAddress` 告知；放不下時 `reallocateOutput` 回傳 `nullptr`，engine 會正常地失敗 |
| D | 同 C 預先配置，但放不下時回傳更大的緩衝區，視需要增加輸出緩衝區 |
| E | 同 A 延後配置，之後的呼叫盡量重複使用該配置，直到需要更大的緩衝區再像 D 一樣擴充 |

策略 E 的範例（`cudaMalloc` 失敗時 `outputPtr = nullptr`，engine 會正常失敗）：

```cpp
class FancyOutputAllocator : nvinfer1::IOutputAllocator
{
public:
    void* reallocateOutput(
        char const* tensorName, void* currentMemory,
        uint64_t size, uint64_t alignment) override
    {
        if (size > outputSize)
        {
            // 需要重新配置
            cudaFree(outputPtr);
            outputPtr = nullptr;
            outputSize = 0;
            if (cudaMalloc(&outputPtr, size) == cudaSuccess)
            {
                outputSize = size;
            }
        }
        return outputPtr;
    }
    void notifyShape(char const* tensorName, Dims const& dims)
    {
        outputDims = dims;
    }
    Dims outputDims{};
    void* outputPtr{nullptr};
    uint64_t outputSize{0};   // 已配置的大小
    ~FancyOutputAllocator() override { cudaFree(outputPtr); }
};
```

### 9.5.1 多個 optimization profile 時查詢 binding index

- 若使用 `enqueueV3`（而非已棄用的 `enqueueV2`）可略過本節，因為以名稱為基礎的方法（如 `setTensorAddress`）不需要 profile 後綴。
- 多 profile 的 engine 中，每個 profile 有各自的 binding index；第 *K* 個 profile 的 I/O tensor 名稱會附加 `[profile K]`。例：network 中名為 `"foo"` 的 tensor，在 profile 3 的 binding 名稱為 `"foo [profile 3]"`。
- 同理，用 `ICudaEngine::getBindingIndex(name)` 取得 K > 0 的 profile 的 index 時，要在名稱後加上 `"[profile K]"`，例如 `engine.getBindingIndex("foo [profile 3]")`。

---
上一篇：[[TRT1050-DG-Ch08-AccuracyConsiderations]]｜索引：[[tensorRT/v10.5.0/DeveloperGuide/_index|索引]]｜下一篇：[[TRT1050-DG-Ch10-ExtendingTensorRTWithCustomLayers]]
