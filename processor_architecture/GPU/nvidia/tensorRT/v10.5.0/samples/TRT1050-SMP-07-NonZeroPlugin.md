---
title: TensorRT 10.5 範例解析 - sampleNonZeroPlugin
source: /opt/nvidia/TensorRT/samples/sampleNonZeroPlugin/sampleNonZeroPlugin.cpp
author: NVIDIA
published:
created: 2026-12-11
description: TensorRT sampleNonZeroPlugin範例，示範IPluginV3三介面實作資料相依輸出形狀(size tensor)，自訂NonZero外掛支援行/列優先輸出與FP16
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/samples
tags:
  - TensorRT
  - tensorrt-10.5.0
  - sample-code
  - PluginV3
  - CustomLayer
  - DataDependentShape
---

# sampleNonZeroPlugin 原始碼解析

> 檔案：`sampleNonZeroPlugin.cpp`＋`README.md`。本篇是 TensorRT 10.5 樣本中展示**自訂外掛（plugin）最完整**的一篇：實作 `NonZero` 運算子（找出張量中所有非零元素的座標），並且輸出形狀**不只依賴輸入形狀，還依賴輸入資料的實際內容**（非零元素個數在編譯期未知）——這需要 TensorRT 10.x 引入的 `IPluginV3` 系列介面才能表達，是舊版 `IPluginV2` 無法支援的全新能力。

## 一、`IPluginV3` 三介面分工——`Core`/`Build`/`Runtime`

```cpp
class NonZeroPlugin : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime
{
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override
    {
        if (type == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (type == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return static_cast<IPluginV3OneCore*>(this);
    }
};
```
`IPluginV3` 是新一代外掛介面的頂層標記介面，實際功能拆分成三個**能力介面**（capability interface），透過 `getCapabilityInterface()` 依請求的能力類型回傳對應的介面指標：
- **`IPluginV3OneCore`**：外掛的基本識別資訊（`getPluginName()`/`getPluginVersion()`/`getPluginNamespace()`），在建構與執行兩階段都會用到。
- **`IPluginV3OneBuild`**：只在**建構引擎時**使用的能力——形狀推導（`getOutputShapes()`）、格式/型別協商（`supportsFormatCombination()`/`getOutputDataTypes()`）、設定階段回呼（`configurePlugin()`）。
- **`IPluginV3OneRuntime`**：只在**執行期**使用的能力——實際計算（`enqueue()`）、形狀變化通知（`onShapeChange()`）、序列化（`getFieldsToSerialize()`）、資源情境綁定（`attachToContext()`）。

這種「依能力分治」的介面設計（取代 `IPluginV2` 單一巨大介面）讓 TensorRT 可以更精確地在不同階段（建構 vs 執行）只呼叫相關的方法，也讓外掛開發者的程式碼職責更清晰。

## 二、資料相依輸出形狀——`size tensor` 機制

```cpp
int32_t getOutputShapes(DimsExprs const* inputs, int32_t nbInputs, ..., IExprBuilder& exprBuilder) noexcept override
{
    outputs[0].nbDims = 2;
    auto upperBound = exprBuilder.operation(DimensionOperation::kPROD, *inputs[0].d[0], *inputs[0].d[1]);
    auto optValue = exprBuilder.operation(DimensionOperation::kFLOOR_DIV, *upperBound, *exprBuilder.constant(2));
    auto numNonZeroSizeTensor = exprBuilder.declareSizeTensor(1, *optValue, *upperBound);

    if (!mRowOrder) { outputs[0].d[0] = exprBuilder.constant(2); outputs[0].d[1] = numNonZeroSizeTensor; }
    else            { outputs[0].d[0] = numNonZeroSizeTensor; outputs[0].d[1] = exprBuilder.constant(2); }

    outputs[1].nbDims = 0; // size tensor 必須宣告為純量（0維）
    return 0;
}
```
這是本篇的核心機制。非零元素的個數 $K$ 在**編譯期（建構引擎時）完全未知**——它取決於執行期輸入資料的實際內容，而不只是輸入的形狀（$R\times C$ 是已知的，但有多少個元素非零則不知道）。TensorRT 用**size tensor**（大小張量）這個特殊概念解決這類資料相依形狀問題：
1. `IExprBuilder::operation(DimensionOperation::kPROD, ...)`——用符號運算式表達「輸入總元素數」作為這個未知維度的**上界**（最壞情況：所有元素都非零）。
2. `DimensionOperation::kFLOOR_DIV` 除以 2——估計一個合理的**最佳值**（假設平均而言約一半元素非零，這只是給建構器優化參考用的估計值，不影響正確性）。
3. `exprBuilder.declareSizeTensor(1, optValue, upperBound)`——**宣告**一個 size tensor，放在輸出索引 1 的位置，其數值範圍是 `[optValue估計值, upperBound上界]`（注意這裡的語意與一般維度的 kMIN/kMAX 不同，是宣告一個會在執行期動態計算出確切數值的純量輸出）。
4. 第一個輸出（非零索引清單）的其中一維，直接設成這個 `numNonZeroSizeTensor`——意即「這個維度的實際大小，要等執行期 `enqueue()` 算出來的 size tensor 數值才知道」。
5. `outputs[1].nbDims = 0`——size tensor 本身必須宣告為 0 維（純量），因為它本身只是一個「數值」（非零元素總數），不是張量形狀的一部分。

這套機制是 `IPluginV3OneBuild` 相對 `IPluginV2` 最關鍵的新增能力：讓外掛的輸出形狀可以**部分由執行期資料決定**，而非只能由輸入形狀的符號運算推導，這類運算子（`NonZero`、`Unique`、`Where` 等 ONNX 運算子家族）若無此機制就無法在 TensorRT 中被原生支援。

## 三、`rowOrder` 屬性——同一外掛的兩種輸出排列

```cpp
if (!mRowOrder) { outputs[0].d[0] = exprBuilder.constant(2); outputs[0].d[1] = numNonZeroSizeTensor; }  // 2×K：行優先的轉置，實際是列優先存放
else            { outputs[0].d[0] = numNonZeroSizeTensor; outputs[0].d[1] = exprBuilder.constant(2); }   // K×2：每個非零元素佔一列 [row, col]
```
`rowOrder`（一個外掛屬性，透過 `PluginField` 在建構時傳入）決定輸出排列：`true`（預設）輸出形狀 $K\times2$（每一列是一個 `[row, col]` 座標對）；`false` 輸出形狀 $2\times K$（第一列全是所有非零元素的 row 座標，第二列全是 col 座標，即「轉置」排列）。`enqueue()` 中對應地分兩種核心呼叫路徑（見下）。

## 四、`enqueue()`——列優先與行優先的不同計算策略

```cpp
if (!mRowOrder)
{
    // 欄優先輸出需要先知道非零元素總數，才能把索引寫到正確位置，因此核心要跑兩次：
    // 第一次只計算總數（寫入 workspace），第二次才真正寫入索引
    cudaMemsetAsync(workspace, 0, sizeof(int32_t), stream);
    nonZeroIndicesHelper(type, inputs[0], nullptr, workspace, 0, R, C, mRowOrder, stream);
    nonZeroIndicesHelper(type, inputs[0], outputs[0], outputs[1], workspace, R, C, mRowOrder, stream);
}
else
{
    nonZeroIndicesHelper(type, inputs[0], outputs[0], outputs[1], 0, R, C, mRowOrder, stream);
}
```
這段程式碼解釋了為什麼欄優先（column-major，`!mRowOrder`）輸出需要**呼叫核心函式兩次**：列優先輸出可以邊掃描邊往輸出陣列的「下一個空位」寫入（類似 stream compaction，每找到一個非零元素就往輸出尾端追加），但欄優先輸出需要先知道**總數 K**，才能把第 `i` 個非零元素的 row 座標寫到 `outputs[0][i]`、col 座標寫到 `outputs[0][K+i]`（因為兩種座標分屬輸出陣列的前後兩段，若不事先知道 K，就不知道「後半段」從哪裡開始）——因此第一次呼叫只統計總數（`indices` 參數傳 `nullptr`，只填 `count`），第二次才真正帶著已知的 `K`（透過 `workspace` 傳入）寫入索引。這是一個典型的「**兩階段掃描**」（two-pass）GPU 演算法模式：先統計、再寫入，常見於需要先知道輸出位置才能平行寫入的場景。

## 五、`getWorkspaceSize()`——為兩階段演算法保留暫存空間

```cpp
size_t getWorkspaceSize(...) const noexcept override { return sizeof(int32_t); }
```
`workspace` 只需要一個 `int32_t` 的大小——正好用來在欄優先模式下暫存第一階段算出的非零元素總數，供第二階段使用（見上一節）。

## 六、`IPluginCreatorV3One`——外掛的註冊與建立工廠

```cpp
class NonZeroPluginCreator : public nvinfer1::IPluginCreatorV3One
{
    IPluginV3* createPlugin(char const* name, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept override
    {
        bool rowOrder{true};
        for (...) { if (strcmp(fieldName, "rowOrder") == 0) rowOrder = *static_cast<bool const*>(fc->fields[i].data); }
        return new NonZeroPlugin(rowOrder);
    }
};
...
auto pluginCreator = std::make_unique<NonZeroPluginCreator>();
getPluginRegistry()->registerCreator(*pluginCreator.get(), "");
```
與 `IPluginV2` 系列相同，`IPluginV3` 外掛也需要搭配一個對應的 Creator 類別（`IPluginCreatorV3One`）向 TensorRT 的全域 `PluginRegistry` **註冊**，之後才能透過 `getPluginRegistry()->getCreator("NonZeroPlugin", "0", "")` 查找並用 `createPlugin()` 依屬性集合（`PluginFieldCollection`，本例僅含 `rowOrder` 一個欄位）建立外掛實例——`TensorRTPhase phase` 參數（`kBUILD` vs 執行期）讓同一個 Creator 可以依不同階段建立行為略有差異的外掛實例。

## 七、`network->addPluginV3()`——將外掛插入網路

```cpp
auto pluginNonZeroLayer = network->addPluginV3(inputsVec.data(), inputsVec.size(), nullptr, 0, *plugin);
pluginNonZeroLayer->getOutput(0)->setName("Output0");
pluginNonZeroLayer->getOutput(1)->setName("Output1");
network->markOutput(*(pluginNonZeroLayer->getOutput(0)));
network->markOutput(*(pluginNonZeroLayer->getOutput(1)));
```
`addPluginV3()`（對應舊版 `addPluginV2()`）是把一個 `IPluginV3` 外掛實例插入網路定義的 API，兩個輸出（非零索引清單、非零元素總數）都需要 `markOutput()` 明確標記為網路輸出（因為 `count` size tensor 本身雖然只是輔助資訊，但執行期需要靠它才能知道索引輸出的實際有效長度）。

## 八、`infer()` 的緩衝區配置——`ioVolumes` 手動指定上限

```cpp
std::vector<int64_t> ioVolumes = {mInputDims.d[0] * mInputDims.d[1], mInputDims.d[0] * mInputDims.d[1] * 2, 1};
samplesCommon::BufferManager buffers(mEngine, ioVolumes);
```
由於輸出形狀資料相依、引擎本身無法得知確切大小，`BufferManager` 無法像一般靜態形狀那樣自動從引擎詢問緩衝區大小，必須由使用者**手動指定足夠大的上限**（`ioVolumes`：輸入大小、輸出索引緩衝區上限設為輸入元素總數的 2 倍——對應 `getOutputShapes()` 中宣告的 `upperBound`、size tensor 本身恆為 1）——這點與一般靜態或動態形狀範例（[[TRT1050-SMP-03-DynamicReshape]]）用引擎查詢自動配置緩衝區的做法形成對比，是資料相依形狀外掛在應用端需要額外注意的實務細節。

## 九、與其他範例的關係

- 動態形狀/`IExprBuilder`/`DimensionOperation` 的基礎符號運算概念見 [[TRT1050-SMP-03-DynamicReshape]]（該範例用於一般輸入形狀推導，本篇進一步擴充到資料相依形狀）。
- ONNX 標準 MNIST 推論流程（本篇讀取相同的 MNIST PGM 測試圖片）見後續 [[TRT1050-SMP-08-OnnxMNIST]]。

## 相關筆記

- [[TRT1050-SMP-03-DynamicReshape]]
