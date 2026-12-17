---
title: TensorRT 10.5 範例解析 - sampleNamedDimensions
source: /opt/nvidia/TensorRT/samples/sampleNamedDimensions/sampleNamedDimensions.cpp
author: NVIDIA
published:
created: 2026-12-11
description: TensorRT sampleNamedDimensions範例，示範ONNX具名維度參數(named dimension)如何讓TensorRT強制多個輸入張量的動態維度在執行期必須相等
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/samples
tags:
  - TensorRT
  - tensorrt-10.5.0
  - sample-code
  - NamedDimensions
  - DynamicShapes
  - ONNX
---

# sampleNamedDimensions 原始碼解析

> 檔案：`sampleNamedDimensions.cpp`＋`README.md`。本篇示範 ONNX 模型的**具名維度參數**（named dimension parameter）概念：當 ONNX 模型中兩個不同輸入張量的某個動態維度被賦予**相同的名稱**（例如都叫 `n_rows`），代表這兩個維度在語意上必須相等，TensorRT 的最佳化設定檔（optimization profile）與執行期會據此強制檢查這項約束。

## 一、場景設計——Concat 層對具名維度的隱含約束

```
input0[n_rows, 8]    input1[n_rows, 8]
         \                /
          \              /
           ---Concat(axis=0)---
                    |
                output[2*n_rows, 8]
```
範例的合成 ONNX 模型只有一個 `Concat` 層，沿軸 0（列方向）拼接兩個輸入——理論上 `Concat` 只要求兩個輸入的**非拼接軸**維度相同（本例即第二維都是 8），對第零維（被拼接的軸）並無限制。但本範例中，ONNX 模型額外把兩個輸入的第零維都標記為**同一個具名維度 `n_rows`**——這代表模型作者（或轉換工具）額外聲明「這兩個輸入的列數在語意上應當相等」，即使 `Concat` 運算子本身不要求如此。TensorRT 必須尊重模型檔案中這項額外的具名維度約束。

## 二、`addOptimizationProfile()`——兩個輸入共用同一組維度範圍

```cpp
void SampleNamedDimensions::addOptimizationProfile(...)
{
    auto const input0ProfileDims = Dims2(mNamedDimension, mInputDims[0].d[1]);
    profile->setDimensions("input0", OptProfileSelector::kMIN, input0ProfileDims);
    profile->setDimensions("input0", OptProfileSelector::kMAX, input0ProfileDims);
    profile->setDimensions("input0", OptProfileSelector::kOPT, input0ProfileDims);

    auto input1ProfileDims = Dims2(mNamedDimension, mInputDims[1].d[1]);
    profile->setDimensions("input1", OptProfileSelector::kMIN, input1ProfileDims);
    profile->setDimensions("input1", OptProfileSelector::kMAX, input1ProfileDims);
    profile->setDimensions("input1", OptProfileSelector::kOPT, input1ProfileDims);
}
```
關鍵觀察：`input0ProfileDims`/`input1ProfileDims` 的第零維都使用**同一個變數** `mNamedDimension`（本例固定為 `2`，見 `sample.setNamedDimension(2)`），且 `kMIN`/`kMAX`/`kOPT` 三者都設成相同值（代表這個維度在本範例中固定為 2，不是真正動態）——README 說明 TensorRT 會檢查**具名維度在最佳化設定檔中的區間是否重疊**（若兩個輸入各自宣告不同的 `[kMIN, kMAX]` 區間但有重疊部分，仍視為合法；若完全不重疊則建構失敗），並在**執行期**進一步檢查兩者的實際數值是否相等（即使設定檔區間重疊，執行期傳入不相等的實際值仍會被拒絕）——這是 ONNX 具名維度約束在 TensorRT 動態形狀機制中具體落地的方式：靜態階段檢查區間相容性，執行期檢查數值相等性。

## 三、`verifyOutput()`——驗證 Concat 結果的正確性

```cpp
mInput0.insert(mInput0.end(), mInput1.begin(), mInput1.end());
for (int32_t i = 0; i < outputH * outputW; i++)
{
    auto const reference_value = i > outputSize / 2 ? mInput1[i - outputSize / 2] : mInput0[i];
    if (fabs(output[i] - reference_value) > std::numeric_limits<float>::epsilon()) return false;
}
```
驗證邏輯直接在 CPU 端把 `mInput0`/`mInput1` 兩個向量串接起來（`insert()`）模擬 `Concat` 沿軸 0 拼接的預期結果，再逐元素比對 TensorRT 引擎的實際輸出——用 `std::numeric_limits<float>::epsilon()` 作為浮點數比較的容許誤差（因為浮點運算不保證逐位元相同，需要一個極小的容許誤差範圍而非用 `==` 直接比較）。

## 四、與其他範例的關係

- 動態形狀/`IOptimizationProfile` 的基礎用法（`kMIN`/`kOPT`/`kMAX`，含真正可變動的維度範圍）見 [[TRT1050-SMP-03-DynamicReshape]]；本篇可視為該機制在「兩個輸入共享同一動態維度」情境下的延伸應用。
- ONNX 模型解析流程（`parser->parseFromFile()`）與基礎 MNIST 推論見後續 [[TRT1050-SMP-08-OnnxMNIST]]。

## 相關筆記

- [[TRT1050-SMP-03-DynamicReshape]]
