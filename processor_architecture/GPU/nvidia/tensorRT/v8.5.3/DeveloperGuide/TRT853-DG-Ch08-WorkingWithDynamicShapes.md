---
title: TensorRT 8.5.3 Developer Guide Ch08 - Working with Dynamic Shapes
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/pdf/TensorRT-Developer-Guide.pdf
author: NVIDIA Corporation
published: 2024-04-01
created: 2026-12-12
description: TensorRT 8.5.3 Developer Guide第8章：動態形狀、命名維度、Optimization Profile設定與動態輸出配置策略。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/DeveloperGuide
tags:
  - TensorRT
  - 動態形狀
  - OptimizationProfile
  - developer-guide
  - v8-5-3
---

# Ch08 Working with Dynamic Shapes

> 官方 PDF：`TensorRT-Developer-Guide.pdf`（PG-08540-001_v8.5.3）；章號與官方一致。本篇取代舊版非前綴的 `Ch9-Working-with-Dynamic-Shapes.md`（舊章號有誤）。

相關筆記：[[tensorRT]]、[[TRT853-DG-Ch03-TheCppAPI]]、[[TRT853-DG-Ch04-ThePythonAPI]]

## 8.1 概覽

Dynamic Shapes 是把部分或全部 tensor 維度延後到執行期才指定的能力，C++ 與 Python 介面皆可用。

建構步驟：

1. network definition 必須用 explicit batch（`kEXPLICIT_BATCH`）。
2. 執行期才決定的維度以 `-1` 當佔位符。
3. 建構時指定一個以上的 **optimization profile**，說明允許範圍與 auto-tuner 要最佳化的維度。
4. 使用 engine：建立 context → 設定對應 profile → 設定輸入維度 → enqueue。

## 8.2 指定執行期維度

```cpp
networkDefinition.addInput("foo", DataType::kFLOAT, Dims3(3, -1, -1));
```

```python
network_definition.add_input("foo", trt.float32, (3, -1, -1))
```

設定輸入維度（TRT 8.5 用 binding index 為基礎的 API）：

```cpp
context->setBindingDimensions(inputIdx, Dims{3, {3, 150, 250}});
assert(context->allInputDimensionsSpecified());
```

```python
context.set_binding_shape(input_idx, (3, 150, 250))
assert context.all_binding_shapes_specified
```

- 向 **engine** 查詢維度得到建構時的維度（執行期維度回傳 `-1`）；向 **context** 查詢才會得到實際維度。

## 8.3 Optimization Profile

每個 profile 定義每個輸入的三組形狀：

| 鍵值 | 說明 |
|------|------|
| `kMIN` | 允許的最小形狀 |
| `kOPT` | 建立 engine 時用來最佳化的形狀（決定 kernel 選擇） |
| `kMAX` | 允許的最大形狀 |

```cpp
IOptimizationProfile* profile = builder->createOptimizationProfile();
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

- ⚠️ 不同 profile 的記憶體用量可能差很多；某些運算的 tactic 只適用 `MIN=OPT=MAX`。
- 執行期需先選定 profile 才能設定輸入維度：

```cpp
context->setOptimizationProfileAsync(0, stream);
```

```python
context.set_optimization_profile_async(0, stream)
```

- `stream` 應與之後 `enqueueV2()` 使用同一個 CUDA stream；**每個 execution context 必須使用獨立的 profile**。
- 8.5 仍保留已棄用的 `setOptimizationProfile()`（同步切換），建議改用非同步版本避免額外 GPU 記憶體複製。

## 8.4 命名維度（Named Dimensions）

- 常數與執行期維度皆可命名；同名維度視為相等，有助 optimizer 產生更有效率的 engine，也能在執行期偵測維度不一致。

```cpp
tensor.setDimensionName(2, "m");
```

```python
tensor.set_dimension_name(2, "m")
```

- 從 ONNX 匯入時，parser 會依 ONNX 檔內名稱自動設定維度名稱。

## 8.5 動態形狀的輸出

- 若輸出維度可由輸入維度算出：設完輸入維度後，查詢 `context->getBindingDimensions(outputIdx)` 取得輸出維度；若回傳含 `-1`，代表輸入形狀不一致或該維度資料相依（如 `INonZeroLayer` 的輸出）。
- 資料相依形狀（data-dependent shape）的輸出大小無法在 enqueue 前預知，需配置足夠上限的緩衝區，或在 8.5 的 API 下以保守的靜態上限預先配置。

## 8.6 多個 optimization profile 時的 binding index

- 多 profile 的 engine 中，每個 profile 有各自的 binding index；第 *K* 個 profile 的 I/O tensor 名稱會附加 `[profile K]`。例：`"foo"` 在 profile 3 的 binding 名稱為 `"foo [profile 3]"`。
- 用 `ICudaEngine::getBindingIndex(name)` 取得 K > 0 的 profile index 時，名稱需加上 `"[profile K]"`。

## 相關筆記

- [[TRT853-DG-Ch06-AdvancedTopics]]
- [[TRT853-DG-Ch09-ExtendingTensorRTWithCustomLayers]]
