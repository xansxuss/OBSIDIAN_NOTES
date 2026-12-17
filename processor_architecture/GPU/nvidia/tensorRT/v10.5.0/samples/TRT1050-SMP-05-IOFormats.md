---
title: TensorRT 10.5 範例解析 - sampleIOFormats
source: /opt/nvidia/TensorRT/samples/sampleIOFormats/sampleIOFormats.cpp
author: NVIDIA
published:
created: 2026-12-11
description: TensorRT sampleIOFormats範例，示範setAllowedFormats()指定張量記憶體佈局(kLINEAR/kCHW2/kCHW4/kCHW32/kHWC8)並以位元旗標組合FP16/INT8格式
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/samples
tags:
  - TensorRT
  - tensorrt-10.5.0
  - sample-code
  - IOFormats
  - TensorFormat
---

# sampleIOFormats 原始碼解析

> 檔案：`sampleIOFormats.cpp`＋`README.md`。本篇示範 TensorRT 如何讓使用者**明確指定輸入/輸出張量在記憶體中的實際佈局格式**（而非只關心邏輯上的 shape），這對於需要與外部硬體（如影像訊號處理器、攝影機 ISP）或特定記憶體佈局（如 NHWC vs NCHW）的上下游系統對接時尤其重要。

## 一、`TensorFormat`——張量記憶體佈局列舉

TensorRT 的張量除了邏輯維度（NCHW 的 N/C/H/W）外，在記憶體中實際排列的方式也可以有多種變形，`TensorFormat` 列舉涵蓋的本篇用到的幾種：
- **`kLINEAR`**：標準 NCHW 連續佈局（最常見的預設格式）。
- **`kCHW2`**：通道維度每 2 個一組向量化打包（例如 FP16 常搭配此格式以利用硬體的半精度向量運算單元）。
- **`kCHW4`**：通道維度每 4 個一組打包（INT8 常搭配使用）。
- **`kCHW32`**：通道維度每 32 個一組打包（INT8 在特定硬體上可能更有效率的佈局）。
- **`kHWC8`**：**通道維度放在最內層**（而非 CHW 的通道在外層），每 8 個通道一組打包——這是 NHWC 系列佈局之一，常見於影像處理 pipeline（攝影機原始資料通常是 interleaved 的 HWC 格式）。

## 二、`BufferDesc`——手動計算每種格式的實際記憶體排列大小

```cpp
BufferDesc(nvinfer1::Dims dims, int32_t dataWidth, TensorFormat format)
{
    if (format == TensorFormat::kLINEAR) { ...dims[4] = 1; }
    else if (format == TensorFormat::kCHW2) { dims[1] = divUp(dims.d[1], 2); ...dims[4] = 2; scalarPerVector = 2; }
    else if (format == TensorFormat::kHWC8) { dims[1] = dims.d[2]; dims[2] = dims.d[3]; dims[3] = divUp(dims.d[1], 8) * 8; ...channelPivot = true; }
    ...
}
```
這個輔助類別手動計算每種向量化格式實際佔用的記憶體大小——例如 `kCHW2` 把通道數 `C` 無條件進位除以 2（`divUp(C, 2)`，因為向量化打包時不滿一組的部分仍要佔用一整組空間，`divUp` 是無條件進位整數除法），再乘以向量寬度 2；`kHWC8` 則把維度順序本身重新排列（`channelPivot = true` 標記），對應其「通道在最內層」的佈局特性——這段手動計算邏輯清楚展示了向量化格式與線性格式在記憶體用量與排列上的具體差異，對於需要自行配置輸入/輸出緩衝區（而非透過 TensorRT 自動配置的場景）是必要的理解。

## 三、`setAllowedFormats()`——用位元旗標組合指定允許的格式

```cpp
network->getInput(0)->setAllowedFormats(static_cast<TensorFormats>(1 << static_cast<int32_t>(mTensorFormat)));
network->getOutput(0)->setAllowedFormats(1U << static_cast<int32_t>(TensorFormat::kLINEAR));
```
`setAllowedFormats()` 接受的是一個**位元遮罩**（`TensorFormats` 型別，每一個位元對應一種 `TensorFormat` 列舉值），本篇用 `1 << static_cast<int32_t>(format)` 把單一列舉值轉換成對應的位元旗標——這個設計讓使用者可以用 `|`（位元或）組合多個允許的格式（例如 `(1<<kLINEAR) | (1<<kCHW4)` 代表兩種格式都接受，交由 TensorRT 建構器自行挑選效能最佳者），本篇每次只設定單一位元，即嚴格要求輸入張量必須是該特定格式。

## 四、FP16/INT8 格式測試矩陣——`DataType`×`TensorFormat` 交叉驗證

```cpp
std::vector<TypeSpec> fp16TypeSpec = {
    TypeSpec{DataType::kHALF, TensorFormat::kLINEAR, "kLINEAR"},
    TypeSpec{DataType::kHALF, TensorFormat::kCHW2, "kCHW2"},
    TypeSpec{DataType::kHALF, TensorFormat::kHWC8, "kHWC8"},
};
std::vector<TypeSpec> int8TypeSpec = {
    TypeSpec{DataType::kINT8, TensorFormat::kLINEAR, "kLINEAR"},
    TypeSpec{DataType::kINT8, TensorFormat::kCHW4, "kCHW4"},
    TypeSpec{DataType::kINT8, TensorFormat::kCHW32, "kCHW32"},
};
```
`main()` 分別對 FP16 與 INT8 精度各測試三種合理的格式組合（每種精度搭配其硬體上常見的向量化格式），每個組合都重新呼叫 `sample.build(dataWidth)` 重建引擎並 `sample.verify(spec)` 驗證——這種「資料型別與記憶體格式交叉測試」的矩陣設計，展示了 TensorRT 引擎建構時型別與格式是兩個獨立但互相影響的維度，使用者需要依照目標硬體平台實際支援的組合逐一驗證。

## 五、`verify()`——引擎查詢 API 反向驗證

```cpp
bool SampleIOFormats::verify(TypeSpec const& spec)
{
    if (!verifyType(mEngine->getTensorDataType(inputName), spec.dtype)) return false;
    if (!verifyFormat(std::string(mEngine->getTensorFormatDesc(inputName)), spec.formatName)) return false;
    ...
}
```
`ICudaEngine::getTensorDataType()`/`getTensorFormatDesc()` 讓使用者在引擎建構完成後，**查詢引擎實際採用的資料型別與格式描述字串**，用來驗證 `setType()`/`setAllowedFormats()` 的設定確實生效（而非被 TensorRT 建構器因效能考量自動改用其他相容格式）——這是 API 層級「設定後查詢驗證」的標準模式，在任何需要確保引擎 I/O 規格符合外部系統預期的場景中都適用。

## 六、與其他範例的關係

- `setType()`/`setAllowedFormats()` 搭配手動 `ITensor::setDynamicRange()` 的 INT8 情境見 [[TRT1050-SMP-04-INT8API]]。
- 基礎 ONNX MNIST 推論流程見後續 [[TRT1050-SMP-08-OnnxMNIST]]。

## 相關筆記

- [[TRT1050-SMP-04-INT8API]]
