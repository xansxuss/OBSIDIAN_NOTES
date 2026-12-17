---
title: TensorRT 10.5.0 Developer Guide Ch07 - Working with Quantized Types
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#working-with-int8
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Developer Guide 第 7 章：INT8、FP8、INT4 量化、隱式與顯式量化、校正、Q/DQ 處理與放置建議。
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

# 7. Working with Quantized Types

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#working-with-int8>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Developer-Guide.pdf` 未能取得（官方站已移除舊版，Wayback 無完整存檔），故此資料夾無 PDF。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]、[[TensorRT_reference]]

## 本章重點

說明 TensorRT 如何用低精度型別（INT8、FP8、INT4）表示量化後的浮點值：量化流程、隱式與顯式量化、量化公式與粒度、動態範圍 API、校正（calibration）、Q/DQ 網路的處理與放置建議。

## 7.1 量化簡介

- 採**對稱量化（symmetric）**：量化值以有號 INT8、FP8E4M3（簡稱 FP8）或有號 INT4 表示；反量化只是乘上 scale。反方向的量化則是乘上 scale 的倒數，再做截斷（clamp）並捨入（整數）或轉型（FP8）。
- INT8 與 FP8 同時量化 activation 與權重；INT4 僅支援**只量化權重（weight-only quantization）**。

### 7.1.1 量化流程

- **訓練後量化（PTQ, Post-Training Quantization）**：訓練完成後求 scale。TensorRT 提供稱為**校正（calibration）**的 PTQ 流程：用代表性輸入資料執行網路，量測各 activation tensor 的值分佈，再據此估計每個 tensor 的 scale。
- **量化感知訓練（QAT, Quantization-Aware Training）**：訓練時用 fake-quantization 模擬量化與反量化來計算 scale，讓訓練過程補償量化造成的影響。
- TensorRT 的 Quantization Toolkit 是 PyTorch 函式庫，協助產出可被 TensorRT 最佳化的 QAT 模型；它的 PTQ 流程也能在 PyTorch 做 PTQ 並匯出 ONNX。

### 7.1.2 顯式與隱式量化

- **隱式量化已棄用**，建議用 Quantization Toolkit 產生顯式量化模型。兩種方式互斥，差別在於是否要自己明確控制量化，還是讓 TensorRT builder 決定量化哪些運算與 tensor。
- 隱式量化只支援 INT8，且不能與強型別並用（強型別不做自動型別調校，而 activation 轉進轉出 INT8 的唯一方法是 Q/DQ 運算子）。
- 網路中有 `QuantizeLayer` 與 `DequantizeLayer` 時，TensorRT 使用顯式量化模式；沒有 Q/DQ layer 且 builder 啟用 INT8 時，使用隱式量化模式。
- **隱式量化網路**：每個可能被量化的 activation tensor 有一個 scale，來自校正或 `setDynamicRange`；TensorRT 決定量化該 tensor 時才使用。處理時把模型視為浮點模型做圖最佳化，並「伺機」用 INT8 縮短執行時間：某 layer 用 INT8 較快且輸入輸出有 scale 時，指派 INT8 kernel，否則指派高精度浮點（FP32、FP16、BF16）kernel；需要高精度時用 `Layer::setOutputType` 與 `Layer::setPrecision` 指定。
- **顯式量化網路**：量化與反量化以 `IQuantizeLayer`、`IDequantizeLayer` 節點（合稱 Q/DQ）明確表示。它精確指定在何處轉換，optimizer 只做模型語意要求的轉換，即使多加轉換能提高精度（例如選 FP16 實作而非量化實作），或增減轉換能讓 engine 更快，也不會擅自調整。
- ONNX 使用顯式量化表示：PyTorch / TensorFlow 匯出 ONNX 時，框架圖中的每個 fake-quantization 運算會匯出成 Q 加 DQ。TensorRT 保留這些 layer 的語意，所以精度會非常接近框架中的結果；最佳化保留量化 / 反量化的算術語意，但可能改變浮點運算順序，因此結果不會位元層級一致。
- TensorRT 的 PTQ 能力產生的是隱式量化的 calibration cache；而在框架內做 QAT 或 PTQ 再匯出 ONNX，則得到顯式量化模型。

| 比較項目 | 隱式量化（已棄用） | 顯式量化 |
|----------|--------------------|----------|
| 支援的量化型別 | INT8 | INT8、FP8、INT4 |
| 使用者對精度的控制 | 全域 builder 旗標與逐層精度 API | 直接寫在模型中 |
| API | 模型 + scale（動態範圍 API），或模型 + 校正資料 | 含 Q/DQ layer 的模型 |
| 量化 scale | 權重：TensorRT 內部設定，逐通道量化，INT8 範圍 [-127, 127]；Activation：校正或使用者指定，逐 tensor 量化，INT8 範圍 [-128, 127] | 權重與 activation 都由 Q/DQ ONNX 運算子指定；INT8 範圍 [-128, 127]、FP8 範圍 [-448, 448]、INT4 範圍 [-8, 7]；activation 逐 tensor，權重可逐 tensor、逐通道或區塊量化 |

- 延伸閱讀：Integer Quantization for Deep Learning Inference（原理與實證）、FP8 Formats for Deep Learning。

### 7.1.3 量化公式

給定 scale `s`：

- **INT8**：`x_q = roundWithTiesToEven(clip(x / s, -128, 127))`，反量化 `x = x_q * s`。
  - 顯式量化由你選擇所有 scale；隱式量化則用 TensorRT 的校正演算法設定 activation scale，權重 scale 為 `s = max(abs(x_min_ch), abs(x_max_ch)) / 127`（`x_min_ch`、`x_max_ch` 為權重 tensor 在該通道的最小、最大值）。
- **FP8**（E4M3）：只支援顯式量化，scale 由你決定：`x_q = roundWithTiesToEven(clip(x / s, -448, 448))`，`s` 用 16 或 32 位元浮點表示。
- **INT4**：只支援顯式量化，且僅用於 weight-only quantization：`x_q = roundWithTiesToEven(clip(x / s, -8, 7))`。
- 同一個網路**不可同時使用 FP8 與 INT8**。

### 7.1.4 量化粒度

| 模式 | 說明 |
|------|------|
| 逐 tensor（per-tensor） | 整個 tensor 用單一 scale（純量） |
| 逐通道（per-channel） | 沿指定軸廣播一個 scale tensor；CNN 通常是通道軸 |
| 區塊（block） | 沿單一維度把 tensor 切成固定大小的 1 維區塊，每個區塊一個 scale |

- scale 必須全為正的高精度浮點係數（FP32、FP16 或 BF16）；捨入方式為 round-to-nearest ties-to-even，並截斷到有效範圍（INT8 [-128, 127]、FP8 [-448, 448]、INT4 [-8, 7]）。
- 顯式量化：activation 只能逐 tensor 量化，權重可用任一模式。隱式量化：TensorRT 在最佳化 engine 時量化權重，只用逐通道；會量化 convolution、deconvolution、fully connected，以及第二個輸入為常數且兩個輸入矩陣皆為 2D 的 MatMul。
- 卷積做逐通道量化時，量化軸必須是輸出通道軸。以 2D 卷積權重 `KCRS` 表示，`K` 為輸出通道軸，量化可描述如下；scale 是與量化軸等長的向量：

```text
For each k in K:
    For each c in C:
        For each r in R:
            For each s in S:
                output[k,c,r,s] := clamp(round(input[k,c,r,s] / scale[k]))
# 反量化：output[k,c,r,s] := input[k,c,r,s] * scale[k]
```

- **區塊量化**：元素分成 1 維區塊，同一區塊共用 scale；**只支援 INT4 的 2D weight-only quantization（WoQ）**。scale tensor 的維度與資料 tensor 相同，只有切塊的那一軸（blocking axis）不同。例：2D 權重 `RS`，以 R（維度 0）為切塊軸、區塊大小 B，scale 為 (R//B, S) 的 2D 陣列：

```text
For each r in R:
    For each s in S:
        output[r,s] = clamp(round(input[r,s] / scale[r//B, s]))
# 反量化：output[r,s] = input[r,s] * scale[r//B, s]
```

## 7.2 設定動態範圍

- 動態範圍 API 只適用於 INT8 量化，用來支援「scale 由 TensorRT 之外算好」的隱式量化。
- 以最小、最大值設定 tensor 的動態範圍；因為目前只支援對稱範圍，scale 以 `max(abs(min_float), abs(max_float))` 計算。注意 `abs(min) != abs(max)` 時，實際使用的動態範圍會比設定的大，可能增加捨入誤差。

```cpp
tensor->setDynamicRange(min_float, max_float);
```

```python
tensor.dynamic_range = (min_float, max_float)
```

- 範例見 `sampleINT8API`（C++）。

## 7.3 用校正做訓練後量化（PTQ）

- 本節說明的是**已棄用的 API**，建議改用顯式量化。校正只適用於 INT8。
- PTQ 時，TensorRT 為網路中每個 tensor 計算 scale；此程序稱為校正，需要你提供代表性輸入資料，讓 TensorRT 執行網路並蒐集各 activation tensor 的統計。所需資料量依應用而定，實驗顯示校正 ImageNet 分類網路約 500 張影像就夠。
- 決定最佳 scale 並非精確科學，需要在兩種誤差間取捨：**離散化誤差**（每個量化值代表的範圍越大越大）與**截斷誤差**（超出可表示範圍的值被截斷）。因此提供了多種 calibrator：
  - `IInt8EntropyCalibrator2`：熵校正，選擇使量化 tensor 資訊量最佳的 scale，通常能抑制分佈中的離群值。是目前建議的熵校正器，**DLA 必須使用**；預設在 layer 融合之前校正；校正的 batch size 會影響結果；建議用於 CNN 網路。
  - `IInt8MinMaxCalibrator`：用 activation 分佈的整個範圍決定 scale，似乎對 NLP 任務較好；預設在融合前校正；建議用於 NVIDIA BERT 這類網路。
  - `IInt8EntropyCalibrator`：原始的熵校正器，比 `LegacyCalibrator` 簡單、通常結果更好；batch size 會影響結果；預設在融合後校正。
  - `IInt8LegacyCalibrator`：為相容 TensorRT 2.0 EA，需要使用者調整參數，是其他校正器結果不佳時的備案；預設在融合後校正；可客製成百分位最大值（例如 99.99% percentile max，在 NVIDIA BERT 與 NeMo ASR 的 QuartzNet 上觀察到精度最好）。
- 校正 batch size 對 `IInt8EntropyCalibrator2` 與 `IInt8EntropyCalibrator` 的截斷誤差也有影響：用多個小 batch 校正可能降低直方圖解析度、得到不佳的 scale。每個校正步驟 TensorRT 都會更新各 activation tensor 的直方圖；遇到超出目前直方圖最大值的值，就把範圍以 2 的次方放大。除非最後一步才重新配置直方圖，否則效果都不錯。
- 建 INT8 engine 時 builder 的步驟：
  1. 建 32 位元 engine，在校正資料集上執行，記錄每個 tensor 的 activation 值分佈直方圖。
  2. 由直方圖建出 calibration table，提供每個 tensor 的 scale。
  3. 由 calibration table 與 network definition 建 INT8 engine。
- 校正可能很慢，所以步驟 2 的輸出（calibration table）可快取重用，所有 calibrator 都支援；校正前 TensorRT 會詢問 calibrator 是否有快取資料（以指標與長度傳遞），有就直接進入步驟 3。
- 只要校正在 layer 融合**之前**做（使用 `IInt8EntropyCalibrator2`、`IInt8MinMaxCalibrator`，或設了 `QuantizationFlag::kCALIBRATE_BEFORE_FUSION`），calibration cache 就可跨裝置攜帶，例如在獨立 GPU 機器建好 table，再用在嵌入式平台。不同平台或裝置的融合不保證一致，所以融合後校正的 cache 不一定可攜。
- TensorRT 也必須量化權重並量化 activation：使用對稱量化，scale 取權重 tensor 的最大絕對值；convolution、deconvolution、fully connected 權重逐通道。
- 注意：builder 設為 INT8 I/O 時，TensorRT 仍預期校正資料是 FP32；可把 INT8 校正資料轉成 FP32，並確保值在 [-128.0F, 127.0F]，才能無損轉回 INT8。
- INT8 校正可與動態範圍 API 並用，手動設定的動態範圍會覆蓋校正產生的。
- 校正是**決定性**的：同裝置、相同輸入、相同順序，產生的 scale 一致；同裝置、同 batch size、相同校正輸入產生的 cache 資料位元層級相同；不同裝置、batch size 或輸入則不保證位元一致。

### 7.3.1 C++ 做 INT8 校正

- 必須實作 `IInt8Calibrator` 介面。builder 的呼叫順序：先呼叫 `getBatchSize()` 取得預期的輸入 batch 大小；再反覆呼叫 `getBatch()` 取得輸入，每個 batch 必須剛好等於 `getBatchSize()`，沒有更多資料時 `getBatch()` 必須回傳 `false`。
- 實作完成後設定給 builder：

```cpp
config->setInt8Calibrator(calibrator.get());
```

- 實作 `writeCalibrationCache()` 與 `readCalibrationCache()` 以快取 calibration table。

### 7.3.2 Python 做校正

```python
import tensorrt as trt

# 校正資料集：像驗證資料集一樣的一組輸入檔，必須能代表整體推論資料；
# 要讓 TensorRT 使用，需建立 batchstream 物件來設定 calibrator
NUM_IMAGES_PER_BATCH = 5
batchstream = ImageBatchStream(NUM_IMAGES_PER_BATCH, calibration_files)

# 以輸入節點名稱與 batch stream 建立 calibrator
Int8_calibrator = EntropyCalibrator(["input_node_name"], batchstream)

# 啟用 INT8 模式並設定 calibrator
config.set_flag(trt.BuilderFlag.INT8)
config.int8_calibrator = Int8_calibrator
```

### 7.3.3 降低量化雜訊

- 對隱式量化的網路，TensorRT 會讓靠近網路輸出的部分 layer 以 FP32 執行（即使有 INT8 實作），以降低輸出的量化雜訊。啟發式（heuristic）是設法讓 INT8 量化平滑：累加多個量化值的「平滑 layer」包括輸出前的 convolution、deconvolution、fully connected、matrix multiplication。例：網路由一連串（convolution + activation + shuffle）子圖組成、輸出型別為 FP32，最後一個 convolution 就會輸出 FP32 精度，即使允許 INT8 且更快。
- 不適用此啟發式的情況：網路輸出型別是 INT8；從最後一個平滑 layer（含）到輸出的路徑上，有運算被 `ILayer::setOutputType` 或 `ILayer::setPrecision` 限制為輸出 INT8；沒有平滑 layer 連到輸出，或該路徑中間有 plugin layer；網路使用顯式量化。

## 7.4 顯式量化

- TensorRT 偵測到網路中有 Q/DQ layer，就用顯式精度的處理邏輯建 engine，不需要控制精度的建置旗標。
- 顯式量化中，量化型別的轉換都明確寫在網路裡，所以 **INT8 與 FP8 不可當作型別限制**；強型別網路則既不需要也不允許 builder 旗標。

### 7.4.1 量化權重

- Q/DQ 模型的權重可以是高精度（FP32、FP16、BF16）或低精度量化型別（INT8、FP8、INT4）。建 engine 時，高精度權重會用作用在權重上的 `IQuantizeLayer` scale 量化，量化後的低精度權重存進 engine plan。使用預先量化（低精度）的權重時，權重與使用它的線性運算子之間必須有 `IDequantizeLayer`。
- INT4 權重每個 byte 打包兩個元素：第一個放在低 4 位元，第二個放在高 4 位元。

### 7.4.2 ONNX 支援

- 以 QAT 訓練的 PyTorch / TensorFlow 模型匯出 ONNX 時，每個 fake-quantization 運算匯出成一對 `QuantizeLinear` 與 `DequantizeLinear`；TensorRT 匯入時分別對應 `IQuantizeLayer` 與 `IDequantizeLayer`。
- ONNX opset 10 開始支援 `QuantizeLinear` / `DequantizeLinear`，opset 13 新增量化軸屬性（逐通道量化需要）；PyTorch 1.8 開始支援以 opset 13 匯出。
- ONNX opset 19 新增四種 FP8 格式，TensorRT 支援其中的 `E4M3FN`。PyTorch 2.0 不支援 FP8 與 opset 19 匯出；TransformerEngine 因此把 FP8 量化函式匯出成屬於 “trt” 網域的自訂 Q/DQ 運算子（`TRT_FP8 QuantizeLinear`、`TRT_FP8 DequantizeLinear`）。TensorRT 能解析自訂運算子與標準 opset 19 Q/DQ，但 opset 19 尚未被完整支援。
- 警告（GEMM 的逐通道軸）：ONNX GEMM 可逐通道量化。PyTorch 的 `torch.nn.Linear` 匯出為 GEMM，權重排列 `(K, C)` 且啟用 `transB`（先轉置權重）；TensorFlow 則在匯出前就轉置成 `(C, K)`（PyTorch：y = xWᵀ；TensorFlow：y = xW）。TensorRT 會轉置 PyTorch 權重，但是在轉置**之前**量化，所以由 PyTorch 匯出的 QAT 模型，GEMM 逐通道量化用維度 `0`（K 軸 = 0），TensorFlow 來源用維度 `1`。
- TensorRT **不支援**使用 INT8 / FP8 量化運算子的「預先量化 ONNX 模型」，匯入時遇到下列運算子會報錯：`QLinearConv` / `QLinearMatmul`、`ConvInteger` / `MatmulInteger`。

### 7.4.3 TensorRT 如何處理 Q/DQ 網路

- 最佳化只限於不改變網路算術正確性的項目；位元層級精確幾乎不可能，因為浮點運算順序不同會有不同結果（例如把 `a*s + b*s` 改寫成 `(a+b)*s` 是合法的最佳化）。這種差異是後端最佳化的基本前提，把含 Q/DQ 的圖轉成量化運算也一樣。
- Q/DQ layer 控制網路的運算與資料精度：`IQuantizeLayer` 把高精度浮點 tensor 量化成量化 tensor，`IDequantizeLayer` 反之。TensorRT 預期**可量化 layer 的每個輸入上都有一組 Q/DQ**。可量化 layer 是能與 `IQuantizeLayer`、`IDequantizeLayer` 融合而轉成量化 layer 的深度學習 layer；融合後會以量化 layer 取代（例如 `AveragePool` 與 DQ、Q 融合，三者換成一個量化的 `AveragePool`）。
- 最佳化時 TensorRT 會做 **Q/DQ 傳播**，目標是讓圖中盡可能多的部分以低精度處理：Q 節點往前（往輸入方向）傳播，讓量化盡早發生；DQ 節點往後傳播，讓反量化盡晚發生。Q layer 可與「和量化可交換」的 layer 交換位置，DQ 亦然。
  - layer `Op` 與量化可交換：`Q(Op(x)) == Op(Q(x))`；與反量化可交換：`Op(DQ(x)) == DQ(Op(x))`。
  - 例：Max Pooling 有 INT8 實作，且與 Q、DQ 都可交換，所以 DQ 往後傳播、Q 往前傳播是合法的改寫。原因是 max 對單調函式可交換：scale > 0 時 Q 與 DQ 都保持大小順序，所以 `max(Q(xj), Q(xk)) = Q(max(xj, xk))`，Max Pooling 因此可交換。
- 「可量化 layer」與「可交換 layer」的處理不同：兩者都能以 INT8 / FP8 計算，但可量化 layer 還會與輸入的 DQ 及輸出的 Q 融合。例如 `AveragePooling`（可量化）與 Q、DQ 都不可交換，因此用 Q/DQ 融合方式量化，與 Max Pooling（可交換）的量化方式不同。

### 7.4.4 Weight-Only Quantization（WoQ）

- 當 GEMM 運算受記憶體頻寬限制，或 GPU 記憶體不足時很有用：GEMM 權重量化為 INT4，GEMM 的輸入資料與運算仍是高精度。TensorRT 的 WoQ kernel 從記憶體讀 4 位元權重，反量化後再以高精度做內積。
- 只支援「INT4 區塊量化 + GEMM layer」：GEMM 資料輸入為高精度（FP32、FP16、BF16），權重照常用 Q/DQ 量化；TensorRT 建出的 engine 含 INT4 權重與高精度 GEMM。

### 7.4.5 Q/DQ 放置建議

Q/DQ 的放置會影響效能與精度：過度量化會因量化誤差降低精度，但量化能降低延遲。若舊裝置沒有某 layer 的低精度 kernel，建 engine 時可能出現 `could not find any implementation` 錯誤，此時移除量化該 layer 的 Q/DQ 節點即可。建議：

1. **量化所有有權重運算（Convolution、Transposed Convolution、GEMM）的輸入**：量化權重與 activation 可減少頻寬需求，並用 INT8 運算加速受頻寬或運算限制的 layer。
2. **預設不要量化有權重運算的輸出**：有時保留較高精度的反量化輸出較好；例如線性運算後接 SiLU 之類的 activation，需要較高精度的輸入才能維持可接受的精度。
3. **不要在訓練框架模擬 batch normalization 與 ReLU 的融合**：TensorRT 的最佳化保證保留這些運算的算術語意（BN 與 convolution、ReLU 融合並維持融合前網路定義的執行順序），不需要在訓練網路中模擬 BN folding。
4. **量化 skip connection 的殘差輸入**：TensorRT 可融合有權重 layer 之後的逐元素加法（ResNet、EfficientNet 這類有 skip connection 的模型很有用），逐元素加法第一個輸入的精度決定融合輸出的精度。若該輸入 `xf1` 是浮點，融合後卷積的輸出就受限於浮點，後面的 Q layer 無法與卷積融合；若 `xf1` 量化為 INT8，融合後卷積輸出也是 INT8，後面的 Q 就能融合。
5. 為了額外效能，可**嘗試量化與 Q/DQ 不可交換的 layer**：目前輸入為 INT8 的無權重 layer 也需要 INT8 輸出，所以輸入輸出都要量化。
6. 若 TensorRT 無法把運算與周圍的 Q/DQ 融合，效能可能下降，所以**加 Q/DQ 節點要保守，同時兼顧精度與 TensorRT 效能做實驗**：多餘的一組 Q/DQ 可能讓卷積與逐元素加法被迫分開融合，而不是融成較有效率的組合。
7. **activation 用逐 tensor 量化、權重用逐通道量化**：經驗證能得到最佳的量化精度。
8. 可再啟用 FP16 進一步降低 engine 延遲：TensorRT 會盡可能用 FP16 取代 FP32（目前不是所有 layer 類型都支援）。

### 7.4.6 Q/DQ 限制

- TensorRT 的部分 Q/DQ 圖改寫最佳化，會比較兩個以上 Q/DQ layer 的 scale，只有 scale 相等時才做改寫。可 refit 的 engine 被 refit 時，Q/DQ 節點的 scale 可被指定新值；refit Q/DQ engine 時，TensorRT 會檢查「參與 scale 相依最佳化」的 Q/DQ layer 是否被指定了會破壞改寫的新值，若是就丟出例外並中止 refit。
- 例：Q1 與 Q2 的 scale 若相等才允許往前傳播；若 refit 後 Q1 != Q2，就以例外中止 refit。

### 7.4.7 Q/DQ 與 plugin 的互動

- plugin 可用自訂實作取代一組 layer；含 Q/DQ 的網路也一樣：當 plugin 的輸入輸出是量化型別（INT8 / FP8）時，輸入端的 DQ 與輸出端的 Q 節點必須納入 plugin，並從網路中移除。
- 例：兩個卷積之間夾一個 INT8 plugin `MyInt8Plugin`（忽略權重量化）。`>` 表示 FP32 activation，`->` 表示 INT8：

```text
Input > Q -> DQ > Conv > Q -> DQ_i > MyInt8Plugin > Q_o -> DQ > Conv > Output
```

- TensorRT 最佳化後的融合結果（方括號是 TensorRT 融合）：

```text
Input > Q -> [DQ → Conv → Q] -> DQ_i > MyInt8Plugin > Q_o -> [DQ → Conv] > Output
```

- 此時 plugin 的輸入輸出是 FP32。因為 `MyInt8Plugin` 用 INT8 精度，接著要手動把 `DQ_i` 與 `Q_o` 併入 plugin，並對該 plugin layer 呼叫 `setOutputType(kINT8)`；之後 TensorRT 看到的網路：

```text
Input > Q -> DQ > Conv > Q -> MyInt8Plugin -> DQ > Conv > Output
# 融合為：Input > Q -> [DQ → Conv → Q] > MyInt8Plugin -> [DQ → Conv] > Output
```

- 「手動融合」`DQ_i` 時，要把輸入量化 scale 交給 plugin，讓它知道如何反量化輸入（若需要）；同理用 `Q_o` 的 scale 量化 plugin 的輸出。

### 7.4.8 用 TensorFlow 做 QAT

- 提供開源的 TensorFlow-Quantization Toolkit，依 NVIDIA 的 QAT 作法對 TensorFlow 2 Keras 模型做 QAT，可在 NVIDIA GPU 與硬體加速器上獲得最佳的 TensorRT 加速；細節見其使用者指南。
- TensorFlow 1 不支援逐通道量化（PCQ），而 PCQ 是為了保持模型精度、對權重所建議的。

### 7.4.9 用 PyTorch 做 QAT

- PyTorch 1.8.0 起，ONNX QuantizeLinear / DequantizeLinear 支援逐通道 scale。可用 `pytorch-quantization` 做 INT8 校正、量化感知微調、產生 ONNX，最後用 TensorRT 對該 ONNX 模型推論；細節見 NVIDIA PyTorch-Quantization Toolkit User Guide。

### 7.4.10 用 TransformerEngine 做 QAT

- TransformerEngine 是加速 Transformer 模型訓練、推論與匯出的開源函式庫：含建構 Transformer layer 的 API，以及與框架無關的 C++ 函式庫（含 FP8 支援所需的結構與 kernel）。其模組內部維護 FP8 訓練所需的縮放係數等值；可用它訓練混合精度模型、匯出 ONNX，再用 TensorRT 推論。

## 7.5 量化型別的捨入模式

| 後端 | 運算 kernel 量化（FP32 → INT8 / FP8）：量化網路（QAT） | 權重量化（FP32 → INT8 / FP8）：動態範圍 API / 校正 |
|------|------------------------------------------------------|---------------------------------------------------|
| GPU | round-to-nearest-with-ties-to-even | round-to-nearest-with-ties-to-even（INT8、FP8、INT4）；另有 round-to-nearest-with-ties-to-positive-infinity（僅 INT8） |
| DLA | round-to-nearest-with-ties-to-even | 不適用；另有 round-to-nearest-with-ties-to-even（僅 INT8） |

（原表的欄位對應較不明確，上表為依原文欄位順序整理的結果，細節請對照官方頁面。）

---
上一篇：[[TRT1050-DG-Ch06-AdvancedTopics]]｜索引：[[tensorRT/v10.5.0/DeveloperGuide/_index|索引]]｜下一篇：[[TRT1050-DG-Ch08-AccuracyConsiderations]]
