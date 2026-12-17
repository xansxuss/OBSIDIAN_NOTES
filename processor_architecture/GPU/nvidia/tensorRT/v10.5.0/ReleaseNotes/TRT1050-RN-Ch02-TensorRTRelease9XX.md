---
title: TensorRT 10.5.0 Release Notes Ch02 - TensorRT Release 9.x.x
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/release-notes/index.html#tensorrt-9
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Release Notes 第 2 章：TensorRT 9.x（9.3.0 至 9.0.1，LLM 專用 GA）的新功能、限制、棄用、已修正與已知問題。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/ReleaseNotes
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - release-notes
---

# 2. TensorRT Release 9.x.x

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/release-notes/index.html#tensorrt-9>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Release-Notes.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[TensorRT_reference]]

## 本章重點

涵蓋 TensorRT 9.x（9.3.0、9.2.0、9.1.0、9.0.1）。9.x 為 **LLM 專用 GA**：僅適用於 NVIDIA A100、A10G、L4、L40、L40S、H100 與 GH200 Grace Hopper Superchip（9.0.1 時尚無 L40S 與 GH200），適用 x86 Linux 與 Linux SBSA（9.0.1 僅 x86 Linux）；**非 LLM 應用或其他 GPU 平台，請繼續使用 TensorRT 8.6.1 作為正式環境**。

> 各版共通的「破壞性 API 變更」「已棄用 API 與移除」與多數限制重複出現，本章只在首次出現的版本完整列出。

## 2.1 TensorRT 9.3.0

### 重點新功能

- 新增 `getDeviceMemorySizeForProfile` API，可查詢特定 optimization profile 所需的 device 記憶體；搭配 `createExecutionContextWithoutDeviceMemory`，切換 profile 後可重新配置記憶體，避免以最大 profile 的需求配置。
- 提升 LLM 的 builder 速度。

### 破壞性 API 變更（9.0 起生效，後續版本皆同）

- 因新增 INT64 資料型別，含 INT64 I/O 的 ONNX 模型需要 INT64 binding（先前為 INT32）。
- 移除 `ICaffeParser`、`IUffParser` 及相關類別與函式（`nvcaffeparser1::*`、`nvuffparser::*`、`nvinfer1::utils::reshapeWeights` 等），連同 `libnvparsers`；`uff`、`graphsurgeon` 與相關網路亦自套件移除。

### 已棄用 API 保留期限

| 棄用版本 | 保留到至少 |
|----------|------------|
| 9.3 | 2025/1 |
| 9.2 | 2024/11 |
| 9.1 | 2024/10 |
| 9.0 | 2024/8 |
| 8.6 | 2024/2 |
| 8.4 以前 | 於 10.0 移除 |

### 相容性

- 測試環境：cuDNN 8.9.7、TensorFlow 2.12.0、PyTorch ≥ 2.0、ONNX 1.14.1。
- 支援 CUDA 12.3 update 2 ～ 11.0 update 1；驅動至少 Linux r450 / Windows r452。

### 限制

- DLA softmax 有兩種模式（依輸入形狀自動選擇）：非 batch、非 axis 維度全為 1 時走第一種；其他情形走第二種（需 DLA 3.9.0 以上，含近似運算，可能有小幅誤差）。
- QNX 上被切成大量 DLA loadable 的網路推論可能失敗。
- Windows 上使用 Python 3.9.10 可能出現 `Unable to load library: nvinfer_builder_resource.dll`，降級到較早的 Python 3.9 可解。
- DLA compiler 無法合併相鄰的多個 transpose / reshape。
- 顯式量化網路中，前有 Q/DQ、後無 Q/DQ 的 group 卷積預期為 INT8-IN-FP32-OUT，Hopper 在輸入通道數過小時可能退回 FP32-IN-FP32-OUT。
- PowerPC 平台上，相依 TensorFlow、ONNX Runtime、PyTorch 的 sample 無法執行（缺少對應 Python 模組）。
- `kROUND`、`kSIGN` 不支援 implicit batch；normalization layer 建議用 opset 17（LayerNorm）/ 18（GroupNorm）。
- `QuantizeLayer` / `DequantizeLayer` 只支援 FP32 的 scale 與資料（即使 ONNX opset 19）：輸入非 FP32 時，需在前面加 `Cast` 到 FP32，輸出後再 `Cast` 回去。
- `EngineInspector::getLayerInformation` 對部分 9.0 產生的 engine 可能回傳不完整 JSON，TensorRT Engine Explorer 因此無法分析。
- 已發布的 Windows DLL 以 `MT_Static` 旗標建置，下一個主版本會改回 `MT_Dynamic`。

### 棄用與移除（9.0 起）

- 樣本與 OSS demo 不再支援 Python < 3.8；Ubuntu 18.04 已 EOL，自 9.0 起不再支援。
- 棄用 plugin：`BatchedNMS_TRT`、`BatchedNMSDynamic_TRT`、`BatchTilePlugin_TRT`、`Clip_TRT`、`CoordConvAC`、`CropAndResize`、`EfficientNMS_ONNX_TRT`、`CustomGeluPluginDynamic`、`LReLU_TRT`、`NMSDynamic_TRT`、`NMS_TRT`、`Normalize_TRT`、`Proposal`、`SingleStepLSTMPlugin`、`SpecialSlice_TRT`、`Split`。
- 棄用 C++ 類別 `NvUtils`；棄用 `addFill`、`addDequantize`、`addQuantize` 的 2 參數版本（Python 為 `add_fill(shape, op)`、`add_dequantize(input, scale)`）；棄用列舉 `TacticSource::kCUBLAS_LT`、`OnnxParserFlag::kNATIVE_INSTANCENORM`（Python 為 `TacticSource.CUBLAS_LT`、`OnnxParserFlag.NATIVE_INSTANCENORM`）。

### 已知問題（重點）

**功能面**

- Compute sanitizer：racecheck 對部分舊 kernel 的危害回報不影響執行；CUDA 12.3 的 sanitizer 可能使目標程式當機；`initcheck` 在 Hopper 上有誤報（可忽略）；CUDA 12.0 / 12.1 的 sanitizer 對 `generatedNativePointwise` 有誤報。
- Head 數很少時 MHA 融合可能不發生。
- ONNX 的 `Range` 運算子若 `limit` 輸入為資料相依 tensor，engine 建構很可能失敗；含「隱式資料相依形狀」bool tensor 亦然。
- L4T Concord 上 ViT、Swin、BERT（FP16）的硬體前向相容（HFC）損壞：改用 FP32 或關閉 HFC。
- NVRTC（CUDA 12.0）use-after-free：連結 CUDA ≥ 12.1 的 NVRTC / PTXJIT。
- Version-compatible runtime 效能多半不超過 10% 的退步，但 ResNet50_v2（QAT）最多 22%、DynUNet（FP16）最多 32%。
- Valgrind 的記憶體洩漏誤報（同 10.5.0 所列的 suppression 檔）；SM ≤ 7.5 可能缺少 Q/DQ 的 INT8 實作；`cuda-compat-11-4` 衝突；DLA batch 4096 精度；以 CUDA < 11.5 建的 hardware-compatible engine 在 compute capability 較低的 GPU 上可能當機（建議在最低 compute capability 的 GPU 上建構）；DLA 廣播 elementwise 的 `kDLA_LINEAR` 精度問題。

**效能面**（皆為相較舊版的退步，僅列代表項目）

- BERT（gelu_erf、BF16，Ampere）相較 9.1 最多降 9%；BERT（FP32，Volta）相較 9.0 降 6%；BERT（FP16，Ada）相較 9.0 降 12%；ViT（TF32，Ampere）相較 9.0 降 11%。
- BART（Hopper）建構時間最多多 40 秒；部分 LLM（Ampere）最多多 20 秒；類 BERT 模型相較 9.0 最多 2.5 倍（可評估的 tactic 變多）。
- 3DUnet 的 context 記憶體最多浮動 14%；同網路連續建構的 GPU 峰值記憶體最多浮動 21%（tactic 選擇不同）。
- 停用 cuDNN tactic 使 grouped deconvolution 退步（8.6 可取消設定 `kDISABLE_EXTERNAL_TACTIC_SOURCES_FOR_CORE_0805` 恢復）；SegResNet 相較 8.6 EA 最多降 27%（啟用 ONNX parser 的 `kVERSION_COMPATIBLE` 可避免）。
- LSTM 變體在動態形狀下最多退步 30%（8.6 可關閉 `kFASTER_DYNAMIC_SHAPES_0805`）；H100 的 persistentCache 用量過高可能卡住（限制在 L2 cache 的 40%）。
- Orin 上 SoftMax 卸載到 DLA 較 GPU 慢（例：FP16 AlexNet、batch 16 降 32%）；DLA 時脈在變更 nvpmodel 後須重開機。
- builder 最佳化層級較高不一定較快（最多相差 27%），可降低層級；L4 上 BERT（INT8、停用 FP16）相較 8.6 最多降 70%（啟用 FP16、停用 INT8）。
- 另有 ViT / Swin / DETR 在 INT8 較 FP16 慢（9.1 已修正）等項目，詳見官方頁面。

## 2.2 TensorRT 9.2.0

### 公告

- 新增 **NVIDIA GH200 Grace Hopper Superchip** 支援。

### 重點新功能

- 強化 LLM 支援（支援的模型見 TensorRT-LLM）。
- 新增序列化組態 API：

| 類別 | C++ | Python |
|------|-----|--------|
| 類別 | `ISerializationConfig` | `ISerializationConfig` |
| 方法 | `ICudaEngine::createSerializationConfig()`、`ICudaEngine::serializeWithConfig(ISerializationConfig&)` | `create_serialization_config()`、`serialize_with_config(config)` |
| 列舉 | `SerializationFlag::kEXCLUDE_WEIGHTS`、`kEXCLUDE_LEAN_RUNTIME` | `SerializationFlag.EXCLUDE_WEIGHTS`、`EXCLUDE_LEAN_RUNTIME` |

- 新增 **`kWEIGHTLESS`** builder 旗標：建出不含權重的 engine（不影響執行期效能），推論前須用 refit API 把權重載回。
- 新增 `serializeWithConfig`，可用 `kEXCLUDE_WEIGHTS`、`kEXCLUDE_LEAN_RUNTIME` 控制序列化內容。
- 支援以 FP32 累加（single-precision accumulation）處理 FP16 格式的輸入 / 輸出。

### 其他

- 破壞性 API 變更、棄用 API、限制與相容性與 9.3.0 相同；測試環境為 cuDNN 8.9.6、TensorFlow 2.12.0、ONNX 1.14.1，支援 CUDA 12.3 update 1 ～ 11.0 update 1。
- 已修正問題：
  - 修正 HuggingFace demo 的 `onnx.export` 造成 FP32 模型 CPU 記憶體洩漏（issue 106976）。
  - 修正 Hopper 上 CGA size ≥ 4 的 conv / GEMM kernel 造成 compute sanitizer synccheck 誤報；cuDNN 8.9.2.26 + RNNv2 API 在 CUDA 12.2 sanitizer 回報 race 的問題。
  - 修正 H100 MIG 上執行 BERT 的浮點例外。
  - 弱型別網路不保證保留 ONNX 運算精度：解法是改以 **strongly typed** 方式匯入網路。
- 已知問題與 9.3.0 的功能面清單大致相同。

## 2.3 TensorRT 9.1.0

### 重點新功能

- 強化 LLM 支援，包含 GPT、GPT-J、GPT-Neo、GPT-NeoX、BART、Bloom、Bloomz、OPT、T5、FLAN-T5 等網路。
- Ampere 與更新架構支援 **`bfloat16`** 資料型別。
- Hopper 支援以顯式量化使用 **E4M3 FP8**，可執行以 TransformerEngine 訓練的 FP8 模型；OSS repository 新增 NeMo demo，示範 GPT 模型使用 FP8 的效能優勢。
- plugin 支援 `bfloat16` 與 FP8 I/O 資料型別。
- 支援使用 **Smooth Quantization** 的 INT8 網路（提高 LLM 的 INT8 精度）。
- 支援 **INT64** 資料型別：ONNX parser 不再自動把 INT64 轉成 INT32。
- 支援 ONNX local function。
- 支援 JIT 編譯碼快取（compilation cache）：屬於 timing cache 的一部分，預設隨 timing cache 序列化（可能讓快取明顯變大）；可用 `BuilderFlag::DISABLE_COMPILATION_CACHE` 停用。
- 新增 `NetworkDefinitionCreationFlag::kSTRONGLY_TYPED`：strongly typed 網路會忠實把網路定義的型別規格轉成 engine。
- 新 refit API：可從 GPU 接受權重並**非同步** refit；refit 後 execution context 可重複使用。
- 新增 sample `sampleProgressMonitor`（C++）與 `simple_progress_reporter`（Python），示範建構期的 Progress Monitor。
- 支援以 Python 定義 TensorRT plugin：新增 sample `python_plugin`。
- `IEngineInspector` 對 LSTM 與 Transformer 網路印出更詳細的 layer 資訊。
- 新增 API（節錄）：`addFill`（附 `outputType`）、`addQuantize`、`addDequantize`（附 `outputType`）、`INetworkDefinition::getFlag`、`IRefitter::setNamedWeights(name, weights, location)`；Python 對應 `add_fill`、`add_quantize`、`add_dequantize` 的 `output_type` 參數、`get_flag`、`IBuilderFlag.FP8` / `BF16` / `ERROR_ON_TIMING_CACHE_MISS` / `DISABLE_COMPILATION_CACHE`、`DataType.BF16` / `INT64`、`NetworkDefinitionCreationFlag.STRONGLY_TYPED`。

### 已修正問題

- Ada 上 Yolov3（batch 1、FP32）相較 8.5 最多 9% 的退步；Volta / Ampere 上 GPT2（無 kv-cache、FP16、動態形狀）最多 13% 的退步。
- Transformer 網路（BERT、GPT）編譯時 CPU 記憶體可能達模型大小的 2 倍；記憶體與 swap 小的裝置可能失敗（建議 RAM + swap 至少為網路大小的 7 倍，例如 3 GB 網路需 21 GB）。
- `OBEY_PRECISION_CONSTRAINTS` 搭配要求 FP32 時，因錯誤最佳化導致缺少 tactic。
- `IShapeLayer` 取 `INonZeroLayer` 輸出形狀時建構失敗；1 維 INT8 輸入用於 Unary / ElementWise 時的 “Could not find any implementation for node”。
- FP16 模式在只設輸出型別、未設 layer 精度時 cast 不正確；WSL 上含 `ILoop` 的網路編譯失敗。
- DLA 上 INT8 卷積接 FP16 layer 的精度下降。
- ViT 相較 8.6 建構時間最多增 53%、BERT 最多增 93%（Ampere、FP16）；ViT / Swin / DETR 的 INT8 比 FP16 慢。
- A2 GPU 的卡住問題；hardware compatibility 編譯 Transformer（如 BERT）失敗；ONNX parser 處理 FP16 scale / bias 的 InstanceNormalization 時誤用 plugin，輸出 NaN / Inf；InstanceNormalization 在 version-compatible 模式的效能問題（最多 50% 降幅）。
- RHEL / CentOS 7 以 CUDA network repo 安裝 TensorRT 9.0 時，缺少以 CUDA 12.2 建置、對應 cuDNN 8.9.4 的 RPM。
- 多項小幅效能退步（WaveRNN、PilotNet4、SqueezeNet、SegResNet、CortanaASR、GPT2 kv-cache、BART kv-cache 等）。
- **strongly typed 網路會保留 ONNX 匯入運算的精度**（弱型別網路不保證）。

### 已知問題

- 與 9.3.0 清單大致相同（H100 MIG 上 BERT 的浮點例外、弱型別網路精度保留等為此版新增；之後於 9.2.0 修正）。

## 2.4 TensorRT 9.0.1

- 僅適用 x86 Linux，限 A100、A10G、L4、L40、H100 GPU 的 LLM 用途。
- 重點新功能與 9.1.0 共同項目相同（LLM 網路清單、BF16、FP8 E4M3、Smooth Quantization、INT64、ONNX local function、compilation cache、`kSTRONGLY_TYPED`、Progress Monitor 與其 sample）；新增 API 以 `IProgressMonitor`、`IBuilder::setProgressMonitor` / `getProgressMonitor`、`IFillLayer::setAlphaInt64` / `getAlphaInt64` 為主。
- 破壞性變更、相容性與限制與 9.3.0 所列相同；9.0 為首次廢止 Ubuntu 18.04 支援與 plugin 清單棄用（見 2.1）。
- 已知問題含 RHEL / CentOS 7 的 RPM 缺漏（見 2.3 已修正），其餘大致同 9.3.0。

---
上一篇：[[TRT1050-RN-Ch01-TensorRTRelease10XX]]｜索引：[[tensorRT/v10.5.0/ReleaseNotes/_index|索引]]｜下一篇：[[TRT1050-RN-Ch03-TensorRTRelease8XX]]
