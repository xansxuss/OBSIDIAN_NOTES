---
title: TensorRT 10.5.0 Release Notes Ch03 - TensorRT Release 8.x.x
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/release-notes/index.html#tensorrt-8
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Release Notes 第 3 章：TensorRT 8.x（8.6.1 至 8.0.3）的公告、新功能、限制、棄用、已修正與已知問題。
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

# 3. TensorRT Release 8.x.x

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/release-notes/index.html#tensorrt-8>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Release-Notes.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[TensorRT_reference]]

## 本章重點

涵蓋 TensorRT 8.x 的 8.6.1、8.5.3、8.4.3、8.2.5、8.0.3。8.6.1 適用於 x86 Linux 與 Windows，並含 Linux SBSA；各版說明預設適用於工作站、伺服器與 JetPack，除非特別標註 *（不適用於 Jetson 平台）*。

## 3.1 TensorRT 8.6.1

### 公告

- **cuDNN、cuBLAS、cuBLASLt tactic 來源在 builder profiling 預設關閉**，TensorRT 計畫在未來版本移除對它們的相依；若出現嚴重退步，可取消設定 `PreviewFeature::kDISABLE_EXTERNAL_TACTIC_SOURCES_FOR_CORE_0805`。
- 提供 cuDNN、cuBLAS、cuBLASLt 的 stub 靜態函式庫（`$(TRT_LIB_DIR)/stubs`）：靜態連結 TensorRT 且不需這些函式庫時，可降低 CPU 與 GPU 記憶體用量。
- Debian / RPM 套件改用 **4 段式版本號**，以更清楚辨識 TensorRT build 差異；tar / zip 檔名不再含 cuDNN 版本。
- Python 套件（PyPI）拆成多個模組：`tensorrt_libs`（函式庫）、`tensorrt_bindings`（對應 Python 版本的 binding）、`tensorrt`（前端來源套件，會從 pypi.nvidia.com 拉取正確版本的相依模組）。

### 重點新功能

- 自 8.6 GA 起支援 **Python 3.11**；支援 **CUDA 12.x**（CUDA 11.x 與 12.x 建置的函式庫 / 應用程式彼此不相容，可能造成未預期行為）。
- **硬體相容性（hardware compatibility）**：在某個 GPU 架構建的 engine 可在其他架構的 GPU 上執行，僅限 Ampere 及更新架構；啟用後可能降低效能。
- 新增 layer：
  - `IReverseSequenceLayer`：對應 ONNX 的 `ReverseSequence`。
  - `INormalizationLayer`：對應 ONNX 的 `InstanceNormalization`、`GroupNormalization`、`LayerNormalization`。
  - `ICastLayer`：在 FP32、FP16、INT32、INT8、UINT8、BOOL 之間轉換資料型別；ONNX parser 改用它實作 Cast（原為 `IIdentityLayer`）。
- **受限的 runtime 安裝選項**（記憶體用量要求高的部署）：
  - Lean runtime：比完整安裝小很多，可載入並執行以 version-compatible 旗標建的 engine，但不能建構 plan 檔。
  - Dispatch runtime：記憶體用量最小，可載入並執行以 version-compatible 旗標建、且內含 lean runtime 的 engine，同樣不能建構。
- **版本相容性（version compatibility）**：預設 engine 只相容建構時的 TensorRT 版本；8.6 起可用適當的建構設定，讓 engine 相容同一主版本內的其他次版本。`trtexec` 也新增對應旗標。
- 效能強化：改進 Multi-Head Attention 融合（Transformer 類網路更快）；改進動態形狀下 Transformer 類網路的建構時間與效能；LSTM / Transformer 類網路執行 `enqueueV2()` / `enqueueV3()` 時避免不必要的 `cuStreamSynchronize()`；Hopper 上多種網路的效能提升。
- 新增 **optimization level** builder 旗標：可花更多建構時間搜尋更好的 tactic，或縮小搜尋範圍以更快建構。
- 新增 **multi-stream API**：控制 TensorRT 可用幾條 stream 並行執行網路的不同部分（見 [[TRT1050-DG-Ch06-AdvancedTopics]]）。
- *實驗性*：DLA 的 `IElementWiseLayer` 支援 `kEQUAL`（第一個 DLA 支援的 elementwise 邏輯運算），須明確把該 layer 的裝置類型設為 DLA；`trtexec` 新增 `--layerDeviceTypes` 旗標指定逐層裝置。
- 新增 sample `onnx_custom_plugin`：示範以 C++ plugin 在 ONNX 模型上處理自訂或不支援的 layer。
- API 變更（節錄）：
  - 新增類別 `IReverseSequenceLayer`、`ICastLayer`、`INormalizationLayer`、`ILoggerFinder`。
  - 新增函式如 `IBuilderConfig::setBuilderOptimizationLevel()`、`setHardwareCompatibilityLevel()`、`setMaxAuxStreams()`、`IExecutionContext::setAuxStreams()`、`ILayer::setMetadata()`、`INetworkDefinition::addCast()` / `addNormalization()` / `addReverseSequence()`、`IPluginRegistry::loadLibrary()` / `deregisterLibrary()`、`IRuntime::loadRuntime()` 等。
  - 新增列舉 `HardwareCompatibilityLevel`、`TempfileControlFlag`；新增列舉值 `BuilderFlag::kVERSION_COMPATIBLE`、`kEXCLUDE_LEAN_RUNTIME`、`DataType::kFP8`（僅預告，見限制）、`LayerType::kREVERSE_SEQUENCE` / `kNORMALIZATION` / `kCAST`、`MemoryPoolType::kTACTIC_DRAM`、`PreviewFeature::kPROFILE_SHARING_0806`、`TensorFormat::kDHWC`、`UnaryOperation::kISINF`。
  - 棄用 `PreviewFeature::kFASTER_DYNAMIC_SHAPES`、`NV_TENSORRT_SONAME_*` 巨集、`FieldMap::FieldMap()`、`IAlgorithmIOInfo::getTensorFormat()` 等；Python 有對應調整。

### 已棄用 API 保留期限

| 棄用版本 | 保留到至少 |
|----------|------------|
| 8.6 | 2024/2 |
| 8.5 | 2023/9 |
| 8.4 | 2023/2 |
| 8.4 之前 | 於 9.0 移除 |

### 相容性

- 測試環境：cuDNN 8.9.0、TensorFlow 1.15.5、PyTorch 1.13.1、ONNX 1.12.0。
- 支援 CUDA 12.1 update 1、12.0 update 1、11.8、11.7 update 1、11.6 update 2、11.5 update 2、11.4 update 4、11.3 update 1、11.2 update 2、11.1 update 1、11.0 update 1；驅動至少 Linux r450 / Windows r452。

### 限制

- DLA softmax 的兩種模式、QNX 大量 DLA loadable 推論失敗、Windows + Python 3.9.10 的 `nvinfer_builder_resource.dll` 載入失敗、DLA 無法合併相鄰 transpose / reshape、Hopper 上 group 卷積混合精度退回 FP32、PowerPC 上依賴 TensorFlow / ONNX Runtime / PyTorch 的 sample 無法執行、`kROUND` / `kSIGN` 不支援 implicit batch、normalization 建議使用 opset 17 / 18——與 9.3.0 所列相同（見 [[TRT1050-RN-Ch02-TensorRTRelease9XX]]）。
- 8.6 的公開 API 新增了 `BuilderFlag::kFP8` 與 `DataType::kFP8`，但僅為後續 FP8 支援預作準備；**8.6 尚不支援 FP8**，嘗試使用會出錯。

### 棄用與移除

- 不再支援 CUDA Toolkit 10.2。
- 8.5.3 是最後支援 **Kepler（SM 3.x）與 Maxwell（SM 5.x）** 的版本；Pascal（SM 6.x）自 8.6 起棄用。
- `NvInferRuntimeCommon.h` 自 8.6.0 起棄用、9.0 移除：車用安全使用者請 include `NvInferSafeRuntime.h`，其他使用者 include `NvInferRuntime.h`。
- 移除 sample：
  - C++：sampleSSD、sampleUffFasterRCNN、sampleUffMNIST、sampleUffMaskRCNN、sampleUffPluginV2Ext、sampleUffSSD、sampleMNIST、sampleFasterRCNN、sampleGoogleNet、sampleINT8、sampleMNISTAPI。
  - Python：uff_ssd、uff_custom_plugin、end_to_end_tensorflow_mnist、engine_refit_mnist、int8_caffe_mnist；`introductory_parser_samples` 移除 UFF 與 Caffe 選項。
- `trtexec` 的 `--buildOnly` 棄用，改為 `--skipInference`（更清楚表達意圖）。

### 已修正問題

- 部分 LSTM 網路用同一網路建出的不同 engine 效能最多差 20%（tactic 選擇不穩定）：已改善穩定性；r525 以上驅動修正 Turing 上 LSTM 推論最多 11% 的波動（與 CUDA stream 建立順序有關）。
- GEMM / Conv / MatMul 後接 Reshape 時可能輸出錯誤結果。
- H100 上部分 ConvNet（TF32）、Transformer（FP16）、3DUNet 的效能提升；Ampere 上 OpenRoadNet（TF32）相較 8.4 最多 6% 的退步、Turing 上 UNet（INT8 顯式量化，CUDA 11.x vs 10.2）最多 5% 的退步。

### 已知問題（重點）

**功能面**

- `OBEY_PRECISION_CONSTRAINTS` 搭配要求 FP32 時可能因錯誤最佳化缺少 tactic（移除該選項）。
- 小 RAM / swap 的裝置可能失敗（RAM + swap 至少為網路大小的 7 倍）。
- `IShapeLayer` 取 `INonZeroLayer` 輸出形狀時建構很可能失敗；含大量 `Pad` layer 的 ONNX 模型誤差可能累積，與 ONNX Runtime 有精度差異。
- optimization level 5 時偶有建構失敗，錯誤訊息為 “Skipping tactic 0x* due to exception Assertion index <= signedSize(shaders) failed”：改用 level 4。
- 1 維 INT8 輸入用於 Unary / ElementWise 時，可能出現 “Could not find any implementation for node”。

**效能面**

- Transformer（FP16）相較 8.5：Volta 最多退步 28%、Pascal 最多 85%（取消設定 `kDISABLE_EXTERNAL_TACTIC_SOURCES_FOR_CORE_0805` 可緩解）。
- Ampere 建構時 GPU 峰值記憶體可能高於 8.5；CortanaASR（Ampere）最多降 13%；grouped deconvolution 退步（取消設定上述 preview 旗標）；SegResNet 相較 8.6 EA 最多降 27%（啟用 ONNX parser 的 `kVERSION_COMPATIBLE`）；ShuffleNet（A30 / A40）最多降 18%。
- LSTM 變體在動態形狀下最多退步 30%（關閉 `kFASTER_DYNAMIC_SHAPES_0805`）；H100 的 persistentCache 用量過高可能卡住（限制 L2 cache 的 40%）。
- Orin 上 SoftMax 卸載到 DLA 較慢；DLA 時脈須在變更 nvpmodel 後重開機；Windows 的 Ampere 上 BERT 最多降約 12%；Transformer 類網路（BERT、GPT）編譯時 CPU 記憶體最多達模型大小的 10 倍。

## 3.2 TensorRT 8.5.3

### 公告

- **下一版（8.6）將預設關閉 cuDNN、cuBLAS、cuBLASLt tactic 來源**，並計畫移除相依；可用 `PreviewFeature::kDISABLE_EXTERNAL_TACTIC_SOURCES_FOR_CORE_0805` 提早試用。
- **Python wheel 自 8.5 起改發佈到上游 PyPI**（8.4 以前發佈於 NGC PyPI repo），安裝更簡單。
- tar 套件不再內含 C++ / Python API 文件（線上文件可於發行後更新，避免與套件內容不一致）。

### 限制

- DLA softmax 兩種模式、QNX 大量 DLA loadable、Windows + Python 3.9.10、DLA 無法合併相鄰 transpose 等，同 3.1。
- `RNNv2Layer` 在 8.0 起可能比 7.2 需要更大的 workspace 才能執行所有 tactic：可增加 workspace。
- CUDA graph 捕捉只在 CUDA 11.x build 且驅動 ≥ 455（11.1）時才會捕捉 `inputConsumed` 與 profiler 事件。
- QAT 網路中，前有 Q/DQ、後無 Q/DQ 的 group 卷積，在 Hopper 上可能因缺少 GPU kernel 退回 FP32-IN-FP32-OUT。
- PowerPC 上依賴 TensorFlow / ONNX Runtime / PyTorch 的 sample 無法執行。

### 棄用與移除

- 8.5.3 是最後支援 Kepler（SM 3.x）與 Maxwell（SM 5.x）的版本；Pascal（SM 6.x）將於 8.6 棄用；下一版將不再支援 CUDA Toolkit 10.2。

### 已修正問題

- INT8 fused MHA plugin 新增支援 sequence length 64 與 96。
- PyTorch 容器上部分 ONNX 模型出現 `SSA validation FAIL` 錯誤。
- 使用 `IExecutionContext::enqueueV3` 時，**每個輸入 tensor 都必須以 `setInputTensorAddress` / `setTensorAddress` 設定非空位址**，即使該 tensor 沒有被計算。
- `ISliceLayer` 在 `SampleMode::kWRAP` 且某個 stride 為 0 時建構失敗；implicit batch 網路搭配 `cudaGraph` 捕捉的問題。
- 使用 `kDISABLE_EXTERNAL_TACTIC_SOURCES_FOR_CORE_0805` 時，部分使用 cuBLAS 的 plugin 在 CUDA 11.8 出現 `CUBLAS_STATUS_NOT_INITIALIZED`。
- 強制指定部分 layer 精度時，編碼器式 Transformer 或含分支的網路在編譯時出現 `Mismatched type for tensor`。
- 多個 profile 造成不同最佳化而觸發 slot 不足的斷言；Matrix Multiply 水平融合處理帶 bias 的兩個 layer 時 bias 融合錯誤，導致精度問題；含常數輸入 `Exp` 運算子的精度問題。
- Pascal 上 LSTM（FP32）相較 8.4 最多 16% 的退步；GEMM / Conv / MatMul 後接 Reshape 時輸出錯誤。

## 3.3 TensorRT 8.4.3

### 公告

- CUDA 11.7 的 **Lazy loading** 功能不適用於 TensorRT 8.4（其 CUDA 11.x 二進位以 CUDA Toolkit 11.6 建置）。

### 限制

- 同 3.2 的 DLA softmax、QNX、Windows Python 3.9.10、`RNNv2Layer` workspace、CUDA graph 捕捉等限制。
- builder 建構 engine 時可能需要最多多 60% 的記憶體。
- Xavier 的 DLA 上，ResNet 類網路在 ElementWise `ADD` 兩個輸入動態範圍不同時，相較 TensorRT 7.2.3（JetPack 4.5）最多有 10% 的效能退步（因精度修正所致）。

### 已修正問題

- ONNX `expand` 作用於純量輸入時 parse 失敗；`uff_custom_plugin` sample 的 `ClipPlugin` 有參數未序列化，導致無法還原 plugin。
- 含多個動態維度的 Transformer 網路，shuffle 造成合併維度（coalesced dimension）後的問題；含 Loop 與 Fill layer 的遞迴網路可能建構失敗；MatrixMultiply 轉卷積最佳化時的形狀推論失敗。
- 向量化維度的 tensor 記憶體未清零，導致輸出 NaN；HuggingFace demo 的 T5-3B 只驗證於 A100，不適用 A10、T4 等。
- 單通道輸入模型在特定空間維度下 DLA 最佳化當機；WSL2 上卷積水平融合於 Concat 前造成建構時內部錯誤；使用 sparsity 的部分網路精度不準。

## 3.4 TensorRT 8.2.5

- 已修正：SoftMax kernel 自 cuDNN 移植後沒有啟用的 fast configuration（效能退步）；Scale kernel 因 concat 與 slice elision 而錯誤支援 stride。
- 已知問題（節錄）：Ampere 上 Windows 的 BERT 約降 12%；SBSA 上 instance normalization 效能；CUDA 10.2 下 Volta / Turing 的 Jasper（FP32）最多降 22%、InceptionV4 最多降 5%；T4 上 BART 同時啟用 FP16 與 INT8 最多降 27%（可停用 INT8）；SegResNet 因 cuDNN 在 `InstanceNormalization` plugin 的退步最多降 10%；DeepASR（Turing、BS=1）最多降 17%；Xavier 上 ResNeXt（FP16）相較 8.0.1.6 最多降 7.5%；部分 LSTM 同網路不同 engine 效能最多差 20%（tactic 選擇不穩定）；Orin 與 Xavier 的 DLA 硬體規格不同，DLA FP16 卷積延遲預期相對增加。

## 3.5 TensorRT 8.0.3

- 僅 Linux x86 與 Windows 的 bug fix 版本。
- 已修正：融合最佳化階段中無效融合的斷言問題；若干專有網路的雜項問題；Windows 上 CUDA 11.4 NVRTC 在產生 kernel 時的問題。

---
上一篇：[[TRT1050-RN-Ch02-TensorRTRelease9XX]]｜索引：[[tensorRT/v10.5.0/ReleaseNotes/_index|索引]]｜下一篇：[[TRT1050-RN-Notices]]
