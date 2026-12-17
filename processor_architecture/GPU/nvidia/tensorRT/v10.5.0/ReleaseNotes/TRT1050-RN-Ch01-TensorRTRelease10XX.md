---
title: TensorRT 10.5.0 Release Notes Ch01 - TensorRT Release 10.x.x
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/release-notes/index.html#tensorrt-10
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Release Notes 第 1 章：TensorRT 10.x（10.5.0 至 10.0.0 EA）的新功能、相容性、限制、棄用、已修正與已知問題。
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

# 1. TensorRT Release 10.x.x

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/release-notes/index.html#tensorrt-10>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Release-Notes.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[TensorRT_reference]]

## 本章重點

涵蓋 TensorRT 10.x 各版本（10.5.0、10.4.0、10.3.0、10.2.0、10.1.0、10.0.1 GA、10.0.0 EA）的發行說明，各版皆適用於 x86 Linux 與 Windows、Linux SBSA（Arm 架構伺服器 CPU）與 JetPack。以下依版本由新到舊整理：重點新功能、相容性、限制、棄用 / 移除、已修正問題與已知問題。

> 為避免重複，已知問題與限制中「多版本反覆出現」的項目，只在首次出現的版本列出，後續版本只列新增或有變動的部分；各版逐項原文請見官方頁面。

## 1.1 TensorRT 10.5.0

### 公告

- **自 10.5 起移除 NVIDIA Volta 支援**（compute capability 7.0 的 GPU）；支援的 GPU 見 Support Matrix（[[tensorRT]]）。

### 重點新功能

- Linux SBSA 的 Python wheel 已上 PyPI，與 Linux x86、Windows x64 相同，相容的 Linux SBSA 系統可直接用 `pip` 安裝。
- 提升 BF16 `Div` 運算的效能。
- 在 TensorRT OSS repository 新增並驗證 Hopper GPU 上 `StableDiffusion` v1.5 與 v2.1 的 FP8 支援。
- 提升 FP8 `gemm+gelu_erf` 融合 kernel 與 Hopper 上 ViT FP8 的效能。
- 新增 real-valued STFT ONNX 運算子支援。

### 相容性

- 測試環境：TensorFlow 2.13.1、PyTorch ≥ 2.0（各 sample 的 `requirements.txt`）、ONNX 1.16.0。
- 支援 CUDA：12.6 update 1、12.5 update 1、12.4 update 1、12.3 update 2、12.2 update 2、12.1 update 1、12.0 update 1、11.8、11.7 update 1、11.6 update 2、11.5 update 2、11.4 update 4、11.3 update 1、11.2 update 2、11.1 update 1、11.0 update 3。
- 至少需要 NVIDIA 驅動 Linux r450 / Windows r452（CUDA 11.0 所需，亦是本版支援的最低 CUDA 版本）。

### 限制

- **FP8 卷積**：group / depthwise 卷積沒有最佳化的 FP8 版本，含這類卷積的 ConvNet 仍建議用 INT8；輸入 / 輸出通道數必須是 16 的倍數，否則退回非 FP8 卷積；不支援大於 32 的 kernel（如 7×7），會退回 FP16 / FP32 kernel 而效能不佳，因此大 kernel 卷積前不要加 FP8 Q/DQ。
- **FP8 MHA**：batched GEMM 的累加型別必須是 FP32（在 batched GEMM 前加 Cast 到 FP32、之後 Cast 回 FP16，或用 TensorRT Model Optimizer 轉換 ONNX 自動加入）；第一個 batched GEMM 與 softmax 之間不可有 pointwise 運算（例如 attention mask，未來版本會改善）；融合只支援 head size 為 16 的倍數，否則不要在 MHA 加 Q/DQ，退回 FP16 MHA 效能較好。
- QNX 上被切成大量 DLA loadable 的網路，推論時可能失敗。
- DLA compiler 能移除恆等 transpose，但無法把相鄰多個 transpose（reshape 亦同）合併成一個；例如 `IShuffleLayer` 含兩個非恆等 transpose 與中間的恆等 reshape，會被轉成兩個連續 DLA transpose，除非使用者在模型定義中手動合併。
- `IUnaryLayer` 的 `kROUND`、`kSIGN` 不支援 implicit batch 模式。
- 含 normalization layer 的網路（尤其混合精度）建議使用含對應 function op 的最新 ONNX opset（LayerNormalization 用 opset 17、GroupNormalization 用 opset 18），function op 的數值精度優於以基本運算實作。
- Weight streaming 目前主要支援以 GEMM 為主的網路（如 Transformer），卷積網路可串流的權重有限。
- 已棄用 INT8 隱式量化與 calibrator 相關 API（`dynamicRangeIsSet`、`CalibrationAlgoType`、`IInt8Calibrator` 系列、`setInt8Calibrator`、`setCalibrationProfile`、`setDynamicRange` 等）；建議改用顯式量化（見 [[TRT1050-DG-Ch07-WorkingWithQuantizedTypes]]）。
- 兩個含 INT8 Q/DQ 與 residual add 的卷積共用同一份權重時，不會發生常數權重融合；請複製一份共用權重以獲得較佳效能。

### 已棄用 API 保留期限

| 棄用版本 | 保留到 |
|----------|--------|
| 10.5 | 2025/10 |
| 10.4 | 2025/9 |
| 10.3 | 2025/8 |
| 10.2 | 2025/7 |
| 10.1 | 2025/5 |
| 10.0 | 2025/3 |
| 9.3 | 2025/1 |
| 9.2 | 2024/11 |
| 9.1 | 2024/10 |

### 棄用與移除

- 移除 NVIDIA Volta 支援。
- 棄用 API：`platformHasTf32()`、`platformHasFastFp16()`、`platformHasFastInt8()`。

### 已修正問題

- TensorRT-LLM gptj_6b 在停用 attention plugin 時相較 10.3 最多 10% 的效能退步。
- 以同一個 timing cache 對同一網路建構兩次 engine，timing cache 可能變大。
- Hopper 上 Temporal Fusion Transformers 相較 10.3 最多 10% 的推論效能退步。
- Ampere 上 DeBERTa 相較 10.3 最多 12% 的推論效能退步。
- Ada Lovelace 上 mamba_370m（FP16、OOTB 模式）相較 10.2 最多 45% 的建構時間退步。
- compilation cache 大小不再對同一網路小幅增減。

### 已知問題

**功能面**

- `getTensorFormatDesc` API 回報的支援 I/O 格式不正確，導致 `TensorFormat` 列舉的註解可能有誤，`getFormatDescStr` 可能對支援的組合顯示 “Unknown format”，或誤判某組合有效。
- `IRecurrenceLayer` 的輸入形狀必須一致，所以迴圈中遞迴輸入形狀會改變的 ONNX 模型會被拒絕。
- 若 TensorRT 8.6 或 9.x 是用 PyPI 安裝，無法直接用 PyPI 升級到 10.x：必須先 `pip uninstall tensorrt tensorrt-libs tensorrt-bindings`，再 `pip install tensorrt`（因為套件名稱的 `-cuXX` 後綴）。
- CUDA compute sanitizer 可能對部分舊 kernel 回報 racecheck 危害（執行期實際沒有功能問題）；`initcheck` 在 Hopper 上可能誤報 “Uninitialized __global__ memory read”，可安全忽略，將在後續 CUDA 版本修正。
- 若 head 數很少，multi-head attention 融合可能不會發生而影響效能。
- CUDA 12.0 的 NVRTC 有 use-after-free（CUDA 12.1 已修正）；與 TensorRT 靜態函式庫併用可能在特定情境當機，連結 CUDA 12.1 或更新的 NVRTC 與 PTXJIT compiler 即可解決。
- Valgrind 對 TensorRT 應用程式會回報潛在記憶體洩漏（`dlopen`、`libnvrtc.so` 相關）；可提供 Valgrind suppression 檔並加 `--keep-debuginfo=yes` 抑制：

```text
{
  Memory leak errors with dlopen.
   Memcheck:Leak
   match-leak-kinds: definite
   ...
   fun:*dlopen*
   ...
}
{
    Memory leak errors with nvrtc
    Memcheck:Leak
    match-leak-kinds: definite
    fun:malloc
    obj:*libnvrtc.so*
    ...
}
```

- SM 7.5 以前的裝置可能沒有所有含 Q/DQ 節點 layer 的 INT8 實作，建構 engine 時會出現 `could not find any implementation`；移除量化失敗 layer 的 Q/DQ 節點即可。
- 安裝 `cuda-compat-11-4` 套件可能干擾 CUDA 增強相容性，即使驅動為 r465 TensorRT 仍會失敗；解法是移除該套件或把驅動升級到 r470（不適用 Jetson）。
- 部分網路在 DLA 上使用 batch size 4096 可能精度下降。
- DLA 上開啟 GPU fallback 的廣播 elementwise layer（一個 NxCxHxW 輸入加一個 Nx1x1x1 輸入），若至少一個輸入以 `kDLA_LINEAR` 格式使用，有已知精度問題；建議明確把這類 elementwise 輸入格式設成不同的 tensor 格式。
- 不支援 `kAVERAGE` pooling 的 exclusive padding。
- 因 Windows 10 的 bug，debug tensor 功能的使用者定義 `processDebugTensor` 函式中不支援非同步 CUDA 呼叫。

**效能面**

- 與 TensorRT 8.6 相比，含資料相依形狀運算（如 non-max suppression、non-zero）的網路預期會有效能退步，退步幅度大致與這類 layer 的數量成正比。
- 相較 10.4：A16 上 TF2 匯出的 BERT（FP16、BS1、Seq128）最多 10%；H100 上 StableDiffusion XL VAE（FP8）context 記憶體最多增加 16%（必要的功能修正所致）；H100 上 BERT / Megatron（FP16）最多 6%；H100 上 Bidirectional LSTM（FP16）最多 6%。
- 相較 10.0：含 InstanceNorm 與 Activation 的網路 context 記憶體最多增加 15%。
- 相較 10.2：Ada Lovelace 上 mbart-cnn / mamba-370m（FP16、OOTB）CPU 記憶體最多增加 15%。
- 不開 attention plugin 執行 TensorRT-LLM 最多退步 25%，建議一律啟用 attention plugin。
- 啟用 REFIT 與未啟用 REFIT 的 engine 有已知效能差距；`kREFIT`、`kREFIT_IDENTICAL` 在分支或迴圈內含卷積、且精度為 FP16 / INT8 時，相較非 refit engine 有效能退步（後續版本處理）。
- Orin 上 BERT-Large INT8-QDQ 的 engine 大小因 tactic 選擇不穩定，最多浮動 60 MB。
- 相較 9.3：BasicUNet、DynUNet、HighResNet（INT8）最多退步 16%。
- 建構時間：Hopper 上 BART 最多增加 40 秒；Ampere 上部分 LLM 最多增加 20 秒；某些類 BERT 模型相較 9.0 最多增加 2.5 倍（因可評估的 tactic 變多）。
- 相較舊版本：CortanaASR（Ampere，對 8.5）最多降 13%；ShuffleNet（A30/A40，對 8.5.1）最多降 18%；使用 sparsity 的網路（FP16）最多降 5%；OpenRoadNet（A10、FP16，對 8.5）最多退步 6%；L4 上 BERT（INT8、停用 FP16，對 8.6）最多退步 70%，解法是在 builder config 啟用 FP16、停用 INT8。
- 資料相依形狀為「隱式」的 tensor 上做卷積，可能比同大小的其他 tensor 慢很多。
- 顯式量化網路中，前有 Q/DQ、後無 Q/DQ 的 group 卷積預期以 INT8-IN-FP32-OUT 混合精度執行，但 Hopper 在輸入通道數很小時可能退回 FP32-IN-FP32-OUT。

## 1.2 TensorRT 10.4.0

### 重點新功能

- 新增 Linux x86_64 與 SBSA 的 **Ubuntu 24.04** 支援。
- 改善 LLM 模型在 FP16、FP8 精度下的 engine 建構時間。
- 以 TensorRT Model Optimizer 的 `onnx_ptq` 工具量化後，Hopper 上多種 vision transformer（ViT、SwinTransformers、DiT、FasterViT）FP8 效能提升。
- 提升 Hopper 上 StableDiffusion v3 的 mmDiT（FP16）效能。
- 新增 Python sample `aliased_io_plugin`：示範以 aliased I/O 對輸入 tensor 做原地（in-place）更新的 plugin。
- 新增 `BlackmanWindow`、`HannWindow`、`HammingWindow` ONNX 運算子支援。

### 相容性

- 測試環境同 10.5.0（TensorFlow 2.13.1、PyTorch ≥ 2.0、ONNX 1.16.0）；支援 CUDA 12.6 ～ 11.0（最新為 12.6、12.5 update 1…，清單與 10.5.0 相同但 12.6 無 update）；驅動需求同上。

### 限制

- 與 10.5.0 相同（FP8 卷積 / MHA 限制、QNX DLA loadable、DLA transpose、`kROUND`/`kSIGN`、normalization opset 建議、weight streaming、隱式量化 API 棄用、共用權重的 Q/DQ 卷積）。

### 棄用與移除

- 自 10.0 起已棄用 Volta 支援，將於 10.5 移除。
- 下列 plugin 的 `IPluginV2` 衍生版本已棄用，改用保留屬性與 I/O 特性的 `IPluginV3` 版本：

| Plugin | 棄用版本 | 取代版本 |
|--------|----------|----------|
| `CustomSkipLayerNormPluginDynamic` | 1、2、3、4 | 5、6、7、8 |
| `CustomEmbLayerNormPluginDynamic` | 2、3 | 4、5 |

### 已修正問題

- FP8 Q/DQ 加在輸入 / 輸出通道非 16 倍數的卷積前會造成 engine 建構失敗，已修正。
- 網路含兩個連續 GEMV（`gemmM` 或 `gemmN == 1` 的 MatrixMultiply）的精度問題，已修正。
- 修正多個效能退步：BERT / Megatron INT8 QDQ（最多 6%，Ampere / Hopper）、PilotNet（Orin、H100，FP16 最多 8%，TF32/FP32 最多 560%）、含 RandomUniform 的網路（最多 300%，對 8.2）、深度推薦網路（H100、TF32，最多 12%）。
- 部分 Transformer 模型（ViT、Swin-Transformer、DETR）INT8（含顯式與隱式量化）比 FP16 慢的問題。
- BERT demo 在 Python 3.11 不支援的問題；Python sample `non_zero_plugin`、`python_plugin` 現在支援 Python 3.12。
- 網路樣式 fc-xelu-bias、conv-xelu-bias（bias 運算在 xelu 之後）的精度問題。
- AArch64 tar 套件內的 `libnvonnxparser_static.a` 原本混有 x86_64 與 AArch64 object 檔，無法在非 x86 平台使用，現在只含 AArch64 object。
- 用 PyPI Python wheel 安裝時，反序列化 version-compatible engine 找不到 lean library；現在不必再設定 `LD_LIBRARY_PATH`。
- 把 INT4 tensor 綁成網路輸出會造成資料損毀；L4T + CUDA 12.4 的記憶體洩漏（改用 CUDA 12.6）；CUDA 12.5 + Windows 上 `fcPlugin`（`CustomFCPluginDynamic`）在某些 GPU 造成 CUDA 錯誤。

### 已知問題

- 大致與 10.5.0 相同，另外：compilation cache 大小對同一網路可能小幅增減；其餘（`getTensorFormatDesc`、`IRecurrenceLayer` 形狀、PyPI 升級、sanitizer、NVRTC、Valgrind、`cuda-compat-11-4`、DLA 精度與效能等）皆如 10.5.0 所列。
- 該版本當時列出的效能問題含：TensorRT-LLM gptj_6b（停用 attention plugin）退步 10%、Temporal Fusion Transformers 退步 10%（Hopper）、DeBERTa 退步 12%（Ampere）、mamba_370m 建構時間退步 45%（已於 10.5.0 修正）。

## 1.3 TensorRT 10.3.0

### 重點新功能

- `IBuilderConfig` 新增 **`setRuntimePlatform`** API，增強 engine 的跨平台相容性：可在與建構時不同的 runtime 平台上執行 TensorRT engine（目前支援在 Linux x86_64 上建構）。
- 縮短 GEMM 含大型權重常數時的 engine 建構時間。
- 新增 Ada Lovelace GPU（SM 89）的 FP8 卷積，限制同 Hopper 的 FP8 卷積。
- 提升 Normalization 與 FP8 量化融合的效能。
- 支援 `IPluginV3` plugin 的輸入輸出配對 aliasing：plugin 須實作 `IPluginV3OneBuildV2` build 能力介面，並啟用 `PreviewFeature::kALIASED_PLUGIN_IO_10_03`。

### 棄用與移除

- 自 10.0 起棄用 Volta 支援，2024/9 之後可能移除。
- 棄用 `ScatterElements` plugin 版本 1，由實作 `IPluginV3` 的版本 2 取代。

### 已修正問題

- Hopper 上並行執行多個 execution context 時偶發卡住。
- ResNet18 / ResNet50 搭配 FP8 卷積的精度問題。
- K 為 0 且 reduction 維度很大時，TopK 可能發生除以零。
- Diffusion 網路 engine 建構可能失敗（解法是啟用 `-stronglyTyped`）。
- Orin 上 ConvNext 相較 9.3 最多退步 10%；含 `GridSample` 的網路相較 9.2 最多退步 4 倍。
- `libnvinfer_lean.so` 增大 10 MB 的問題。
- 多個 Python sample 啟用 Python 3.12 支援；靜態連結 sample 時 `failed to convert GOTPCREL relocation` 的問題（原解法是在 `samples/Makefile.config` 加 `-Wl,--no-relax`）。
- `ISliceLayer` 在 `kCLAMP` / `kFILL` 模式（對應 ONNX `Pad` 的 `constant` / `edge`）且輸入為常數 tensor 時，engine 編譯可能中斷。

### 已知問題（新增）

- 部分已知問題在 10.4.0 修正：FP8 Q/DQ 加在非 16 倍數通道卷積前的建構失敗（暫解：移除這些卷積的 FP8 Q/DQ）、兩個連續 GEMV 的精度問題（暫解：把 MatrixMultiply 輸入 pad 到大於 1 的維度）、INT4 tensor 綁成輸出（暫解：輸出前加 `IDequantizeLayer`）、PyPI wheel 找不到 lean library（暫解：手動把 wheel 安裝目錄加進 `LD_LIBRARY_PATH`，例如 `export LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:/usr/local/lib/python3.10/dist-packages/tensorrt_lean_libs/`）。

## 1.4 TensorRT 10.2.0

### 重點新功能

- 支援 Hopper 上一般的 FP8 卷積。
- 支援 Hopper 上 SeqLen > 512 的 FP8 MHA 融合。
- 改善 `StableDiffusion` 模型的 `InstanceNorm` 與 `GroupNorm` 融合。
- 提升有 HBM 記憶體的 GPU 上 `LayerNorm`、pointwise 與資料搬移（Concat、Slice、Reshape、Transpose）kernel 的 DRAM 使用率。
- `INetworkDefinition` 新增細粒度控制可 refit 權重的 API（僅在建構時使用新的 **`kREFIT_INDIVIDUAL`** builder 旗標才有效，並可與 `kSTRIP_PLAN` 併用，建出 weight-stripped engine）：
  - `markWeightsRefittable`：標記權重為可 refit。
  - `unmarkWeightsRefittable`：取消標記。
  - `areWeightsMarkedRefittable`：查詢權重是否被標記為可 refit。

### 棄用與移除

- 棄用 Volta 支援（2024/9 之後可能移除）。

### 已修正問題

- 啟用 weight streaming 且模型大小超過可用 device 記憶體時，engine 建構失敗。
- 以外部 device 記憶體建立含多個 optimization profile 的 execution context，並在 `setOptimizationProfileAsync` 前呼叫 `setDeviceMemory` / `setDeviceMemoryV2`，造成 weight streaming 效能下降。
- Windows `include` 目錄的標頭檔被編成 UTF-16 而非 UTF-8。
- 10.0、10.1 的 `tensorrt` Python metapackage 沒有 pin 住相依套件 `tensorrt-cu12` 的版本，導致總是安裝最新版 TensorRT。
- 大型模型 OOM 後 TensorRT 沒有釋放記憶體，導致本來放得下的 tactic 也失敗。
- 含「隱式資料相依形狀」bool tensor 的網路，現在可建構 engine。
- `python/efficientdet`、`python/tensorflow_object_detection_api` 的 ONNX 版本相容問題（原解法是鎖定 ONNX 1.14.0）。

### 已知問題（新增）

- `ISliceLayer` 在 `kCLAMP` / `kFILL` 且輸入為常數 tensor 時編譯可能中斷（暫解：使用 10.1）；ResNet18/50 FP8 卷積精度問題（10.3 修正）。
- DLA 時脈問題：變更 `nvpmodel` 電源模式後須重新開機，否則效能下降（細節見 L4T BSP Release Notes）。
- 相較 10.1：A10 上建構 engine 的 CPU 記憶體最多增加 20%；Windows 的 RTX 3070 上 EfficientNets、StableDiffusion CLIP / UNet 最多退步 24%。
- 其餘如 10.5.0 所列。

## 1.5 TensorRT 10.1.0

### 公告

- ONNX GraphSurgeon 不再包含在 TensorRT 套件內，請先移除舊版 Debian / RPM 套件，改用 `pip` 安裝（onnx-graphsurgeon）。

### 重點新功能

- 使用 ONNX parser 時，shape input 可傳給 `IPluginV3` plugin 支援的自訂運算子；以節點屬性 `tensorrt_plugin_shape_input_indices`（整數列表）標示哪些輸入索引要當作 shape input（見 [[TRT1050-DG-Ch10-ExtendingTensorRTWithCustomLayers]]）。
- 新增 sample `non_zero_plugin`（C++ sample `sampleNonZeroPlugin` 的 Python 版）。
- Python binding 原生支援把 `PluginFieldType.INT64` 與 `PluginFieldType.UNKNOWN` 的 `PluginField.data` 當作 NumPy 陣列存取（可用 `tobytes()`、`frombuffer()` 儲存與取回任意 NumPy 陣列）。
- Weight streaming 新 API：`setWeightStreamingBudgetV2`、`getWeightStreamingBudgetV2`、`getWeightStreamingAutomaticBudget`、`getWeightStreamingScratchMemorySize`；weight streaming 現在支援 CUDA graph 與多個 context 並行。
- 新增查詢與設定 `IExecutionContext` device 記憶體大小的 API：`ICudaEngine::getDeviceMemorySizeV2`、`IExecutionContext::setDeviceMemorySizeV2`（V1 版已棄用）。
- 新增原生 layer 支援 ONNX `isNaN`；新增 plugin 支援 ONNX `DeformConv`。
- parser 內部例外現在被封裝，不會洩漏到 parser API 邊界之外。
- `IPluginV3` auto-tuning 時，保證在 `getValidTactics()` 之前，會先以目前被計時的 I/O 格式組合呼叫 `configurePlugin()`，因此可針對不同 I/O 格式組合宣告不同的 tactic 集合。

### 棄用與移除

- 棄用 Volta 支援；棄用 `ROIAlign_TRT` 版本 1（`IPluginV2DynamicExt`），由版本 2（`IPluginV3`）取代。
- 標準 plugin 共享函式庫（`libnvinfer_plugin.so` / `nvinfer_plugin.dll`）現在只匯出 `initLibNvInferPlugins`，不再匯出 `nvinfer1::plugin` namespace 內的任何符號。
- 棄用 `IParser::supportsModel`，改用 `supportsModelV2`、`getNbSubgraphs`、`isSubgraphSupported`、`getSubgraphNodes`。
- 棄用部分 weight streaming API（`setWeightStreamingBudget`、`getWeightStreamingBudget`、`getMinimumWeightStreamingBudget`），由新版取代；棄用 INT8 隱式量化與 calibrator 相關 API。

### 已修正問題

- 交叉編譯 L4T 時 `sampleNonZeroPlugin` 建置失敗；該 sample 不保證 CUDA 次版本相容性。
- `IPluginRegistry::deregisterLibrary()` 不適用於定義了進入點 `getPluginCreators()` 的 plugin 共享函式庫。
- A30 上部分 fused MHA 效能未最佳化；建構 ONNX runtime 的 TensorRT backend 時無法使用預建 parser。
- Polygraphy `engine_from_network` 同時啟用 refittable 與 `strip_plan` 時，權重沒有被 strip。
- 不支援超過 `int32_t` 最大值的 tensor 做 attention 運算（可用 plugin 變通）；API 文件誤稱可 `Cast` 成 INT8（應改用 `QuantizeLinear`）。
- 對 MHA 或 if/while 迴圈做 refit（含顯式量化）時，因 Q/DQ scale 的 `memcpyDeviceToHost` 而很慢。
- StableDiffusion VAE 在 A16、A40 上相較 9.2 最多 9% 的退步；H100（r550 驅動）使用 CUDA graph 時小機率卡住；H100 上高 persistentCache 用量可能造成 GPU 卡住（原解法：限制在 L2 cache 的 40%）；Arm SBSA 上 instance normalization 效能；TensorRT-LLM 在 `StronglyTyped` 模式的問題；L4T 上舊 Compute Sanitizer 卡住；L4T Concord 上 ViT / Swin / BERT（FP16）硬體前向相容性（HFC）損壞；LSTM 網路在啟用 timing cache 且已有既存項目時建構失敗（解法：停用或重建 timing cache）。

### 已知問題（新增）

- `tensorrt` Python metapackage 沒有 pin `tensorrt-cu12` 版本（例如 `pip install tensorrt==10.0.1` 會裝到 `tensorrt-cu12==10.1.0`；解法：直接指定 `tensorrt-cu12` 的完整套件名稱與版本）。
- auto-tuning 時若配置失敗，已配置的 GPU 記憶體可能沒有被正確釋放，使建構期記憶體用量大於推論期。
- 含隱式資料相依形狀的 bool tensor 的網路很可能建構失敗（10.2 修正）。
- 啟用 weight streaming 時，若模型大於可用 device 記憶體會建構失敗（10.2 修正）；StableDiffusion 網路在 Windows 與 Linux 之間有效能差距。
- 其餘如 10.5.0 所列（含 yolo_v3_onnx 不支援 Python 3.12，10.2 補上）。

## 1.6 TensorRT 10.0.1（GA）

### 公告

- 10.0.0 EA 的 Linux x86 版本最低 glibc 為 2.28；10.0.1 GA 還原了這項工具鏈變更，相容 glibc 2.17（TensorRT 8.6 的最低需求）。
- 自 10.0 起不再正式支援 RedHat / CentOS 7.x；開始支援 RedHat / Rocky Linux 9.x。
- 自 10.0 起停止支援 Python 3.6、3.7；新增 Python 3.12 支援。

### 重點新功能

- TensorRT 10 受 Nsight Deep Learning Designer 2024.1（Early Access）支援。
- ONNX parser 在 `parse()` 失敗時，會回傳所有可靜態判定為不支援的節點清單，含節點名稱、類型、失敗原因，以及節點若在 ONNX local function 內時的 function 堆疊；可查詢錯誤數量。
- **Debug Tensors**：新增 API 在建構時把 tensor 標記為 debug tensor；執行期每次該 tensor 被寫入，就會以值、型別、維度呼叫使用者定義的 callback。
- **Runtime Allocation**：`createExecutionContext` 現在可指定 execution context device 記憶體的配置策略（`kSTATIC`、`kON_PROFILE_CHANGE`、`kUSER_MANAGED`）；使用者自行管理時，新增 `updateDeviceMemorySizeForShapes` 可依實際輸入形狀查詢所需大小。
- 新增 Python sample `sample_weight_stripping`：示範由 ONNX 模型建構並 refit weight-stripped engine。
- 新增 **`REFIT_IDENTICAL`** 旗標：讓 builder 在「將以與建構時相同的權重 refit」的假設下最佳化；搭配 `kSTRIP_PLAN` 可在部署時（例如 plan 與權重分開出貨）縮小 plan。
- **Weight Streaming**：builder 新增 `kWEIGHT_STREAMING` 旗標與一組 runtime 串流預算 API，讓大於 device 記憶體的強型別模型可在該裝置上執行（例：32 GB 權重的強型別模型可在小於 32 GB VRAM 的裝置上執行）。
- `tensorrt` Debian / RPM metapackage 現在也會安裝 Python binding 套件（`python3-libnvinfer`、`-lean`、`-dispatch`），不再需要另外安裝 `python3-libnvinfer-dev(el)`。
- **V3 plugin**：新一代自訂 layer，plugin 實作 `IPluginV3`、搭配實作 `IPluginCreatorV3One` 的 creator；新功能包括資料相依輸出形狀、shape tensor 輸入、自訂 tactic、timing caching 等。plugin registry 新增 key-value 儲存區，可註冊並查找使用者定義的資源。
- 新增 **`kTACTIC_SHARED_MEMORY`** 旗標，控制 TensorRT backend CUDA kernel 使用的 shared memory 總預算（TensorRT 需與其他應用程式共用 GPU 時有用，預設為 device 最大能力）。
- QAT Transformer 網路現在可搭配 refit。
- **INT4 Weight Only Quantization（WoQ）**：支援以 INT4 壓縮權重（僅 Hopper）；WoQ 會做額外複製而增加延遲，之後版本會繼續最佳化。
- **Block Quantization**：新增區塊量化模式，可以較高粒度設定 scale（僅 INT4 WoQ 支援）。

### 破壞性 API 變更（Breaking API Changes）

- **Windows ABI**：10.0 GA 相對 10.0 EA 破壞 ABI 相容性，DLL 檔名加上 TensorRT 主版本：`nvinfer.dll` 改為 `nvinfer_10.dll`（其他 DLL 同樣模式）。
- TensorRT 9.0 起，因新增 INT64 資料型別，含 INT64 I/O 的 ONNX 模型需要 INT64 binding（先前是 INT32 binding）。
- 10.0 GA 強制執行「不可直接 include `NvInferRuntimeBase.h`」（8.6 引入該標頭時只是文件說明）。
- TensorRT 9.0 移除 `ICaffeParser`、`IUffParser` 與相關類別函式（`nvcaffeparser1::*`、`nvuffparser::*`、`nvinfer1::utils::reshapeWeights` 等），隨之移除 `libnvparsers`；`uff`、`graphsurgeon` 與相關網路也自套件移除。
- `TacticSource::kCUDNN`、`TacticSource::kCUBLAS` 預設停用；對應旗標未設定時，`IPluginV2Ext::attachToContext` 的 `cudnnContext*`、`cublasContext*` 參數會是 `nullptr`。
- `IPluginCreator` 新增基底類別 `IPluginCreatorInterface`；`IPluginRegistry::deregisterCreator` / `registerCreator` 新增接收 `IPluginCreatorInterface` 參考的 overload。

### 相容性

- 測試環境：TensorFlow 2.12.0、PyTorch ≥ 2.0、ONNX 1.15.0；支援 CUDA 12.4 update 1 ～ 11.0 update 3；驅動需求同上。

### 棄用與移除

- 棄用 Volta 支援（將自 10.2 移除，後來順延到 10.5）。
- 棄用 `kWEIGHTLESS` builder 旗標，由 `kSTRIP_PLAN` 取代（`kSTRIP_PLAN` 搭配 `kREFIT` 或新的 `kREFIT_IDENTICAL`，兩者都沒設定時預設為後者）。
- 10.0 移除了相較 9.3 與更早版本已棄用的 API（皆是 2023/3 之前棄用的）；8.6、9.x、10.0 之間仍預期維持 Version Compatibility。
- **移除 implicit batch 支援**，網路一律為 explicit batch。
- 棄用 `TacticSource::kCUDNN`、`kCUBLAS`；棄用 `IPluginV2DynamicExt`、`IPluginV2IOExt`、`IPluginCreator`，一律改實作 `IPluginV3` 與其 creator（遷移見 遷移說明見 [[TRT1050-DG-Ch10-ExtendingTensorRTWithCustomLayers]]）；移除 `IPluginCreator::getTensorRTVersion()`。
- 棄用 `IPluginRegistry` 的 `registerCreator(IPluginCreator&)`（改用 `IPluginCreatorInterface&` overload）、`deregisterCreator(IPluginCreator const&)`、`getPluginCreator`（改用 `getCreator`）、`getPluginCreatorList`（改用 `getAllCreators`）。

### 已棄用 API 保留期限

- 10.0 棄用者保留到至少 2025/3；9.3 → 2025/1；9.2 → 2024/11；9.1 → 2024/10；9.0 → 2024/8。

### 已知問題與限制

- 此版本的已修正問題與已知問題大致為 10.1.0 之前累積的清單，其中多數在後續版本（10.1～10.5）已修正，細節請見官方頁面。

## 1.7 TensorRT 10.0.0 Early Access（EA）

- 內容大致與 10.0.1 GA 相同，差異如下：
  - Linux x86 版本的最低 glibc 為 2.28（預期相容 RedHat 8.x 及衍生版、Ubuntu 20.04 及更新版）；此工具鏈變更在 10.0.1 GA 還原。
  - **INT4 Weight Only Quantization 為硬體無關（hardware agnostic）**（GA 版限 Hopper）；Block Quantization 同樣提供。
  - Windows DLL 改名（`nvinfer.dll` → `nvinfer_10.dll`）的相容性破壞，在 EA 為「預告」，在 GA 版才實際發生。
  - 重點新功能（Nsight Deep Learning Designer、ONNX parser 不支援節點清單、Debug Tensors、Runtime Allocation、`sample_weight_stripping`、`REFIT_IDENTICAL`、Weight Streaming、metapackage 變更、V3 plugin 與 plugin registry key-value store、`kTACTIC_SHARED_MEMORY`）與 10.0.1 GA 相同；「QAT Transformer 網路可 refit」為 GA 新增。
  - 破壞性 API 變更與相容性測試環境（TensorFlow 2.12.0、PyTorch ≥ 2.0、ONNX 1.15.0）相同。

---
上一篇：[[TRT1050-RN-Intro]]｜索引：[[tensorRT/v10.5.0/ReleaseNotes/_index|索引]]｜下一篇：[[TRT1050-RN-Ch02-TensorRTRelease9XX]]
