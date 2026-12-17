---
title: Video Codec SDK 12.0.16 核心類別解析 - NvEncoder（硬體編碼器封裝類別家族）
source: Video_Codec_SDK_12.0.16/Samples/NvCodec/NvEncoder/{NvEncoder.h/.cpp, NvEncoderCuda, NvEncoderD3D11, NvEncoderD3D12, NvEncoderGL, NvEncoderOutputInVidMemCuda, NvEncoderOutputInVidMemD3D11}
author: NVIDIA
published:
created: 2026-12-11
description: NVENC硬體編碼器的C++封裝基底類別NvEncoder，依功能分類逐一說明初始化/編碼/重設參數/資源管理,並對照CUDA/D3D11/D3D12/GL等多種輸入緩衝區後端子類別
categorization: processor_architecture/GPU/nvidia/codec
tags:
  - NVIDIA
  - VideoCodecSDK
  - NVENC
  - NvEncoder
  - HardwareEncode
  - class-reference
---

# NvEncoder 類別解析（NVENC 硬體編碼器封裝類別家族）

> 這是 Video Codec SDK 範例程式庫中與 [[NvDecoder類別解析]] 相對應的「編碼端」核心封裝類別。`NvEncoder` 是一個抽象基底類別（持有兩個 pure virtual 函式 `AllocateInputBuffers()`/`ReleaseInputBuffers()`），本身不直接可用；實際使用時依輸入影格的來源記憶體型態，選擇對應的子類別：`NvEncoderCuda`（CUDA device memory 輸入，最常見）、`NvEncoderD3D11`/`NvEncoderD3D12`（Direct3D 紋理輸入）、`NvEncoderGL`（OpenGL 紋理輸入），以及進一步從 `NvEncoderCuda`/`NvEncoderD3D11` 衍生、讓編碼輸出的壓縮串流也留在顯示記憶體內（而非複製回 CPU）的 `NvEncoderOutputInVidMemCuda`/`NvEncoderOutputInVidMemD3D11`。所有子類別都呼叫底層 `nvEncodeAPI.h` 定義的 NVENC 函式表（見 [[nvEncodeAPI_h標頭檔解析]]），`NvEncoder` 的角色就是把那一整套 C 風格函式指標表，封裝成一個物件導向、易於呼叫的 C++ 介面。

## 一、基底類別 NvEncoder——通用編碼流程骨架

### 1. 初始化：`LoadNvEncApi()` → `CreateEncoder()`

```cpp
void NvEncoder::LoadNvEncApi() {
    // 動態載入 libnvidia-encode.so（Linux）或 nvEncodeAPI64.dll（Windows），
    // 呼叫 NvEncodeAPICreateInstance() 填入 NV_ENCODE_API_FUNCTION_LIST 函式指標表到 m_nvenc 成員
}
void NvEncoder::CreateEncoder(const NV_ENC_INITIALIZE_PARAMS* pEncoderParams) {
    // 呼叫 m_nvenc.nvEncInitializeEncoder() 真正建立硬體編碼器 session
    // 並依設定的輸入緩衝區數量，呼叫子類別實作的 AllocateInputBuffers() 配置輸入紋理/緩衝區
}
```
建構子不直接建立編碼器 session，而是先透過 `LoadNvEncApi()` 取得整套 NVENC 函式指標，再由呼叫端準備好 `NV_ENC_INITIALIZE_PARAMS` 參數結構後呼叫 `CreateEncoder()` 才真正建立 session——這個「先配置參數、再建立」的兩階段流程，讓應用程式有機會先用 `CreateDefaultEncoderParams()` 產生一組合理的預設值，再視需要覆寫個別欄位。

### 2. `CreateDefaultEncoderParams()`——合理預設值產生器

```cpp
void NvEncoder::CreateDefaultEncoderParams(NV_ENC_INITIALIZE_PARAMS* pParams, GUID codecGuid, GUID presetGuid, NV_ENC_TUNING_INFO tuningInfo) {
    pParams->encodeGUID = codecGuid;      // 例如 NV_ENC_CODEC_H264_GUID / HEVC_GUID / AV1_GUID
    pParams->presetGUID = presetGuid;     // 例如 NV_ENC_PRESET_P1_GUID(最快)~P7_GUID(最高品質)
    pParams->frameRateNum = 30; pParams->frameRateDen = 1;
    pParams->enablePTD = 1;               // Picture Type Decision交給編碼器自動判斷(I/P/B frame type)
    m_nvenc.nvEncGetEncodePresetConfigEx(m_hEncoder, codecGuid, presetGuid, tuningInfo, &presetConfig);  // 向驅動查詢該編碼器+預設組合的建議設定
    pParams->encodeConfig->rcParams.rateControlMode = NV_ENC_PARAMS_RC_CONSTQP;   // 預設為固定QP模式,應用程式通常會再覆寫成CBR/VBR
}
```
這個函式示範了 NVENC 的設計慣例：編碼參數不是應用程式從零手刻，而是先指定「編碼器」（H.264/HEVC/AV1 的 GUID）與「預設檔」（P1 最快～P7 最高品質的 GUID，對照 [[nvEncodeAPI_h標頭檔解析]] 的預設檔列表），向驅動查詢一組出廠建議設定（`nvEncGetEncodePresetConfigEx`），再依應用需求覆寫碼率控制模式（CQP/CBR/VBR）、GOP 長度等個別欄位——這比手動填滿整個 `NV_ENC_CONFIG` 結構體安全得多，能避免遺漏必填欄位導致的初始化失敗。

### 3. 編碼主迴圈：`EncodeFrame()` / `DoEncode()` / `GetEncodedPacket()`

```cpp
// 應用端取得輸入緩衝區 → 填入未壓縮影格資料 → 呼叫:
encoder.EncodeFrame(vPacket, pPicParams);
//   內部: MapResources() 把CUDA/D3D輸入資源對應成NVENC能存取的NV_ENC_INPUT_PTR
//        → DoEncode() 呼叫 m_nvenc.nvEncEncodePicture() 實際送入硬體編碼器
//        → GetEncodedPacket() 從輸出緩衝區佇列取出已完成的壓縮封包,填入vPacket供應用端寫檔/傳輸
```
`EncodeFrame()` 是最常用的進入點：應用程式先透過 `GetNextInputFrame()`（子類別實作）取得下一個可寫入的輸入緩衝區控制代碼，填好未壓縮像素資料後呼叫 `EncodeFrame()`，函式內部完成「資源映射 → 送交硬體編碼 → 取回壓縮輸出」整個流程，並透過 `vPacket`（`std::vector<std::vector<uint8_t>>`，因為 B-frame 等情況下一次呼叫可能對應多個輸出封包）把結果交還。串流結束時呼叫 `EndEncode()`（內部送出 `SendEOS()` 讓編碼器清空內部緩衝的未輸出影格，再呼叫一次 `GetEncodedPacket()` 取出剩餘輸出）。

### 4. `Reconfigure()`——執行期動態調整編碼參數

```cpp
bool NvEncoder::Reconfigure(const NV_ENC_RECONFIGURE_PARAMS *pReconfigureParams);
```
對應 [[NvDecoder類別解析]] 的 `setReconfigParams()`，編碼端也有自己的 Reconfigure API：可在編碼進行中動態調整碼率、解析度等參數（例如依網路頻寬變化即時調整 CBR 目標位元率），而不需要銷毀重建整個編碼器 session——這對串流應用（如即時直播轉碼）的自適應碼率控制非常關鍵。

### 5. 運動估計專用模式（ME-only Mode）

```cpp
void NvEncoder::RunMotionEstimation(std::vector<uint8_t> &mvData);
NVENCSTATUS NvEncoder::DoMotionEstimation(NV_ENC_INPUT_PTR inputBuffer, NV_ENC_INPUT_PTR inputBufferForReference, NV_ENC_OUTPUT_PTR outputBuffer);
```
NVENC 硬體除了完整編碼功能外，也能單獨只跑「運動估計」這一個子階段（輸入兩張影格，輸出運動向量資料，不產生壓縮碼流）——這讓應用程式可以把 NVENC 硬體當成一個通用的高速運動估計加速器使用（例如用於光流估算或動態補償相關演算法），而不一定要完整走過編碼壓縮流程。

## 二、子類別差異：依輸入緩衝區記憶體型態分流

| 子類別 | 繼承自 | 輸入緩衝區型態 | `AllocateInputBuffers()` 實作重點 |
|---|---|---|---|
| `NvEncoderCuda` | `NvEncoder` | CUDA device memory (`CUdeviceptr`) | 用 `cuMemAllocPitch` 配置 CUDA 線性記憶體作為輸入緩衝池 |
| `NvEncoderD3D11` | `NvEncoder` | `ID3D11Texture2D` | 建立 D3D11 紋理陣列作為輸入緩衝池 |
| `NvEncoderD3D12` | `NvEncoder` | `ID3D12Resource` | 建立 D3D12 Committed Resource 作為輸入緩衝池 |
| `NvEncoderGL` | `NvEncoder` | OpenGL Texture | 建立 OpenGL 紋理物件，透過 CUDA/GL 互通機制註冊給 NVENC |
| `NvEncoderOutputInVidMemCuda` | `NvEncoderCuda` | 同上，額外啟用輸出留在顯存 | 繼承 CUDA 輸入緩衝邏輯，並要求建構時傳入 `bOutputInVideoMemory=true`，壓縮後的碼流緩衝區同樣配置在 GPU 記憶體上 |
| `NvEncoderOutputInVidMemD3D11` | `NvEncoderD3D11` | 同上 | 同左，D3D11 版本 |

所有子類別都只需覆寫 `AllocateInputBuffers()`/`ReleaseInputBuffers()` 這兩個 pure virtual 函式，應用端呼叫 `GetNextInputFrame()`（基底類別提供，回傳目前可寫入的緩衝區控制代碼）即可取得對應型態的緩衝區填入像素資料，其餘 `EncodeFrame()`/`Reconfigure()`/`EndEncode()` 等介面完全共用——這正是以繼承體系處理「同一套編碼邏輯、多種輸入來源」的典型 C++ 設計模式。

**輸出留存顯存（Output in Video Memory）**是一個獨立於輸入來源的正交特性：一般情況下編碼完成的壓縮碼流會複製回 CPU 記憶體供應用程式寫檔或傳輸，但若後續處理（例如直接透過 GPU 推送到網路卡做 GPUDirect RDMA 傳輸，可對照使用者 [[cufile-gds]] 研究的 GPUDirect Storage 概念）不需要碼流進入 CPU，`NvEncoderOutputInVidMemCuda`/`NvEncoderOutputInVidMemD3D11` 讓輸出緩衝區也留在顯示記憶體內，進一步減少不必要的 PCIe 傳輸。

## 相關筆記

- [[NvDecoder類別解析]]（對應的解碼端核心封裝類別，架構與設計哲學高度對稱）
- [[nvEncodeAPI_h標頭檔解析]]（本類別所封裝的底層 C API 函式表與結構體定義）
- [[cuviddec_h標頭檔解析]]、[[nvcuvid_h標頭檔解析]]（解碼端對應的底層標頭檔）
- [[hw-decode-pipeline]]（使用者跨 dGPU/iGPU 硬體解碼 pipeline 專案，未來若擴展到編碼端可直接參考此類別體系）
- [[cufile-gds]]（GPUDirect Storage 概念，與「輸出留存顯存」設計理念相關）
