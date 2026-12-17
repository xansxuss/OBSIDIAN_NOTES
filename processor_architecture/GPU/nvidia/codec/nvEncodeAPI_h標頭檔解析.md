---
title: Video Codec SDK 12.0.16 標頭檔解析 - nvEncodeAPI.h（NVENC 硬體編碼器 C API）
source: Video_Codec_SDK_12.0.16/Interface/nvEncodeAPI.h
author: NVIDIA
published:
created: 2026-12-11
description: NVENC硬體編碼器底層C API標頭檔,依功能分類說明函式指標表NV_ENCODE_API_FUNCTION_LIST、初始化參數NV_ENC_INITIALIZE_PARAMS/NV_ENC_CONFIG、編解碼器與預設檔GUID、緩衝區格式與碼率控制模式列舉
categorization: processor_architecture/GPU/nvidia/codec
tags:
  - NVIDIA
  - VideoCodecSDK
  - NVENC
  - header-reference
---

# nvEncodeAPI.h 標頭檔解析（NVENC 硬體編碼器 C API）

> 這是 Video Codec SDK 編碼端的底層 C API 標頭檔，與解碼端的 [[cuviddec_h標頭檔解析]]、[[nvcuvid_h標頭檔解析]] 相對應。[[NvEncoder類別解析]] 介紹的 C++ 封裝類別，內部就是呼叫本標頭檔定義的函式表與結構體；本篇直接說明這層最底層的 C API 本身，適合需要繞過官方 C++ 封裝、自行實作最精簡介接層時參考（對照 x86_NVIDIA_dGPU_硬體解編碼研究筆記.md 先前對解碼端最精簡流程的探討）。

## 一、API 進入點：動態載入 + 函式指標表

```c
NVENCSTATUS NvEncodeAPICreateInstance(NV_ENCODE_API_FUNCTION_LIST *functionList);
NVENCSTATUS NvEncodeAPIGetMaxSupportedVersion(uint32_t* version);

typedef struct _NV_ENCODE_API_FUNCTION_LIST {
    uint32_t version;
    PNVENCOPENENCODESESSION    nvEncOpenEncodeSession;     // 建立編碼器session
    PNVENCINITIALIZEENCODER    nvEncInitializeEncoder;      // 依NV_ENC_INITIALIZE_PARAMS初始化硬體編碼器
    PNVENCENCODEPICTURE        nvEncEncodePicture;          // 送入一張未壓縮影格進行編碼
    PNVENCGETENCODEDFRAMEWITHID nvEncGetEncodedFrame;        // 取回已編碼完成的壓縮封包
    PNVENCDESTROYENCODER       nvEncDestroyEncoder;         // 銷毀編碼器session
    PNVENCRECONFIGUREENCODER   nvEncReconfigureEncoder;     // 執行期動態調整編碼參數
    // ... 共數十個函式指標,涵蓋緩衝區管理/能力查詢/非同步事件/MV輸出等
} NV_ENCODE_API_FUNCTION_LIST;
```
與 NVDEC 端的 `nvcuvid.h` 相同設計哲學：所有 API 都透過一個版本化的函式指標表動態取得，而非直接連結函式庫符號，讓驅動程式可以在不改變應用程式二進位相容性的前提下，於函式表內新增/替換實作——這也是為什麼 [[NvEncoder類別解析]] 的 `LoadNvEncApi()` 第一步永遠是先呼叫 `NvEncodeAPICreateInstance()` 填好這張表，之後所有操作都透過表內的函式指標呼叫。

## 二、編碼器與預設檔識別：GUID 常數

```c
static const GUID NV_ENC_CODEC_H264_GUID = {...};
static const GUID NV_ENC_CODEC_HEVC_GUID = {...};
static const GUID NV_ENC_CODEC_AV1_GUID  = {...};

static const GUID NV_ENC_PRESET_P1_GUID = {...};   // 最快,品質最低
// P2 ~ P6 依序提升品質/犧牲速度
static const GUID NV_ENC_PRESET_P7_GUID = {...};   // 最高品質,最慢
```
NVENC 不像傳統軟體編碼器用數字或字串指定編解碼器與品質預設，而是用 128-bit 的 GUID（與 Windows COM 介面慣例一致，因 NVENC API 最早是為 Windows 平台設計）——`P1`~`P7` 這套新式預設檔命名（取代更早期 SDK 版本中 `LOW_LATENCY`/`HQ`/`DEFAULT` 等語意化命名）對應的是速度與品質的權衡光譜，數字越大畫質/壓縮效率越高但編碼耗時也越長，搭配 `NV_ENC_TUNING_INFO`（如 `NV_ENC_TUNING_INFO_HIGH_QUALITY`/`LOW_LATENCY`/`ULTRA_LOW_LATENCY`/`LOSSLESS`）可進一步針對特定應用場景（直播/會議/離線轉檔）微調該預設檔的內部參數組合。

## 三、核心參數結構體

```c
typedef struct _NV_ENC_INITIALIZE_PARAMS {
    GUID encodeGUID; GUID presetGUID;             // 編解碼器與預設檔選擇
    uint32_t encodeWidth, encodeHeight;           // 編碼解析度
    uint32_t maxEncodeWidth, maxEncodeHeight;      // 若需支援Reconfigure動態改解析度,須預先宣告最大值
    uint32_t frameRateNum, frameRateDen;           // 畫面率(分數表示,如30000/1001=29.97fps)
    NV_ENC_CONFIG* encodeConfig;                   // 指向詳細編碼參數結構(見下)
    NV_ENC_TUNING_INFO tuningInfo;
    uint32_t enablePTD;                            // Picture Type Decision交由編碼器自動判斷
    uint32_t enableEncodeAsync;                    // 非同步編碼模式(Windows專用,搭配事件物件通知完成)
} NV_ENC_INITIALIZE_PARAMS;

typedef struct _NV_ENC_CONFIG {
    NV_ENC_RC_PARAMS rcParams;        // 碼率控制參數
    uint32_t gopLength;                // GOP長度(I-frame間隔)
    uint32_t frameIntervalP;           // P-frame間隔(用於控制B-frame數量)
    // ... 依codecGUID不同,還有H264/HEVC/AV1各自的擴充編碼參數子結構
} NV_ENC_CONFIG;
```
`NV_ENC_INITIALIZE_PARAMS` 是建立編碼器 session 時傳入 `nvEncInitializeEncoder()` 的頂層參數，其中 `encodeConfig` 指向的 `NV_ENC_CONFIG` 才是真正控制畫質/碼率/GOP結構等編碼行為的細節參數——這種「頂層session參數 + 巢狀詳細編碼參數」的兩層結構，讓同一個 `NV_ENC_CONFIG` 可以在呼叫 `Reconfigure()` 時單獨重新套用，而不需要重建整個 session。

## 四、碼率控制模式：`NV_ENC_PARAMS_RC_MODE`

```c
typedef enum NV_ENC_PARAMS_RC_MODE {
    NV_ENC_PARAMS_RC_CONSTQP = 0x0,   // 固定QP(量化參數),畫質穩定但檔案大小難預測
    NV_ENC_PARAMS_RC_VBR     = 0x1,   // 可變位元率,在目標平均位元率下允許波動以維持畫質
    NV_ENC_PARAMS_RC_CBR     = 0x2,   // 固定位元率,串流/直播應用的標準選擇(頻寬可預測)
} NV_ENC_PARAMS_RC_MODE;
```
對照 streaming_media/codec/Video_Compression_and_Streaming/Bitrate_Control_RBR_CBR_VBR 筆記中關於碼率控制策略的一般性說明，NVENC 把這套業界標準概念直接對應成 `rcParams.rateControlMode` 這個列舉——`CONSTQP` 適合品質優先、不在意檔案大小的離線轉檔；`CBR` 適合直播等對頻寬有嚴格限制的即時串流場景；`VBR` 則是兩者的折衷。

## 五、輸入/輸出緩衝區格式：`NV_ENC_BUFFER_FORMAT`

```c
typedef enum NV_ENC_BUFFER_FORMAT {
    NV_ENC_BUFFER_FORMAT_NV12 = 0x1,       // 8-bit YUV 4:2:0 半平面(與NVDEC解碼輸出原生格式一致)
    NV_ENC_BUFFER_FORMAT_YV12,
    NV_ENC_BUFFER_FORMAT_IYUV,
    NV_ENC_BUFFER_FORMAT_YUV444,
    NV_ENC_BUFFER_FORMAT_YUV420_10BIT,     // P010,10-bit HDR內容
    NV_ENC_BUFFER_FORMAT_ARGB,
    NV_ENC_BUFFER_FORMAT_ABGR,
    // ...
} NV_ENC_BUFFER_FORMAT;
```
值得注意的是 `NV_ENC_BUFFER_FORMAT_NV12` 與 NVDEC 解碼器原生輸出格式完全一致——這不是巧合，而是刻意設計：當應用情境是「解碼後直接重新編碼」（轉碼/Transcode，見 [[VideoCodecSDK1216-AppTranscode-01-AllSamples]]）時，NVDEC 的輸出緩衝區可以不經任何格式轉換，直接作為 NVENC 的輸入緩衝區使用（只要兩者都在同一個 CUDA context 內），這是 Video Codec SDK 「零拷貝轉碼管線」的格式相容性基礎。

## 六、錯誤碼：`NVENCSTATUS`

標頭檔中定義了超過 350 個 `NV_ENC_ERR_*` 開頭的錯誤碼常數（實際出現次數為356，含註解與定義），涵蓋從參數驗證（`NV_ENC_ERR_INVALID_PARAM`）、裝置狀態（`NV_ENC_ERR_INVALID_DEVICE`/`NV_ENC_ERR_DEVICE_NOT_EXIST`）、到編碼器內部狀態機錯誤（`NV_ENC_ERR_ENCODER_NOT_INITIALIZED`/`NV_ENC_ERR_ENCODER_BUSY`）等各層面，[[NvEncoder類別解析]] 中的 `NVENCException` 類別就是把這些 `NVENCSTATUS` 錯誤碼包裝成 C++ 例外物件向上拋出，讓呼叫端可以用標準 try/catch 處理 NVENC 的錯誤情況。

## 相關筆記

- [[NvEncoder類別解析]]（本標頭檔 C API 的 C++ 封裝層，實際使用時的主要介面）
- [[cuviddec_h標頭檔解析]]、[[nvcuvid_h標頭檔解析]]（解碼端對應的底層標頭檔，設計哲學一致：版本化函式指標表 + GUID/列舉識別碼）
- [[VideoCodecSDK1216-AppEncode-01-AllSamples]]（實際呼叫本 API 的編碼範例程式）
