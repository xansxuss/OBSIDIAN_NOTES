---
title: nvcuvid.h 標頭檔解析（NVDEC 視訊來源與解析器 API）
source: nvcuvid.h（NVIDIA Video Codec SDK 本機標頭檔）
author: NVIDIA Corporation
published: 
created: 2026-10-21
description: 依功能分類逐行解析 NVIDIA nvcuvid.h 的視訊來源（Video Source）與視訊解析器（Video Parser）高階輔助 API。
categorization: GPU 硬體解碼（NVDEC）／C API 標頭檔閱讀
tags:
  - nvdec
  - nvcuvid
  - nvidia-video-codec-sdk
  - hardware-decode
  - video-parser
  - demuxer
  - callback
  - c-api
  - 標頭檔閱讀
---

# nvcuvid.h 標頭檔解析

> [!info] 建議存放路徑
> `processor_architecture/GPU/nvidia/codec/nvcuvid_h標頭檔解析.md`
> 與 [[NvCodecUtils]]、[[NvDecoder類別解析]] 同層（見文末「相關筆記」）。

## 0. 一句話定位

`nvcuvid.h` 是 NVDECODE API 的**高階輔助層**，只做兩件事：

1. **Video Source（視訊來源）**：給檔名，內部開一條**解多工（demux）執行緒**，把封包用回呼丟給你。
2. **Video Parser（視訊解析器）**：吃**位元流封包**，解析 SPS／PPS 等參數集，再用**三個主要回呼**驅動硬體解碼。

真正的「硬體解碼器本體」（`cuvidCreateDecoder`、`cuvidDecodePicture`、`cuvidMapVideoFrame` …）以及 `CUVIDPICPARAMS`、`cudaVideoCodec`、`cudaVideoChromaFormat` 等型別，**不在本檔**，而是在第 38 行 `#include` 進來的 `cuviddec.h`。

```mermaid
flowchart LR
    F[檔案 / 串流] -->|路徑 A：內建| S[CUvideosource<br/>內部 demux 執行緒]
    F -->|路徑 B：自備 demuxer<br/>如 FFmpeg| P0[自行取得封包]
    S -->|pfnVideoDataHandler| PK[CUVIDSOURCEDATAPACKET]
    P0 --> PK
    PK -->|cuvidParseVideoData| PA[CUvideoparser]
    PA -->|1. pfnSequenceCallback| SEQ[建立 / 重建 decoder]
    PA -->|2. pfnDecodePicture| DEC[cuvidDecodePicture]
    PA -->|3. pfnDisplayPicture| DIS[cuvidMapVideoFrame 取影格]
```

> [!tip] 實務重點
> 實務上（例如 NVIDIA 範例的 `NvDecoder`，見 [[NvDecoder類別解析]]）幾乎都走**路徑 B**：自己用 FFmpeg（[[libavformat詳細教學_6_0]]、[[AVPacket]]）解多工，只拿 `CUvideoparser` 這一半。原因見第 9.4 節：內建 source 沒有完整的音訊 demuxer。

---

## 1. 功能分類總覽

| 分類 | 內容 | 行號 |
|---|---|---|
| A. 檔頭與編譯相容 | include guard、`extern "C"` | L35–42 |
| B. 基礎型別與常數 | `CUvideosource`、`CUvideoparser`、`CUvideotimestamp`、`MAX_CLOCK_TS` | L44–54 |
| C. 列舉 | `cudaVideoState`、`cudaAudioCodec`、`CUvideopacketflags`、`CUvideosourceformat_flags` | L62–80、L281–289、L336–338 |
| D. 影片格式資訊 | `CUVIDEOFORMAT`、`CUVIDEOFORMATEX`、`CUVIDAV1SEQHDR`、`CUVIDOPERATINGPOINTINFO` | L136–257 |
| E. SEI 與 HEVC 時間碼 | `HEVCTIMECODESET`、`HEVCSEITIMECODE`、`CUSEIMESSAGE`、`CUVIDSEIMESSAGEINFO` | L87–128、L225–231 |
| F. 音訊格式 | `CUAUDIOFORMAT` | L265–273 |
| G. 資料封包 | `CUVIDSOURCEDATAPACKET`、`PFNVIDSOURCECALLBACK` | L298–308 |
| H. Video Source API | `CUVIDSOURCEPARAMS` + 7 個函式 | L317–400 |
| I. Video Parser 回呼與輸出 | `CUVIDPARSERDISPINFO`、5 個回呼型別 | L408–437 |
| J. Video Parser API | `CUVIDPARSERPARAMS` + 3 個函式 | L444–491 |

> [!note] 看到的慣例
> 註解中的 `IN:` 代表呼叫者要填的欄位，`OUT:` 代表函式／回呼會填給你的欄位。讀結構時先看這個標記，就知道誰負責寫入。

---

## 2. A：檔頭與編譯相容（L35–42）

```c
#if !defined(__NVCUVID_H__)   // L35：include guard，避免標頭被重複引入而重複定義
#define __NVCUVID_H__         // L36：第一次引入時定義巨集，之後 #if 為假就整個跳過

#include "cuviddec.h"         // L38：引入解碼器本體 API 與 CUDA 基本型別（CUresult、CUDAAPI…）

#if defined(__cplusplus)      // L40：若由 C++ 編譯器處理
extern "C" {                  // L41：以 C 連結方式（不做名稱修飾 name mangling）匯出符號
#endif                        // L42：這樣 C 與 C++ 專案都能連結同一份函式庫
```

- 檔尾 L495–499 是對應的 `}` 與 `#endif`，必須成對。
- `CUDAAPI` 定義於 CUDA 標頭，Windows 為呼叫慣例（`__stdcall`），其他平台通常為空。**回呼函式的宣告也要加上 `CUDAAPI`**，否則在 Windows 上呼叫慣例不符會出錯。
- `extern "C"` 的原理可延伸閱讀 [[SDK標頭檔閱讀教學]]。

---

## 3. B：基礎型別與常數（L44–54）

```c
#define MAX_CLOCK_TS 3          // L44：HEVC 時間碼 SEI 一次最多攜帶 3 組時間戳記（供 L114 陣列大小用）

typedef void *CUvideosource;    // L52：視訊來源「物件控制代碼」，實際內容對使用者不透明
typedef void *CUvideoparser;    // L53：視訊解析器「物件控制代碼」，同樣不透明
typedef long long CUvideotimestamp; // L54：時間戳記，64 位元整數（預設單位為 10 MHz 時鐘）
```

> [!tip] 不透明控制代碼（Opaque Handle）
> `void *` 搭配 typedef 就是 C 風格的 opaque handle：使用者拿得到指標，但看不到內部結構，也無法誤改。與 C++ 的 [[C++_Opaque_Handle_不透明控制程式碼）]]、[[C++_Pimpl_手法]] 是同一個設計想法。
> 好處：函式庫日後更改內部實作，不會破壞使用者的二進位相容性（ABI）。

`CUvideotimestamp` 的單位：`ulClockRate`（Hz）設 0 時預設為 10,000,000 Hz（10 MHz），也就是 1 個單位 = 0.1 微秒。

---

## 4. C：列舉

### 4.1 `cudaVideoState`：來源狀態（L62–66）

```c
typedef enum {
    cudaVideoState_Error   = -1, // 錯誤狀態（來源無效）
    cudaVideoState_Stopped = 0,  // 已停止，或已讀到串流結尾（EOS）
    cudaVideoState_Started = 1   // 執行中，持續送出資料
} cudaVideoState;
```
用於 `cuvidSetVideoSourceState` / `cuvidGetVideoSourceState`（H 區）。

### 4.2 `cudaAudioCodec`：音訊壓縮格式（L73–80）

```c
typedef enum {
    cudaAudioCodec_MPEG1 = 0, // MPEG-1 音訊
    cudaAudioCodec_MPEG2,     // MPEG-2 音訊（自動遞增為 1）
    cudaAudioCodec_MP3,       // MPEG-1 Layer III（即 MP3）
    cudaAudioCodec_AC3,       // 杜比數位（Dolby Digital, AC3）
    cudaAudioCodec_LPCM,      // 未壓縮 PCM
    cudaAudioCodec_AAC,       // AAC
} cudaAudioCodec;
```
用於 `CUAUDIOFORMAT`（F 區）。

### 4.3 `CUvideopacketflags`：封包旗標（L281–289）

```c
typedef enum {
    CUVID_PKT_ENDOFSTREAM   = 0x01, // 這是此串流的最後一個封包
    CUVID_PKT_TIMESTAMP     = 0x02, // timestamp 欄位有效
    CUVID_PKT_DISCONTINUITY = 0x04, // 需通知「資料不連續」（例如 seek、斷線重連）
    CUVID_PKT_ENDOFPICTURE  = 0x08, // 此封包恰好含一個影格或一個場（field）
    CUVID_PKT_NOTIFY_EOS    = 0x10, // 與 ENDOFSTREAM 併用：額外觸發一次「空」的顯示回呼
} CUvideopacketflags;
```

- 這是**位元旗標**（每個值只有一個 bit），用 `|` 組合：
  `flags = CUVID_PKT_TIMESTAMP | CUVID_PKT_ENDOFPICTURE;`
- `CUVID_PKT_NOTIFY_EOS`：若與 `ENDOFSTREAM` 一起設，解析器會多呼叫一次 `pfnDisplayPicture`，而且參數 `CUVIDPARSERDISPINFO *` 為 **NULL**，你要把它解讀成「串流結束」。**顯示回呼必須先判斷 NULL**。
- `CUVID_PKT_ENDOFPICTURE` 對應 [[Slice_level_decoding]] 的情境：告訴解析器「這包是完整一張」，可少等待下一包確認邊界，降低延遲。

### 4.4 `CUvideosourceformat_flags`（L336–338）

```c
typedef enum {
    CUVID_FMT_EXTFORMATINFO = 0x100 // 要求回傳擴充格式結構 CUVIDEOFORMATEX（含原始序列標頭）
} CUvideosourceformat_flags;
```
用於 `cuvidGetSourceVideoFormat` 的 `flags` 參數。

---

## 5. D：影片格式資訊結構

### 5.1 `CUVIDEOFORMAT`（L136–198）：序列層級的影片格式

由解析器在**序列標頭**（H.264／HEVC 的 SPS 等）解出，透過 `pfnSequenceCallback` 交給你。

```c
typedef struct {
    cudaVideoCodec codec;             // OUT：壓縮格式（H.264、HEVC、AV1…，型別定義在 cuviddec.h）

    struct {                          // 幀率 = numerator / denominator
        unsigned int numerator;       // OUT：分子（0 代表未指定或可變幀率）
        unsigned int denominator;     // OUT：分母（例：30000/1001 ≈ 29.97 fps）
    } frame_rate;

    unsigned char progressive_sequence;    // OUT：0 = 交錯式（interlaced），1 = 循序式（progressive）
    unsigned char bit_depth_luma_minus8;   // OUT：亮度位元深度 − 8（10-bit 填 2，12-bit 填 4）
    unsigned char bit_depth_chroma_minus8; // OUT：色度位元深度 − 8（同上）

    unsigned char min_num_decode_surfaces; // OUT：正確解碼所需的「最少」解碼表面數
                                           //      可直接填入 CUVIDDECODECREATEINFO::ulNumDecodeSurfaces
                                           //      保證正確且顯示記憶體用量最佳，但不一定效能最好；
                                           //      最佳值需依應用實測，且不得低於此值。
                                           //      若採用此值，必須在序列回呼中回傳給解析器。

    unsigned int coded_width;         // OUT：編碼後影格寬（像素）
    unsigned int coded_height;        // OUT：編碼後影格高（像素）

    struct {                          // 實際應顯示的區域（裁切框）
        int left, top, right, bottom; // OUT：左／上／右／下座標
    } display_area;                   // 範例：coded 1920x1088 → display_area = {0,0,1920,1080}

    cudaVideoChromaFormat chroma_format; // OUT：色度取樣格式（4:2:0／4:2:2／4:4:4，見 cuviddec.h）
    unsigned int bitrate;             // OUT：位元率（bps），0 = 未知

    struct { int x; int y; } display_aspect_ratio; // OUT：顯示長寬比 x:y（4:3、16:9…）

    struct {                          // 視訊訊號描述（參照 H.264 規格 E.2.1 VUI 參數語意）
        unsigned char video_format          : 3; // OUT：0 分量、1 PAL、2 NTSC、3 SECAM、4 MAC、5 未指定
        unsigned char video_full_range_flag : 1; // OUT：黑位準與亮度／色度範圍（full / limited range）
        unsigned char reserved_zero_bits    : 4; // 保留位元
        unsigned char color_primaries;           // OUT：原色色度座標
        unsigned char transfer_characteristics;  // OUT：光電轉換特性（gamma / PQ / HLG…）
        unsigned char matrix_coefficients;       // OUT：由 RGB 原色推導亮度／色度的矩陣係數
    } video_signal_description;

    unsigned int seqhdr_data_length;  // OUT：CUVIDEOFORMAT 之後附加的位元組數（用於 CUVIDEOFORMATEX）
} CUVIDEOFORMAT;
```

**重點整理**

| 欄位 | 為什麼重要 |
|---|---|
| `coded_width/height` vs `display_area` | 編碼尺寸常對齊到 16 的倍數（1080 → 1088），**輸出時要依 `display_area` 裁切**，否則會多出底部綠邊或黑邊 |
| `min_num_decode_surfaces` | 決定解碼器要配置多少張 surface（每張都佔顯示記憶體），影響記憶體與效能平衡 |
| `bit_depth_*_minus8` | 決定輸出格式是 NV12（8-bit）還是 P016（>8-bit），見 [[影像取樣格式(YUV_RGB)詳解]] |
| `chroma_format` | 4:2:0 / 4:2:2 / 4:4:4，決定硬體是否支援（要再用 cuviddec.h 的查詢函式確認） |
| `video_signal_description` | 色彩空間、轉換特性、range，與 HDR 相關，見 [[High_Dynamic_Range]] |
| `display_aspect_ratio` | 可對照 [[Display_Aspect_Ratio]] |
| `frame_rate` 分母或分子為 0 | 代表可變幀率或未指定，**不要直接相除**（會除以 0） |

> [!warning] 位元欄位（bit-field）
> `video_format : 3` + `video_full_range_flag : 1` + `reserved_zero_bits : 4` 合計 8 bit，正好塞進同一個 `unsigned char`。位元欄位的排列順序由編譯器決定，**不要直接拿來做序列化或跨平台傳輸**。

### 5.2 `CUVIDAV1SEQHDR`（L238–242）與 `CUVIDEOFORMATEX`（L250–257）

```c
typedef struct {
    unsigned int max_width;       // AV1 序列標頭中的最大寬度
    unsigned int max_height;      // AV1 序列標頭中的最大高度
    unsigned char reserved[1016]; // 保留，湊足 1024 位元組（4+4+1016 = 1024）
} CUVIDAV1SEQHDR;

typedef struct {
    CUVIDEOFORMAT format;                  // OUT：基本格式資訊
    union {                                // 兩種解讀方式共用同一塊 1024 位元組
        CUVIDAV1SEQHDR av1;                //   以 AV1 專用結構解讀
        unsigned char raw_seqhdr_data[1024]; //   以原始序列標頭位元組解讀
    };
} CUVIDEOFORMATEX;
```
- `CUVIDEOFORMATEX` = `CUVIDEOFORMAT` + 後面接**原始序列標頭**。`format.seqhdr_data_length` 就是描述後面有多少位元組有效。
- **匿名 union**（C11／C++ 皆支援）：同一塊記憶體可用 `ex.av1.max_width` 或 `ex.raw_seqhdr_data[i]` 兩種方式存取，相關概念見 [[struct_reference]]。
- 搭配 `CUVID_FMT_EXTFORMATINFO` 旗標使用（見 9.3）。

### 5.3 `CUVIDOPERATINGPOINTINFO`（L205–218）：AV1 可擴展串流的運作點

```c
typedef struct {
    cudaVideoCodec codec;                  // 此資訊所屬的編碼格式
    union {                                // 依 codec 決定解讀方式
        struct {
            unsigned char  operating_points_cnt;      // AV1 運作點（operating point）個數
            unsigned char  reserved24_bits[3];        // 保留 24 位元（對齊用）
            unsigned short operating_points_idc[32];  // 每個運作點的 idc，最多 32 個
        } av1;
        unsigned char CodecReserved[1024];            // 預留 1024 位元組，確保未來擴充不改變結構大小
    };
} CUVIDOPERATINGPOINTINFO;
```
僅用於 `pfnGetOperatingPoint` 回呼（見 I 區）。一般 H.264／HEVC 用不到。

---

## 6. E：SEI 與 HEVC 時間碼

SEI（Supplemental Enhancement Information）是位元流中的補充資訊 NAL，不影響解碼，但可攜帶時間碼、HDR 元資料等。NAL 單元的背景見 [[NALU_Network_Abstraction_Layer_Unit]]。

### 6.1 HEVC 時間碼（L87–116）

```c
typedef struct _HEVCTIMECODESET {
    unsigned int   time_offset_value;      // 時間位移值
    unsigned short n_frames;               // 影格計數
    unsigned char  clock_timestamp_flag;   // 此組時鐘時間戳記是否有效
    unsigned char  units_field_based_flag; // 單位是否以「場」為基礎
    unsigned char  counting_type;          // 計數方式（是否跳號等，依 HEVC 規格）
    unsigned char  full_timestamp_flag;    // 是否含完整時間戳記（時／分／秒皆有）
    unsigned char  discontinuity_flag;     // 與前一時間碼是否不連續
    unsigned char  cnt_dropped_flag;       // 是否採用 drop-frame（丟影格）計數
    unsigned char  seconds_value;          // 秒
    unsigned char  minutes_value;          // 分
    unsigned char  hours_value;            // 時
    unsigned char  seconds_flag;           // 秒欄位是否存在
    unsigned char  minutes_flag;           // 分欄位是否存在
    unsigned char  hours_flag;             // 時欄位是否存在
    unsigned char  time_offset_length;     // time_offset_value 使用的位元長度
    unsigned char  reserved;               // 保留
} HEVCTIMECODESET;

typedef struct _HEVCSEITIMECODE {
    HEVCTIMECODESET time_code_set[MAX_CLOCK_TS]; // 最多 3 組時間碼
    unsigned char   num_clock_ts;                // 實際有效的組數（≤ 3）
} HEVCSEITIMECODE;
```
這兩個結構是「解讀 HEVC Time Code SEI payload」的對照格式，標頭中**沒有任何函式直接回傳它們**，要自行把 `CUVIDSEIMESSAGEINFO.pSEIData` 中對應類型的 payload 轉型使用（此為依型別設計的推論）。

### 6.2 SEI 訊息描述（L123–128、L225–231）

```c
typedef struct _CUSEIMESSAGE {
    unsigned char sei_message_type; // OUT：SEI 訊息類型編號
    unsigned char reserved[3];      // 保留（對齊到 4 位元組）
    unsigned int  sei_message_size; // OUT：此訊息大小（位元組）
} CUSEIMESSAGE;

typedef struct _CUVIDSEIMESSAGEINFO {
    void         *pSEIData;          // OUT：所有 SEI 訊息資料的起始位址
    CUSEIMESSAGE *pSEIMessage;      // OUT：訊息描述陣列
    unsigned int  sei_message_count; // OUT：訊息個數
    unsigned int  picIdx;            // OUT：這些 SEI 所屬的 picture 索引
} CUVIDSEIMESSAGEINFO;
```
- `pSEIData` 是一整塊連續記憶體，`pSEIMessage[i]` 描述第 i 則的類型與長度；依序累加 `sei_message_size` 即可切出每則 payload（依結構設計推論的用法）。
- 由 `pfnGetSEIMsg` 回呼取得（見 I 區），**當某一影格的所有 SEI 都解析完才呼叫**。

---

## 7. F：音訊格式 `CUAUDIOFORMAT`（L265–273）

```c
typedef struct {
    cudaAudioCodec codec;       // OUT：壓縮格式
    unsigned int channels;      // OUT：聲道數
    unsigned int samplespersec; // OUT：取樣率（Hz）
    unsigned int bitrate;       // OUT：位元率；未壓縮時也可用來推算每個取樣的位元數
    unsigned int reserved1;     // 保留
    unsigned int reserved2;     // 保留
} CUAUDIOFORMAT;
```
由 `cuvidGetSourceAudioFormat` 填寫。

---

## 8. G：資料封包（L298–308）

```c
typedef struct _CUVIDSOURCEDATAPACKET {
    unsigned long flags;          // IN：CUVID_PKT_XXX 旗標的組合
    unsigned long payload_size;   // IN：payload 位元組數（若設 EOS 旗標可為 0）
    const unsigned char *payload; // IN：封包資料指標（若設 EOS 旗標可為 NULL）
    CUvideotimestamp timestamp;   // IN：顯示時間戳記（10 MHz 時鐘），僅在 CUVID_PKT_TIMESTAMP 設定時有效
} CUVIDSOURCEDATAPACKET;

// 封包交付回呼：第一個參數是使用者自訂的 pUserData，第二個是封包
typedef int (CUDAAPI *PFNVIDSOURCECALLBACK)(void *, CUVIDSOURCEDATAPACKET *);
```

> [!warning] `unsigned long` 在不同平台大小不同
> Linux／macOS 64 位元為 8 位元組，Windows（LLP64）為 4 位元組。若要跨平台序列化這個結構，或與其他語言（Python ctypes）對接，要特別留意；一般只在同行程內使用則無影響。

- 封包資料格式要符合編碼格式的位元流（H.264／HEVC 通常是 **Annex B** 起始碼格式，見 [[Annex_B]]；從 MP4 取出的 AVCC／HVCC 格式需先轉換）。這是轉接 FFmpeg `AVPacket` 時最常見的坑。
- `payload` 是 `const`：解析器只讀不寫。

---

## 9. H：Video Source API（L317–400）

> [!note] 平台限制
> L340 的 `#if !defined(__APPLE__)` 到 L402 的 `#endif` 包住整段 Video Source 函式，**macOS 上不存在這些 API**。

### 9.1 參數結構 `CUVIDSOURCEPARAMS`（L317–327）

```c
typedef struct _CUVIDSOURCEPARAMS {
    unsigned int ulClockRate;   // IN：時間戳記單位（Hz），0 = 預設 10,000,000 Hz
    unsigned int bAnnexb : 1;   // IN：是否為 AV1 Annex B 格式串流（位元欄位，只占 1 bit）
    unsigned int uReserved : 31;// 保留，必須設 0（與上一欄位合併成一個 32 位元）
    unsigned int uReserved1[6]; // 保留，設 0
    void *pUserData;            // IN：使用者私有資料，原樣傳給資料處理回呼
    PFNVIDSOURCECALLBACK pfnVideoDataHandler; // IN：視訊封包送達時呼叫
    PFNVIDSOURCECALLBACK pfnAudioDataHandler; // IN：音訊封包送達時呼叫
    void *pvReserved2[8];       // 保留，設 NULL
} CUVIDSOURCEPARAMS;
```
- **保留欄位務必歸零**：用 `CUVIDSOURCEPARAMS p = {};`（C++）或 `memset`（C）。未來 SDK 若啟用這些欄位，舊程式才不會因為殘留垃圾值而行為異常。
- `pUserData` 是 C 風格「回呼 + 上下文」的標準做法：回呼是普通函式沒有 `this`，所以用 `void *` 把物件指標帶進去，回呼內再轉型回來。

### 9.2 函式清單

```c
// L349：以「檔名」建立視訊來源。
// 內部會啟動一條 demux 執行緒，讀檔並呼叫 pfnVideoDataHandler / pfnAudioDataHandler。
CUresult CUDAAPI cuvidCreateVideoSource(CUvideosource *pObj, const char *pszFileName, CUVIDSOURCEPARAMS *pParams);

// L356：同上，但檔名為寬字元（wchar_t，主要給 Windows Unicode 路徑使用）。
CUresult CUDAAPI cuvidCreateVideoSourceW(CUvideosource *pObj, const wchar_t *pwszFileName, CUVIDSOURCEPARAMS *pParams);

// L363：銷毀視訊來源，釋放資源並結束內部執行緒。
CUresult CUDAAPI cuvidDestroyVideoSource(CUvideosource obj);

// L373：設定來源狀態。Started = 開始送資料；Stopped = 停止送資料；Error = 標示為無效。
CUresult CUDAAPI cuvidSetVideoSourceState(CUvideosource obj, cudaVideoState state);

// L384：查詢來源狀態（注意：回傳型別是 cudaVideoState，不是 CUresult）。
cudaVideoState CUDAAPI cuvidGetVideoSourceState(CUvideosource obj);

// L391：取得視訊格式到 pvidfmt；flags 可為 CUVID_FMT_EXTFORMATINFO 要求擴充資訊。
CUresult CUDAAPI cuvidGetSourceVideoFormat(CUvideosource obj, CUVIDEOFORMAT *pvidfmt, unsigned int flags);

// L400：取得音訊格式到 paudfmt。
CUresult CUDAAPI cuvidGetSourceAudioFormat(CUvideosource obj, CUAUDIOFORMAT *paudfmt, unsigned int flags);
```

### 9.3 使用重點

| 項目 | 說明 |
|---|---|
| 建立後何時開始送資料 | 以標頭的狀態語意判斷，需呼叫 `cuvidSetVideoSourceState(obj, cudaVideoState_Started)` 才會執行並送資料（標頭以「Source is running and delivering data」描述 Started） |
| 回呼在哪條執行緒 | 內部 demux 執行緒，**不是**你的主執行緒；回呼內存取共享資料要考慮同步（見 [[std__mutex]]、[[std__condition_variable]]） |
| 取得格式的時機 | 通常在 `Create` 後、`Started` 前後即可查詢；若要擴充資訊，傳入 `CUVID_FMT_EXTFORMATINFO` |
| `GetSourceVideoFormat` 的參數型別 | 參數型別是 `CUVIDEOFORMAT *`；帶 `EXTFORMATINFO` 時回傳的是擴充結構，呼叫端應準備 `CUVIDEOFORMATEX` 大小的緩衝並轉型（此為依型別推論，標頭未明說，實作前建議對照官方文件確認） |

### 9.4 為什麼多數專案不用它

標頭自己在 L314、L346、L397 重複了同一段建議：

> NVDECODE API 的目的是硬體加速**視訊解碼**，所以 `CUvideosource` **沒有涵蓋所有容器的音訊 demuxer**；若需要音訊支援，建議自行使用或採用第三方 demuxer。

因此常見做法是：自行用 FFmpeg 開檔、取封包（可延伸參考 [[ffmpeg_nvidia硬體解碼器系列]]、[[Multimedia_API_手刻ffmpeg_nvidia_hardware_decode]]），再手動餵給 parser；這也是 [[自製 NVIDIA 專用硬體解編碼器]] 這類專案的起點。

---

## 10. I：Video Parser 回呼與輸出

### 10.1 `CUVIDPARSERDISPINFO`（L408–416）：顯示回呼的輸出

```c
typedef struct _CUVIDPARSERDISPINFO {
    int picture_index;         // OUT：目前這張 picture 的索引（用來去 decoder 取該張 surface）
    int progressive_frame;     // OUT：1 = 循序影格；0 = 否
    int top_field_first;       // OUT：1 = 先顯示上場；0 = 否
    int repeat_first_field;    // OUT：額外重複的場數（1 = 反向電視電影 ivtc，2 = 影格加倍，
                               //      4 = 影格三倍，−1 = 未配對的場）
    CUvideotimestamp timestamp;// OUT：顯示時間戳記（PTS）
} CUVIDPARSERDISPINFO;
```
- `picture_index` 就是呼叫 `cuvidMapVideoFrame`（cuviddec.h）時的 `nPicIdx` 參數，用它從解碼器取出對應的影格。
- 交錯式影像（interlaced）才會用到 `top_field_first`、`repeat_first_field`；監控攝影機的 H.264／HEVC 多為循序式，通常忽略。

### 10.2 五個回呼型別（L433–437）

```c
// 序列回呼：開始解碼前、以及「影片格式改變」時呼叫
typedef int (CUDAAPI *PFNVIDSEQUENCECALLBACK)(void *, CUVIDEOFORMAT *);
// 解碼回呼：一張 picture 準備好送去解碼（解碼順序）
typedef int (CUDAAPI *PFNVIDDECODECALLBACK)(void *, CUVIDPICPARAMS *);
// 顯示回呼：一張 picture 準備好顯示（顯示順序）
typedef int (CUDAAPI *PFNVIDDISPLAYCALLBACK)(void *, CUVIDPARSERDISPINFO *);
// 運作點回呼：AV1 可擴展位元流在序列標頭中詢問要用哪個 operating point
typedef int (CUDAAPI *PFNVIDOPPOINTCALLBACK)(void *, CUVIDOPERATINGPOINTINFO *);
// SEI 回呼：某影格的 SEI 訊息全部解析完成
typedef int (CUDAAPI *PFNVIDSEIMSGCALLBACK)(void *, CUVIDSEIMESSAGEINFO *);
```
每個回呼的**第一個參數**都是 `CUVIDPARSERPARAMS::pUserData`。

**回傳值語意（L424–431）**

| 回呼 | 回傳值意義 |
|---|---|
| `PFNVIDSEQUENCECALLBACK` | `0` 失敗；`1` 成功；`> 1` 成功**且覆寫**解析器的 DPB 大小（原本由 `ulMaxNumDecodeSurfaces` 指定） |
| `PFNVIDDECODECALLBACK` | `0` 失敗；`≥ 1` 成功 |
| `PFNVIDDISPLAYCALLBACK` | `0` 失敗；`≥ 1` 成功 |
| `PFNVIDOPPOINTCALLBACK` | `< 0` 失敗；`≥ 0` 成功（bit 0–9 運作點，bit 10 `outputAllLayers`，bit 11–30 保留） |
| `PFNVIDSEIMSGCALLBACK` | `0` 失敗；`≥ 1` 成功 |

補充規則：
- 回呼失敗時，錯誤會**由 `cuvidParseVideoData()` 傳回給應用程式**。
- 未設定 `pfnGetOperatingPoint`、或其回傳 −1／無效值時，解析器預設用運作點 0、`outputAllLayers = 0`。
- 回呼是在 `cuvidParseVideoData()` **內部同步呼叫**（同一條呼叫執行緒），所以回呼內不應做耗時動作，否則會卡住整條解碼流程。

### 10.3 三個核心回呼的先後順序

```text
cuvidParseVideoData(pkt)
   ├─ 第一次看到序列標頭 / 格式改變 → pfnSequenceCallback   （建立 / 重建 decoder）
   ├─ 一張 picture 解析完成         → pfnDecodePicture       （解碼順序，呼叫 cuvidDecodePicture）
   └─ 一張 picture 可顯示           → pfnDisplayPicture      （顯示順序，取出影格）
```
**解碼順序 ≠ 顯示順序**（有 B 影格時，見 [[GOP_pattern]]），這就是為什麼要分成 Decode／Display 兩個回呼，並用 `ulMaxDisplayDelay` 控制重排序的緩衝深度。

---

## 11. J：Video Parser API（L444–491）

### 11.1 參數結構 `CUVIDPARSERPARAMS`（L444–465）

```c
typedef struct _CUVIDPARSERPARAMS {
    cudaVideoCodec CodecType;            // IN：編碼格式（cudaVideoCodec_XXX）
    unsigned int ulMaxNumDecodeSurfaces; // IN：最大解碼表面數（解析器會循環使用）
    unsigned int ulClockRate;            // IN：時間戳記單位（Hz），0 = 預設 10,000,000 Hz
    unsigned int ulErrorThreshold;       // IN：錯誤門檻 0–100（%）；100 = 即使位元流完全損毀也呼叫 pfnDecodePicture
    unsigned int ulMaxDisplayDelay;      // IN：最大顯示佇列延遲（有助解碼與顯示管線化）；0 = 無延遲；建議值 2～4
    unsigned int bAnnexb : 1;            // IN：AV1 Annex B 串流
    unsigned int uReserved : 31;         // 保留，設 0
    unsigned int uReserved1[4];          // 保留，設 0
    void *pUserData;                     // IN：傳給所有回呼的第一個參數
    PFNVIDSEQUENCECALLBACK pfnSequenceCallback; // IN：序列開始／格式改變
    PFNVIDDECODECALLBACK   pfnDecodePicture;    // IN：可解碼（解碼順序）
    PFNVIDDISPLAYCALLBACK  pfnDisplayPicture;   // IN：可顯示（顯示順序）
    PFNVIDOPPOINTCALLBACK  pfnGetOperatingPoint;// IN：AV1 可擴展串流取運作點
    PFNVIDSEIMSGCALLBACK   pfnGetSEIMsg;        // IN：某影格 SEI 全部解析完
    void *pvReserved2[5];                // 保留，設 NULL
    CUVIDEOFORMATEX *pExtVideoInfo;      // IN：[選填] 由系統層（容器層）取得的序列標頭資料
} CUVIDPARSERPARAMS;
```

**重要欄位的取捨**

| 欄位 | 說明 |
|---|---|
| `ulMaxNumDecodeSurfaces` | 初始值可設小（例如 1），在序列回呼中回傳 `> 1` 的值（如 `min_num_decode_surfaces`）即可覆寫 |
| `ulMaxDisplayDelay` | **延遲與吞吐量的權衡**。0 = 最低延遲（即時串流、監控優先）；2～4 = 管線化更好（離線轉檔、跑 benchmark 優先） |
| `ulErrorThreshold` | 網路串流有掉包時，決定「壞掉的 picture 還要不要送去解碼」；100 = 一律送 |
| `ulClockRate` | 要與你餵入的 `timestamp` 單位一致（例如 FFmpeg `time_base` 換算後的單位） |
| `pfnGetOperatingPoint` / `bAnnexb` | 只與 AV1 有關，其他編碼可不設 |
| `pExtVideoInfo` | 當位元流本身沒有序列標頭、而是放在容器層（例如 MP4 的 extradata）時才需要 |

### 11.2 三個函式

```c
// L472：建立並初始化解析器物件。成功時 *pObj 取得控制代碼。
CUresult CUDAAPI cuvidCreateVideoParser(CUvideoparser *pObj, CUVIDPARSERPARAMS *pParams);

// L484：把一個封包餵給解析器。
// 內部會：擷取 SPS / PPS 等參數集與位元流；
//   → 序列標頭首次出現或格式改變 → 呼叫 pfnSequenceCallback（傳 CUVIDEOFORMAT）
//   → 一張 picture 可解碼       → 呼叫 pfnDecodePicture（傳 CUVIDPICPARAMS，啟動硬體解碼）
//   → 一張 picture 可顯示       → 呼叫 pfnDisplayPicture（傳 CUVIDPARSERDISPINFO）
CUresult CUDAAPI cuvidParseVideoData(CUvideoparser obj, CUVIDSOURCEDATAPACKET *pPacket);

// L491：銷毀解析器，釋放資源。
CUresult CUDAAPI cuvidDestroyVideoParser(CUvideoparser obj);
```

---

## 12. 最小使用範例（C 風格 C++，概念示意）

> [!warning] 範例未經實際編譯
> 沒有 CUDA 環境可驗證，以下只示範呼叫順序與資料流；`cuvid*` 解碼器相關函式來自 `cuviddec.h`，欄位細節請對照實際標頭。僅使用 `nvcuvid.h` 提供的型別，不依賴 C++ 標準函式庫（STL）。

```cpp
#include "nvcuvid.h"            // 會連帶引入 cuviddec.h

// 使用者自訂上下文：回呼是普通函式，沒有 this，所以用結構 + void* 帶資料
struct DecoderCtx {
    CUvideodecoder decoder;     // 型別定義在 cuviddec.h
};

// 序列回呼：影片格式確定（或改變）時，在這裡建立 / 重建解碼器
static int CUDAAPI OnSequence(void *user, CUVIDEOFORMAT *fmt) {
    DecoderCtx *ctx = (DecoderCtx *)user;   // 把 void* 還原成我們的上下文
    (void)ctx;
    // TODO：依 fmt->codec / chroma_format / bit_depth / coded_width... 填 CUVIDDECODECREATEINFO，
    //       呼叫 cuvidCreateDecoder(&ctx->decoder, &info)；格式改變時要先銷毀舊的再重建
    return fmt->min_num_decode_surfaces;    // > 1 → 覆寫解析器的 DPB 大小
}

// 解碼回呼：解析器已組好 CUVIDPICPARAMS，直接丟給硬體解碼（解碼順序）
static int CUDAAPI OnDecode(void *user, CUVIDPICPARAMS *pic) {
    DecoderCtx *ctx = (DecoderCtx *)user;
    (void)ctx; (void)pic;
    // TODO：cuvidDecodePicture(ctx->decoder, pic)，檢查回傳值，失敗則 return 0
    return 1;
}

// 顯示回呼：依顯示順序取出影格
static int CUDAAPI OnDisplay(void *user, CUVIDPARSERDISPINFO *disp) {
    if (disp == nullptr) {                  // 設了 CUVID_PKT_NOTIFY_EOS 時會收到 NULL = 串流結束
        return 1;
    }
    DecoderCtx *ctx = (DecoderCtx *)user;
    (void)ctx;
    // TODO：用 disp->picture_index 呼叫 cuvidMapVideoFrame 取得 GPU 上的影格，
    //       使用完畢要 cuvidUnmapVideoFrame；時間戳記在 disp->timestamp
    return 1;
}

// 建立解析器
CUvideoparser CreateParser(DecoderCtx *ctx, cudaVideoCodec codec) {
    CUVIDPARSERPARAMS pp = {};              // 零初始化：保留欄位必須為 0
    pp.CodecType              = codec;
    pp.ulMaxNumDecodeSurfaces = 1;          // 先給小值，之後由 OnSequence 的回傳值覆寫
    pp.ulClockRate            = 1000;       // 假設餵入的 timestamp 單位為毫秒
    pp.ulMaxDisplayDelay      = 0;          // 低延遲；離線處理可改 2~4
    pp.pUserData              = ctx;        // 會成為每個回呼的第一個參數
    pp.pfnSequenceCallback    = OnSequence;
    pp.pfnDecodePicture       = OnDecode;
    pp.pfnDisplayPicture      = OnDisplay;

    CUvideoparser parser = nullptr;
    if (cuvidCreateVideoParser(&parser, &pp) != CUDA_SUCCESS) return nullptr;
    return parser;
}

// 餵一個封包（資料需為 Annex B 格式的 H.264 / HEVC 位元流）
CUresult Feed(CUvideoparser parser, const unsigned char *data, unsigned long size, long long pts) {
    CUVIDSOURCEDATAPACKET pkt = {};
    pkt.payload      = data;
    pkt.payload_size = size;
    pkt.flags        = CUVID_PKT_TIMESTAMP; // timestamp 欄位有效
    pkt.timestamp    = pts;
    return cuvidParseVideoData(parser, &pkt);   // 回呼會在這個呼叫「內部」同步執行
}

// 通知串流結束：不帶資料，只設旗標
CUresult Flush(CUvideoparser parser) {
    CUVIDSOURCEDATAPACKET pkt = {};
    pkt.flags = CUVID_PKT_ENDOFSTREAM | CUVID_PKT_NOTIFY_EOS; // 會多觸發一次 disp == NULL 的顯示回呼
    return cuvidParseVideoData(parser, &pkt);
}
// 結束時：cuvidDestroyVideoParser(parser)，再銷毀 decoder
```

**邏輯說明**
1. **零初始化**（`= {}`）：保證所有保留欄位為 0，符合標頭要求。
2. **`pUserData` + `void *`**：把 C++ 物件帶入沒有 `this` 的回呼，是 C 回呼介面的標準手法。
3. **序列回呼回傳 `min_num_decode_surfaces`**：讓解析器與解碼器的 surface 數量一致；這是 NVIDIA 範例中常見的做法。
4. **Flush**：只帶旗標、不帶資料，標頭明確允許 `payload` 為 NULL、`payload_size` 為 0（L301–302）。
5. 完整、可實際使用的封裝版本請看 [[NvDecoder類別解析]]、[[NvCodecUtils]]，整體硬體架構背景見 [[NVIDIA硬體解編碼器架構]]、[[x86_NVIDIA_dGPU_硬體解編碼研究筆記]]。

---

## 13. 常見陷阱總結

1. **忘了判斷顯示回呼的 NULL**：使用 `CUVID_PKT_NOTIFY_EOS` 時會收到空指標，直接取值會當機。
2. **忽略 `display_area`**：用 `coded_height`（如 1088）當輸出高度，會多出無效列。
3. **容器格式與位元流格式混淆**：MP4 內的 H.264／HEVC 是 AVCC／HVCC（長度前綴），parser 吃的是 Annex B（起始碼），需用 bitstream filter（如 FFmpeg `h264_mp4toannexb`）轉換，見 [[Annex_B]]。
4. **解碼器未在序列變更時重建**：解析度或格式改變會再次觸發序列回呼，沒處理會造成錯誤輸出或崩潰。
5. **保留欄位沒歸零**：升級 SDK 後行為異常的隱性來源。
6. **在回呼內做重活**：回呼同步執行在解析呼叫內，阻塞會直接拖慢整條解碼管線。
7. **`unsigned long` 的平台差異**：封包結構跨平台傳遞時要小心。
8. **macOS 無 Video Source API**：L340 的條件編譯。

---

## 14. 相關筆記

- 解碼器封裝與工具：[[NvDecoder類別解析]]、[[NvCodecUtils]]
- 硬體架構與研究：[[NVIDIA硬體解編碼器架構]]、[[x86_NVIDIA_dGPU_硬體解編碼研究筆記]]、[[自製 NVIDIA 專用硬體解編碼器]]
- FFmpeg 搭配：[[ffmpeg_nvidia硬體解碼器系列]]、[[libavformat詳細教學_6_0]]、[[AVPacket]]
- 位元流與影格背景：[[Annex_B]]、[[NALU_Network_Abstraction_Layer_Unit]]、[[Slice_level_decoding]]、[[GOP_pattern]]、[[Instantaneous_Decoder-Refresh_Frame]]
- 影像格式：[[影像取樣格式(YUV_RGB)詳解]]、[[Display_Aspect_Ratio]]、[[High_Dynamic_Range]]
- 讀標頭檔方法：[[SDK標頭檔閱讀教學]]、[[struct_reference]]、[[Plain_Old_Data]]
