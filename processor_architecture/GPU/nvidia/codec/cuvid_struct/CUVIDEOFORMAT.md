---
title: CUVIDEOFORMAT
source: https://docs.nvidia.com/video-technologies/video-codec-sdk/13.1/nvdec-video-decoder-api-prog-guide/index.html
author: NVIDIA
published:
created: 2026-10-27
description: CUVIDEOFORMAT 是 NVDEC 解析器在序列回呼中回報的影片格式結構，決定解碼器如何建立與輸出格式如何選擇。
categorization: processor_architecture/GPU/nvidia/codec/cuvid_struct
tags:
  - NVDEC
  - NVIDIA-Video-Codec-SDK
  - cuvid
  - 硬體解碼
  - 序列回呼
  - nvcuvid
---

# CUVIDEOFORMAT

## 1. 一句話定位

`CUVIDEOFORMAT` 定義在 `nvcuvid.h`，是 **Video Parser 解析完序列標頭（H.264 的 SPS、HEVC 的 VPS/SPS 等）之後，透過 Sequence Callback 交給使用者的「影片規格說明書」**。

使用者必須依據它：

1. 確認這顆 GPU 能不能解（搭配 `cuvidGetDecoderCaps`）
2. 決定要配置多少個解碼表面（decode surface）
3. 選擇輸出像素格式（NV12 / P016 / YUV444...）
4. 填寫 [[CUVIDDECODECREATEINFO]] 並呼叫 `cuvidCreateDecoder`

> 它是 **OUT 結構**：欄位全部由解析器填寫，使用者只讀不寫。

---

## 2. 在解碼流程中的位置

```mermaid
flowchart TD
    A[位元流 Annex B 封包] --> B[cuvidParseVideoData]
    B -->|解析到新的序列標頭| C["Sequence Callback<br/>參數: CUVIDEOFORMAT*"]
    C --> D[cuvidGetDecoderCaps<br/>檢查硬體能力]
    D --> E["cuvidCreateDecoder<br/>CUVIDDECODECREATEINFO"]
    E -->|回傳 decode surface 數量 大於 1| B
    B --> F["Decode Callback<br/>CUVIDPICPARAMS"]
    F --> G[cuvidDecodePicture]
    B --> H["Display Callback<br/>CUVIDPARSERDISPINFO"]
    H --> I[cuvidMapVideoFrame 取出 NV12 等畫面]
```

相關結構：[[CUVIDPICPARAMS]]、[[CUVIDPARSERDISPINFO]]；整體 API 見 [[nvcuvid_h標頭檔解析]]、[[cuviddec_h標頭檔解析]]。

---

## 3. 結構定義（依功能分組註解）

```cpp
typedef struct _CUVIDEOFORMAT
{
    /* ---- A. 編碼與取樣 ---- */
    cudaVideoCodec        codec;                    // 壓縮格式：H264 / HEVC / VP9 / AV1 ...
    cudaVideoChromaFormat chroma_format;            // 色度取樣：Monochrome / 420 / 422 / 444
    unsigned char         bit_depth_luma_minus8;    // 亮度位元深度 - 8（10-bit 則為 2）
    unsigned char         bit_depth_chroma_minus8;  // 色度位元深度 - 8

    /* ---- B. 時間與位元率 ---- */
    struct { unsigned int numerator, denominator; } frame_rate;  // 幀率 = 分子 / 分母
    unsigned char         progressive_sequence;     // 1 = 逐行，0 = 交錯
    unsigned int          bitrate;                  // bps，0 代表未知

    /* ---- C. 影像幾何 ---- */
    unsigned int          coded_width;              // 編碼寬（像素）
    unsigned int          coded_height;             // 編碼高（像素）
    struct { int left, top, right, bottom; } display_area;       // 實際應顯示的矩形
    struct { int x, y; }  display_aspect_ratio;     // 顯示長寬比 x:y

    /* ---- D. 解碼資源 ---- */
    unsigned char         min_num_decode_surfaces;  // 正確解碼所需的最少 decode surface 數

    /* ---- E. 色彩訊號（來自 VUI） ---- */
    struct {
        unsigned char video_format          : 3;    // 0 Component, 1 PAL, 2 NTSC, 3 SECAM, 4 MAC, 5 未指定
        unsigned char video_full_range_flag : 1;    // 0 = limited range，1 = full range
        unsigned char reserved_zero_bits    : 4;
        unsigned char color_primaries;              // 色域（原色座標）
        unsigned char transfer_characteristics;     // 轉換函數（Gamma / PQ / HLG）
        unsigned char matrix_coefficients;          // RGB 與 YUV 的轉換矩陣
    } video_signal_description;

    /* ---- F. 序列標頭 ---- */
    unsigned int          seqhdr_data_length;       // 後面接著的額外位元組數（CUVIDEOFORMATEX 使用）
} CUVIDEOFORMAT;
```

> 這是我依標頭檔重新整理並加上中文註解的版本，欄位順序以實際 SDK 標頭為準。SDK 版本更新時，請以你手上的 `nvcuvid.h` 為最終依據。

---

## 4. 欄位詳解

### 4.1 編碼與取樣

| 欄位 | 說明 | 使用重點 |
|---|---|---|
| `codec` | `cudaVideoCodec` 列舉值 | 直接填入 `CUVIDDECODECREATEINFO::CodecType` |
| `chroma_format` | `Monochrome=0, 420=1, 422=2, 444=3` | 決定輸出格式與記憶體大小，詳見 [[影像取樣格式(YUV_RGB)詳解]] |
| `bit_depth_luma_minus8` | 8-bit 為 0，10-bit 為 2，12-bit 為 4 | 大於 0 時輸出要改用 P016 這類 16-bit 容器 |
| `bit_depth_chroma_minus8` | 同上，針對色度 | 實務上通常與亮度相同，多數程式只看亮度 |

### 4.2 時間與位元率

| 欄位 | 說明 | 使用重點 |
|---|---|---|
| `frame_rate` | 分子 / 分母，例如 30000/1001 | **0/0 代表未指定或變動幀率**，必須改用容器（mp4、mkv）的資訊 |
| `progressive_sequence` | 1 逐行，0 交錯 | 交錯影片才需要考慮 deinterlace，見 [[Progressive_vs_Interlaced]] |
| `bitrate` | bps | 常常是 0，**不可當作可靠資訊** |

### 4.3 影像幾何

| 欄位 | 說明 | 使用重點 |
|---|---|---|
| `coded_width` / `coded_height` | 編碼畫面尺寸 | 可能因巨集區塊或 CTB 對齊而大於顯示尺寸（例：1080p 的 H.264 常見 coded_height 為 1088） |
| `display_area` | 要顯示的矩形（left、top、right、bottom） | 實際寬 = right − left，實際高 = bottom − top；需要自己裁切或在建立解碼器時設定 |
| `display_aspect_ratio` | 顯示長寬比 x:y | 與 SAR 的關係見 [[Sample_Aspect_Ratio]]、[[Display_Aspect_Ratio]] |

### 4.4 解碼資源：`min_num_decode_surfaces`

- 型別是 `unsigned char`，代表**正確解碼所需的下限**，不是效能最佳值。
- 它對應解析器的 DPB（Decoded Picture Buffer）大小。
- 可以直接當作 `ulNumDecodeSurfaces`；想要更好的平行度可以加大，**但不可小於這個值**。
- **序列回呼的回傳值若大於 1，解析器會用它覆寫 `CUVIDPARSERPARAMS::ulMaxNumDecodeSurfaces`**；因此若使用 `min_num_decode_surfaces` 作為建立解碼器的數量，就必須回傳同一個值。

### 4.5 色彩訊號 `video_signal_description`

來自位元流 VUI，數值定義屬於 ITU-T H.273 的編碼點。

| 欄位 | 常見值 |
|---|---|
| `video_full_range_flag` | 0 = limited（亮度 16–235），1 = full（0–255） |
| `color_primaries` | 1 = BT.709；5 / 6 = BT.601（PAL / NTSC）；9 = BT.2020 |
| `transfer_characteristics` | 1 = BT.709；16 = PQ（SMPTE ST 2084，HDR10）；18 = HLG |
| `matrix_coefficients` | 1 = BT.709；5 / 6 = BT.601；9 = BT.2020 non-constant；2 = 未指定 |

重點：

- 值為 2（Unspecified）時，業界慣例是依解析度猜測（高解析度視為 BT.709，標準解析度視為 BT.601），**但這是猜測，不是標準**。
- 做 NV12 轉 RGB 時，`matrix_coefficients` 與 `video_full_range_flag` 一定要代入，否則顏色會偏。
- HDR 內容的背景見 [[High_Dynamic_Range]]；YUV 格式見 [[NV12_YV12_YUV的主要格式]]。

### 4.6 序列標頭 `seqhdr_data_length`

- `CUVIDEOFORMAT` 本身只有長度，**真正的原始標頭資料在 `CUVIDEOFORMATEX::raw_seqhdr_data[1024]`**。

```cpp
typedef struct _CUVIDEOFORMATEX {
    CUVIDEOFORMAT format;               // 上面那個結構
    unsigned char raw_seqhdr_data[1024]; // 原始序列標頭位元組
} CUVIDEOFORMATEX;
```

- 用途：當輸入來源是 MP4 這類容器，extradata（如 avcC）與 Annex B 的格式不同時，可透過 `CUVIDPARSERPARAMS::pExtVideoInfo` 把序列資訊交給解析器。
- 若走 FFmpeg 解多工，常見做法是先用 bitstream filter 轉成 Annex B 再餵給解析器，格式背景見 [[Annex_B]]、[[NALU_Network_Abstraction_Layer_Unit]]。

---

## 5. 輸出格式的選擇邏輯

序列回呼裡最重要的決策，就是由 `chroma_format` 與位元深度挑出 `CUVIDDECODECREATEINFO::OutputFormat`：

| chroma_format | 位元深度 | 常見輸出格式 |
|---|---|---|
| 4:2:0 | 8-bit | `cudaVideoSurfaceFormat_NV12` |
| 4:2:0 | 10 / 12-bit | `cudaVideoSurfaceFormat_P016` |
| 4:4:4 | 8-bit | `cudaVideoSurfaceFormat_YUV444` |
| 4:4:4 | 10 / 12-bit | `cudaVideoSurfaceFormat_YUV444_16Bit` |
| 4:2:2 | — | 依 SDK 版本與 GPU 而定，請用 `nOutputFormatMask` 判斷 |

NV12 一張畫面的記憶體：`pitch × height × 3 / 2`（Y 平面加上交錯的 UV 平面）。

---

## 6. 範例程式碼：序列回呼

說明：

- C++ 部分刻意不使用標準函式庫容器，只用 C 執行階段的 `printf`、`memset`、`memcpy`。
- 依功能分成：資料結構、序列回呼（複製資訊、查詢能力、選輸出格式、建立解碼器）、解析器註冊。

### 6.1 資料結構（保存解碼狀態）

```cpp
#include <stdio.h>
#include <string.h>
#include <cuda.h>
#include "nvcuvid.h"            // 內含 cuviddec.h

struct DecoderContext {
    CUcontext              cuCtx;    // 由呼叫端先建立好的 CUDA context
    CUvideodecoder         decoder;  // 尚未建立時為 NULL
    CUVIDEOFORMAT          fmt;      // 序列資訊的副本
    unsigned int           cropW;    // 實際要顯示的寬
    unsigned int           cropH;    // 實際要顯示的高
    cudaVideoSurfaceFormat outFmt;   // 選定的輸出格式
};
```

邏輯：回呼收到的 `CUVIDEOFORMAT*` **只在回呼期間有效**，之後要用就必須先複製一份，所以結構中放了 `fmt` 副本。

### 6.2 序列回呼

```cpp
static int CUDAAPI OnSequence(void *user, CUVIDEOFORMAT *f)
{
    DecoderContext *c = (DecoderContext *)user;

    /* ---- (1) 複製序列資訊並算出顯示尺寸 ---- */
    memcpy(&c->fmt, f, sizeof(CUVIDEOFORMAT));
    c->cropW = (unsigned int)(f->display_area.right  - f->display_area.left);
    c->cropH = (unsigned int)(f->display_area.bottom - f->display_area.top);

    printf("codec=%d chroma=%d bit=%d coded=%ux%u display=%ux%u minSurf=%u\n",
           (int)f->codec, (int)f->chroma_format, f->bit_depth_luma_minus8 + 8,
           f->coded_width, f->coded_height, c->cropW, c->cropH,
           (unsigned)f->min_num_decode_surfaces);

    /* ---- (2) 查詢硬體能力：codec + chroma + bit depth 三者缺一不可 ---- */
    CUVIDDECODECAPS caps;
    memset(&caps, 0, sizeof(caps));
    caps.eCodecType      = f->codec;
    caps.eChromaFormat   = f->chroma_format;
    caps.nBitDepthMinus8 = f->bit_depth_luma_minus8;

    cuCtxPushCurrent(c->cuCtx);
    CUresult rc = cuvidGetDecoderCaps(&caps);
    cuCtxPopCurrent(NULL);

    if (rc != CUDA_SUCCESS || !caps.bIsSupported) {
        printf("此 GPU 不支援該格式\n");
        return 0;                                  // 0 代表失敗，解析器會中止
    }
    if (f->coded_width  > caps.nMaxWidth ||
        f->coded_height > caps.nMaxHeight) {
        printf("解析度超過硬體上限\n");
        return 0;
    }

    /* ---- (3) 依 chroma 與位元深度選輸出格式 ---- */
    cudaVideoSurfaceFormat want;
    if (f->chroma_format == cudaVideoChromaFormat_444)
        want = f->bit_depth_luma_minus8 ? cudaVideoSurfaceFormat_YUV444_16Bit
                                        : cudaVideoSurfaceFormat_YUV444;
    else
        want = f->bit_depth_luma_minus8 ? cudaVideoSurfaceFormat_P016
                                        : cudaVideoSurfaceFormat_NV12;

    if (!(caps.nOutputFormatMask & (1u << want))) {  // 該 GPU 是否支援這種輸出
        printf("輸出格式不被支援\n");
        return 0;
    }
    c->outFmt = want;

    /* ---- (4) 建立解碼器（若已存在，代表解析度或格式改變，先銷毀再重建） ---- */
    cuCtxPushCurrent(c->cuCtx);
    if (c->decoder) {
        cuvidDestroyDecoder(c->decoder);
        c->decoder = NULL;
    }

    unsigned long nSurf = f->min_num_decode_surfaces;

    CUVIDDECODECREATEINFO ci;
    memset(&ci, 0, sizeof(ci));
    ci.CodecType           = f->codec;
    ci.ChromaFormat        = f->chroma_format;
    ci.bitDepthMinus8      = f->bit_depth_luma_minus8;
    ci.OutputFormat        = want;
    ci.ulWidth             = f->coded_width;
    ci.ulHeight            = f->coded_height;
    ci.ulMaxWidth          = f->coded_width;       // 若預期解析度會變大，這裡要設更大
    ci.ulMaxHeight         = f->coded_height;
    ci.ulTargetWidth       = f->coded_width;       // 輸出尺寸；縮放需求才會與 ulWidth 不同
    ci.ulTargetHeight      = f->coded_height;
    ci.ulNumDecodeSurfaces = nSurf;                // 不可小於 min_num_decode_surfaces
    ci.ulNumOutputSurfaces = 2;                    // 供 cuvidMapVideoFrame 同時映射的數量
    ci.ulCreationFlags     = cudaVideoCreate_PreferCUVID;
    ci.DeinterlaceMode     = f->progressive_sequence ? cudaVideoDeinterlaceMode_Weave
                                                     : cudaVideoDeinterlaceMode_Adaptive;

    rc = cuvidCreateDecoder(&c->decoder, &ci);
    cuCtxPopCurrent(NULL);
    if (rc != CUDA_SUCCESS) {
        printf("cuvidCreateDecoder 失敗\n");
        return 0;
    }

    /* ---- (5) 回傳 decode surface 數量；需大於 1 解析器才會採用 ---- */
    return (int)nSurf;
}
```

重點整理：

- 畫面在 GPU 上是以 `coded_width × coded_height` 輸出，**裁切（`display_area`）由應用端在取用畫面時處理**，這也是官方範例常見的做法，細節請對照 [[NvDecoder類別解析]]。
- 想在解析度改變時不銷毀解碼器，可使用 `cuvidReconfigureDecoder`，前提是新尺寸沒有超過 `ulMaxWidth` / `ulMaxHeight`。上面為求簡潔採用「銷毀再重建」。
- 銷毀重建前，應確保先前送進解碼器的畫面都已 flush 完畢。

### 6.3 解析器註冊

```cpp
// 其餘兩個回呼的細節見 [[CUVIDPICPARAMS]] 與 [[CUVIDPARSERDISPINFO]]
static int CUDAAPI OnDecode(void *user, CUVIDPICPARAMS *p)         { return 1; /* 呼叫 cuvidDecodePicture */ }
static int CUDAAPI OnDisplay(void *user, CUVIDPARSERDISPINFO *d)   { return 1; /* 呼叫 cuvidMapVideoFrame */ }

CUvideoparser CreateParser(DecoderContext *ctx, cudaVideoCodec codec)
{
    CUVIDPARSERPARAMS pp;
    memset(&pp, 0, sizeof(pp));
    pp.CodecType              = codec;
    pp.ulMaxNumDecodeSurfaces = 1;            // 先給 1，序列回呼回傳值會覆寫它
    pp.ulMaxDisplayDelay      = 0;            // 0 = 低延遲，不額外緩衝顯示順序
    pp.pUserData              = ctx;          // 回呼的 user 參數
    pp.pfnSequenceCallback    = OnSequence;   // 本篇主角：拿到 CUVIDEOFORMAT
    pp.pfnDecodePicture       = OnDecode;
    pp.pfnDisplayPicture      = OnDisplay;

    CUvideoparser parser = NULL;
    cuvidCreateVideoParser(&parser, &pp);
    return parser;
}
```

---

## 7. 常見陷阱

1. **coded 與 display 尺寸不同**：1080p 影片 `coded_height` 可能是 1088，直接以 coded 尺寸顯示會多出幾行綠邊或黑邊。
2. **`frame_rate` 為 0/0**：RTSP、TS 這類來源常見，需自行以時間戳（PTS）估算。
3. **`bitrate` 不可靠**：多數串流不攜帶此資訊。
4. **序列回呼會被重複觸發**：位元流中途出現新的 SPS 且規格改變（解析度、位元深度等）時會再次呼叫，程式必須能處理重建或重設。
5. **回傳 0 代表失敗**：不要把「沒事做」寫成 `return 0`。
6. **不要保存 `CUVIDEOFORMAT*` 指標**：回呼結束後不保證有效，請複製整個結構。
7. **硬體支援度因 GPU 世代與 codec 而異**：4:4:4、AV1、12-bit 等情況務必先查 `cuvidGetDecoderCaps`，不要假設。
8. **色彩資訊 Unspecified**：轉 RGB 時請決定預設矩陣並文件化，避免不同裝置顏色不一致。

---

## 8. 與其他結構的欄位對應

| CUVIDEOFORMAT | → | CUVIDDECODECREATEINFO |
|---|---|---|
| `codec` | → | `CodecType` |
| `chroma_format` | → | `ChromaFormat` |
| `bit_depth_luma_minus8` | → | `bitDepthMinus8` |
| `coded_width` / `coded_height` | → | `ulWidth` / `ulHeight`（及 Max、Target） |
| `min_num_decode_surfaces` | → | `ulNumDecodeSurfaces`（可加大，不可減小） |
| `progressive_sequence` | → | `DeinterlaceMode` 的判斷依據 |
| `display_area` | → | `display_area`（或應用端自行裁切） |

---

## 9. 延伸：Jetson 的對照

Jetson 的 Multimedia API（V4L2）沒有 `CUVIDEOFORMAT`，對應概念是 V4L2 的格式查詢與 resolution change 事件：

- 格式與平面資訊：[[v4l2_format]]
- 解碼器封裝：[[NvVideoDecoder]]

若要做跨 dGPU / iGPU 的統一介面，可以把 `CUVIDEOFORMAT` 的欄位子集（codec、尺寸、chroma、位元深度、幀率）抽成自己的中立結構，兩邊的回呼各自填寫。

---

## 10. 相關筆記

- [[nvcuvid_h標頭檔解析]]、[[cuviddec_h標頭檔解析]]
- [[CUVIDDECODECREATEINFO]]、[[CUVIDPICPARAMS]]、[[CUVIDPARSERDISPINFO]]
- [[NvDecoder類別解析]]、[[NvCodecUtils]]
- [[NVIDIA硬體解編碼器架構]]、[[x86_NVIDIA_dGPU_硬體解編碼研究筆記]]
- [[ffmpeg_nvidia硬體解碼器系列]]
- [[Annex_B]]、[[NALU_Network_Abstraction_Layer_Unit]]
