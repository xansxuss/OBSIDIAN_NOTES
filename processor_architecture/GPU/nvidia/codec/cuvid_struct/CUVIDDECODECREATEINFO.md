---
title: CUVIDDECODECREATEINFO
source: https://docs.nvidia.com/video-technologies/video-codec-sdk/
author: NVIDIA
published:
created: 2026-10-22
description: 建立 NVDEC decoder（cuvidCreateDecoder）時使用的設定結構，決定 codec、解析度、surface 數量與輸出格式（cuviddec.h）。
categorization: GPU > NVIDIA Video Codec SDK > NVDEC > 解碼器建立
tags:
  - NVDEC
  - Video-Codec-SDK
  - cuviddec
  - 硬體解碼
  - decoder-設定
  - C-C++
---

# CUVIDDECODECREATEINFO

定義於 `cuviddec.h`（見 [[cuviddec_h標頭檔解析]]）。傳給 `cuvidCreateDecoder` 來建立 `CUvideodecoder` 控制代碼。通常在 parser 的 `pfnSequenceCallback`（取得 `CUVIDEOFORMAT`）中填寫並建立。

## 結構定義

```c
typedef struct _CUVIDDECODECREATEINFO {
    unsigned long ulWidth;               // 編碼序列寬度（像素）
    unsigned long ulHeight;              // 編碼序列高度（像素）
    unsigned long ulNumDecodeSurfaces;   // 內部解碼 surface 數量
    cudaVideoCodec CodecType;            // cudaVideoCodec_H264 / HEVC / AV1 ...
    cudaVideoChromaFormat ChromaFormat;  // 色度取樣：420 / 422 / 444 / Monochrome(黑白)
    unsigned long ulCreationFlags;       // cudaVideoCreate_PreferCUVID 等
    unsigned long bitDepthMinus8;        // 位元深度 - 8（8-bit → 0，10-bit → 2）
    unsigned long ulIntraDecodeOnly;     // 1 = 影片全為 intra frame
    unsigned long ulMaxWidth;            // reconfigure 時的最大寬度
    unsigned long ulMaxHeight;           // reconfigure 時的最大高度
    unsigned long Reserved1;
    struct { short left, top, right, bottom; } display_area;  // 要顯示的區域（裁切）
    cudaVideoSurfaceFormat OutputFormat; // NV12 / P016 / YUV444 ...
    cudaVideoDeinterlaceMode DeinterlaceMode; // Weave / Bob / Adaptive
    unsigned long ulTargetWidth;         // 縮放後輸出寬度（需對齊 2）
    unsigned long ulTargetHeight;        // 縮放後輸出高度（需對齊 2）
    unsigned long ulNumOutputSurfaces;   // 可同時 map 的輸出 surface 數
    CUvideoctxlock vidLock;              // CUDA context 鎖
    struct { short left, top, right, bottom; } target_rect;   // 輸出畫面中的目標矩形
    unsigned long enableHistogram;
    unsigned long Reserved2[4];
} CUVIDDECODECREATEINFO;
```

## 欄位分類

| 類別 | 欄位 | 說明 |
|---|---|---|
| 視訊格式 | `CodecType`、`ChromaFormat`、`bitDepthMinus8` | 來自 `CUVIDEOFORMAT`，必須與硬體能力相符（先用 `cuvidGetDecoderCaps` 查詢） |
| 尺寸 | `ulWidth/Height`、`ulMaxWidth/Height` | Max 用於中途解析度改變時 `cuvidReconfigureDecoder` |
| surface 數 | `ulNumDecodeSurfaces`、`ulNumOutputSurfaces` | 前者建議用 `CUVIDEOFORMAT::min_num_decode_surfaces`；後者是可同時 map 的數量 |
| 輸出 | `OutputFormat`、`DeinterlaceMode` | 8-bit 用 NV12；>8-bit 用 P016（見 [[NV12_YV12_YUV的主要格式]]） |
| 後處理 | `display_area`、`ulTargetWidth/Height`、`target_rect` | 裁切、縮放（由 NVDEC 硬體完成） |
| 同步 | `ulCreationFlags`、`vidLock` | 與 CUDA context 共用時的鎖 |

## 使用範例（參考 `NvDecoder::HandleVideoSequence`）

```c
// parser 偵測到序列參數後呼叫；回傳值為 decode surface 數（>1 = 成功）
static int CUDAAPI HandleVideoSequence(void *pUserData, CUVIDEOFORMAT *pFmt)
{
    DecoderCtx *ctx = (DecoderCtx *)pUserData;

    CUVIDDECODECREATEINFO info = {};                 // 先全部歸零，避免 Reserved 有垃圾值
    info.CodecType           = pFmt->codec;
    info.ChromaFormat        = pFmt->chroma_format;
    info.bitDepthMinus8      = pFmt->bit_depth_luma_minus8;
    info.OutputFormat        = (pFmt->bit_depth_luma_minus8 > 0)
                               ? cudaVideoSurfaceFormat_P016
                               : cudaVideoSurfaceFormat_NV12;
    info.DeinterlaceMode     = pFmt->progressive_sequence
                               ? cudaVideoDeinterlaceMode_Weave
                               : cudaVideoDeinterlaceMode_Adaptive;
    info.ulWidth             = pFmt->coded_width;
    info.ulHeight            = pFmt->coded_height;
    info.ulMaxWidth          = pFmt->coded_width;    // 不需 reconfigure 時等同 Width
    info.ulMaxHeight         = pFmt->coded_height;
    info.ulTargetWidth       = pFmt->coded_width;    // 不縮放
    info.ulTargetHeight      = pFmt->coded_height;
    info.ulNumDecodeSurfaces = pFmt->min_num_decode_surfaces;
    info.ulNumOutputSurfaces = 2;
    info.ulCreationFlags     = cudaVideoCreate_PreferCUVID;
    info.vidLock             = ctx->ctxLock;

    cuvidCreateDecoder(&ctx->hDecoder, &info);       // 建立 decoder
    return info.ulNumDecodeSurfaces;                 // 回傳 surface 數，>1 表示成功
}
```

## 注意事項

- 一定先 `= {}` 歸零，未使用的欄位留 0。
- 若影片實際位元深度、色度格式不被硬體支援，`cuvidCreateDecoder` 會失敗，需先查 caps。
- `ulNumDecodeSurfaces` 太少會造成 [[CUVIDPARSERDISPINFO]] 的 surface 被佔用而卡住；太多則浪費顯示記憶體。
- 在多路解碼時，`vidLock` 與 CUDA context 管理需一致，見 [[x86_NVIDIA_dGPU_硬體解編碼研究筆記]]。

## 相關筆記
- [[CUVIDPICPARAMS]]、[[CUVIDPARSERDISPINFO]]
- [[NvDecoder類別解析]]、[[NvCodecUtils]]、[[NVIDIA硬體解編碼器架構]]
