---
title: CUVIDPICPARAMS
source: https://docs.nvidia.com/video-technologies/video-codec-sdk/
author: NVIDIA
published:
created: 2026-10-22
description: NVDEC parser 解析完一張畫面後交給 decoder 的圖片參數，含位元流指標、slice 偏移與各 codec 專屬資料（cuviddec.h）。
categorization: GPU > NVIDIA Video Codec SDK > NVDEC > 解碼結構
tags:
  - NVDEC
  - Video-Codec-SDK
  - cuviddec
  - 硬體解碼
  - 解碼順序
  - C-C++
---

# CUVIDPICPARAMS

定義於 `cuviddec.h`（見 [[cuviddec_h標頭檔解析]]）。parser 在 `pfnDecodePicture`（**解碼順序**）回呼中傳入，內容是 decoder 解一張畫面所需的全部資訊。使用者通常**不手動填寫**，只需原樣傳給 `cuvidDecodePicture`。

## 結構定義

```c
typedef struct _CUVIDPICPARAMS {
    int PicWidthInMbs;                 // 寬度（以 macroblock 為單位）
    int FrameHeightInMbs;              // 高度（以 macroblock 為單位）
    int CurrPicIdx;                    // 目前這張畫面使用的 decoder surface 索引
    int field_pic_flag;                // 1 = 場圖（交錯式）
    int bottom_field_flag;             // 1 = 下場
    int second_field;                  // 1 = 第二個場
    // --- 位元流資料 ---
    unsigned int nBitstreamDataLen;    // 位元流長度（位元組）
    const unsigned char *pBitstreamData;   // 指向位元流（由 parser 擁有）
    unsigned int nNumSlices;           // slice 數量
    const unsigned int *pSliceDataOffsets; // 各 slice 在位元流中的偏移
    int ref_pic_flag;                  // 1 = 此畫面會被參考
    int intra_pic_flag;                // 1 = 全 intra 畫面（I frame）
    unsigned int Reserved[30];
    // --- codec 專屬資料 ---
    union {
        CUVIDMPEG2PICPARAMS mpeg2;
        CUVIDH264PICPARAMS  h264;
        CUVIDVC1PICPARAMS   vc1;
        CUVIDMPEG4PICPARAMS mpeg4;
        CUVIDJPEGPICPARAMS  jpeg;
        CUVIDHEVCPICPARAMS  hevc;
        CUVIDVP8PICPARAMS   vp8;
        CUVIDVP9PICPARAMS   vp9;
        CUVIDAV1PICPARAMS   av1;
        unsigned int CodecReserved[1024];
    } CodecSpecific;
} CUVIDPICPARAMS;
```

## 欄位分類

| 類別 | 欄位 | 說明 |
|---|---|---|
| 尺寸 | `PicWidthInMbs`、`FrameHeightInMbs` | 以 16×16 macroblock 計 |
| surface | `CurrPicIdx` | 與 [[CUVIDPARSERDISPINFO]] 的 `picture_index` 對應，是兩個 callback 串起來的關鍵 |
| 掃描型態 | `field_pic_flag`、`bottom_field_flag`、`second_field` | 交錯式才有意義，見 [[Progressive_vs_Interlaced]] |
| 位元流 | `pBitstreamData`、`nBitstreamDataLen` | 一張畫面的壓縮資料，格式見 [[Annex_B]]、[[NALU_Network_Abstraction_Layer_Unit]] |
| slice | `nNumSlices`、`pSliceDataOffsets` | 各 slice 起點，見 [[H264_Slice]]、[[Slice_level_decoding]] |
| 參考關係 | `ref_pic_flag`、`intra_pic_flag` | 影響 DPB 管理，見 [[Instantaneous_Decoder-Refresh_Frame]] |
| codec 專屬 | `CodecSpecific` union | 依 codec 選一個成員（SPS/PPS 衍生資訊、參考畫面表 DPB 等） |

## 使用範例

```c
// 解碼順序 callback：parser 每解析完一張畫面就呼叫
static int CUDAAPI HandlePictureDecode(void *pUserData, CUVIDPICPARAMS *pPicParams)
{
    DecoderCtx *ctx = (DecoderCtx *)pUserData;
    if (!ctx->hDecoder) return 0;          // decoder 尚未在 sequence callback 建立

    // 交給硬體解碼，結果寫入 surface[CurrPicIdx]
    CUresult r = cuvidDecodePicture(ctx->hDecoder, pPicParams);
    return (r == CUDA_SUCCESS) ? 1 : 0;    // 0 = 失敗，parser 會中止
}
```

## 注意事項

- `pBitstreamData` 只在 callback 期間有效，**不可保存指標**，需要就自行複製。
- `CurrPicIdx` 的值範圍受 [[CUVIDDECODECREATEINFO]] 的 `ulNumDecodeSurfaces` 限制。
- `cuvidDecodePicture` 為非同步，真正取用畫面要在 display callback 用 `cuvidMapVideoFrame`（內部會等待解碼完成）。
- 若不用 parser 而自己解析（例如自製解碼流程），才需要自行填寫此結構及 `CodecSpecific`，難度高，通常直接用 `cuvidCreateVideoParser`。

## 相關筆記
- [[CUVIDDECODECREATEINFO]]、[[CUVIDPARSERDISPINFO]]
- [[NvDecoder類別解析]]、[[NVIDIA硬體解編碼器架構]]
