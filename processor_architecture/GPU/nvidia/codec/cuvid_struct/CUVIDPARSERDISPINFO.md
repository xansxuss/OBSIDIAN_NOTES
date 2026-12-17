---
title: CUVIDPARSERDISPINFO
source: https://docs.nvidia.com/video-technologies/video-codec-sdk/
author: NVIDIA
published:
created: 2026-10-22
description: NVDEC 解析器在「顯示順序」通知某張畫面可顯示時，所傳遞的資訊結構（nvcuvid.h）。
categorization: GPU > NVIDIA Video Codec SDK > NVDEC > 解析器結構
tags:
  - NVDEC
  - Video-Codec-SDK
  - nvcuvid
  - 硬體解碼
  - 顯示順序
  - C-C++
---

# CUVIDPARSERDISPINFO

定義於 `nvcuvid.h`（見 [[nvcuvid_h標頭檔解析]]）。是 parser 呼叫 `pfnDisplayPicture` 時傳入的參數，代表「**這張畫面已依顯示順序輪到了，可以取出**」。

## 結構定義

```c
typedef struct _CUVIDPARSERDISPINFO {
    int picture_index;          // 解碼器內部 surface 索引（對應 CUVIDPICPARAMS::CurrPicIdx）
    int progressive_frame;      // 1 = 漸進式；0 = 交錯式
    int top_field_first;        // 1 = 先顯示上場（top field）
    int repeat_first_field;     // 額外重複的場數
    CUvideotimestamp timestamp; // PTS（long long），由 cuvidParseVideoData 的封包帶入
} CUVIDPARSERDISPINFO;
```

| 欄位 | 用途 |
|---|---|
| `picture_index` | 最重要。之後用 `cuvidMapVideoFrame` 取得該畫面的裝置指標 |
| `progressive_frame` / `top_field_first` | 是否需去交錯、場序（參考 [[Progressive_vs_Interlaced]]） |
| `repeat_first_field` | 1 = 反向電視電影（ivtc）、2 = 畫面加倍、4 = 畫面三倍、-1 = 未配對的場 |
| `timestamp` | 原樣傳回你送進 parser 的 PTS |

## 在解碼流程中的位置

parser 依序觸發三個 callback（回呼函式）：

1. `pfnSequenceCallback`：偵測到序列參數 → 建立 decoder，見 [[CUVIDDECODECREATEINFO]]。
2. `pfnDecodePicture`：**解碼順序**，收到 [[CUVIDPICPARAMS]]，呼叫 `cuvidDecodePicture`。
3. `pfnDisplayPicture`：**顯示順序**，收到 `CUVIDPARSERDISPINFO*`。

有 B-frame 時解碼順序 ≠ 顯示順序，所以靠它拿到「排好序的畫面」。

## 使用範例

```c
static int CUDAAPI HandlePictureDisplay(void *pUserData, CUVIDPARSERDISPINFO *pDispInfo)
{
    DecoderCtx *ctx = (DecoderCtx *)pUserData;
    if (!pDispInfo) return 0;                       // 防禦性檢查

    // 1. 後處理參數：告訴 decoder 這張畫面的掃描型態
    CUVIDPROCPARAMS vpp = {};
    vpp.progressive_frame = pDispInfo->progressive_frame;
    vpp.top_field_first   = pDispInfo->top_field_first;
    vpp.second_field      = 0;                      // 簡化寫法，見下方「官方範例做法」

    // 2. 用 picture_index 把 surface map 成裝置指標
    CUdeviceptr dpFrame = 0;
    unsigned int pitch = 0;
    cuvidMapVideoFrame(ctx->hDecoder, pDispInfo->picture_index, &dpFrame, &pitch, &vpp);

    // 3. 處理畫面（複製、推論、轉 RGB…）；NV12 device 記憶體，pitch 為每列位元組數
    ProcessFrame(ctx, dpFrame, pitch, pDispInfo->timestamp);

    // 4. 一定要 unmap，surface 才能被回收
    cuvidUnmapVideoFrame(ctx->hDecoder, dpFrame);
    return 1;                                       // 1 = 成功
}
```

### 官方範例做法（`NvDecoder::HandlePictureDisplay`）
SDK 範例會設定 `second_field = repeat_first_field + 1`、`unpaired_field = (repeat_first_field < 0)`、`output_stream = m_cuvidStream`，map 後以 `cuMemcpy2DAsync` 複製到自己的緩衝區再 unmap。處理交錯式影片時應照官方寫法，上面的 `second_field = 0` 只適用漸進式。見 [[NvDecoder類別解析]]。

## 注意事項

- `picture_index` **不是流水號**，範圍為 `0 ~ ulNumDecodeSurfaces-1`，會被重複使用，map 後盡快複製並 unmap。
- surface 太少或遲遲不 unmap，decoder 會因無空閒 surface 而卡住。
- callback 回傳 0 代表失敗，parser 中止。
- 要拿到 PTS，需在 `CUVIDSOURCEDATAPACKET` 設 `CUVID_PKT_TIMESTAMP` 旗標並填 `timestamp`，否則為 0。

## 相關筆記
- [[CUVIDPICPARAMS]]、[[CUVIDDECODECREATEINFO]]
- [[cuviddec_h標頭檔解析]]、[[NvCodecUtils]]
- [[NVIDIA硬體解編碼器架構]]、[[x86_NVIDIA_dGPU_硬體解編碼研究筆記]]
