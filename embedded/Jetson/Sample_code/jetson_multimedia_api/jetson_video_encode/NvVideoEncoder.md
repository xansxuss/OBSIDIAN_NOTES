---
title: NvVideoEncoder 原始碼解析（V4L2 硬體編碼器封裝類別）
source:
author:
published:
created: 2026-12-11
description: 解析 Jetson Multimedia API 中 NvVideoEncoder 如何封裝 V4L2 M2M 介面操作 NVENC 硬體編碼器，與 NvVideoDecoder 的平面語意對照
categorization: embedded
tags:
  - jetson
  - v4l2
  - nvenc
  - video-encode
  - embedded-linux
  - multimedia-api
---

## 背景概念

`NvVideoEncoder` 是 [[NvVideoDecoder]] 的編碼端對應類別，同樣繼承自 `NvV4l2Element`，封裝對 Jetson 硬體編碼器（NVENC）的 V4L2 M2M 操作。

- **裝置節點**：`/dev/nvhost-msenc`（對照解碼器的 `/dev/nvhost-nvdec`/`/dev/v4l2-nvdec`），同樣要求驅動支援 `V4L2_CAP_VIDEO_M2M_MPLANE` 能力。
- **Output/Capture plane 語意與解碼器完全相反**：
  - **Output plane（輸出平面）**：使用者**輸入**未壓縮的原始 YUV 影像（這裡是編碼器的「輸入」，命名沿用 V4L2 慣例從驅動視角出發）。
  - **Capture plane（擷取平面）**：編碼完成後，驅動把壓縮碼流（H.264/H.265 等）放在這裡讓使用者**擷取**。
  - 對照 [[NvVideoDecoder]]：解碼器是「output plane 進壓縮資料、capture plane 出原始影像」，編碼器則完全顛倒——這個鏡像關係是理解整個 V4L2 M2M 編解碼器 API 設計時最容易混淆、但也最關鍵的一點。
- 與解碼器相同的狀態機順序限制：**設定格式 → 要求 buffer → streamon**，順序不能顛倒。
- `setOutputPlaneFormat` 文件註解特別標註前置條件：「應用程式必須先呼叫 `setCapturePlaneFormat` 設定好擷取平面格式，才能呼叫本方法設定輸出平面格式」——這與解碼器端「先設 output 再設 capture」的慣用順序相反，是容易踩的坑。

## 類別設計重點（NvVideoEncoder.h）

### 工廠方法
```cpp
static NvVideoEncoder *createVideoEncoder(const char *name, int flags = 0);
```
與 `NvVideoDecoder::createVideoDecoder` 同樣的工廠方法模式，建構子為 private，失敗時回傳 `NULL`。

### 格式設定 API（順序與解碼器相反）
- `setCapturePlaneFormat(pixfmt, width, height, sizeimage)`：**先呼叫**，設定編碼輸出的壓縮格式與單一 buffer 最大容量。
- `setOutputPlaneFormat(pixfmt, width, height, cs)`：**後呼叫**，設定輸入原始影像的像素格式、解析度，並可指定 `v4l2_colorspace`（色彩空間，預設 `V4L2_COLORSPACE_SMPTE170M`，對應標準 SD 視訊色域）。

### 碼率與畫質控制（皆透過 `VIDIOC_S_EXT_CTRLS`）
- `setBitrate(bitrate)`：設定目標位元率（bps）。
- `setRateControlMode(v4l2_mpeg_video_bitrate_mode mode)`：切換碼率控制模式（CBR/VBR，對照 [[nvEncodeAPI_h標頭檔解析]] 介紹的 x86 NVENC 同類概念 `NV_ENC_PARAMS_RC_MODE`）。
- `setQpRange(MinQpI, MaxQpI, MinQpP, MaxQpP)`：分別限制 I-frame 與 P-frame 的量化參數（QP）上下界，用於在固定碼率模式下避免畫質波動過大。
- `setProfile(profile)` / `setLevel(level)`：編碼規格的 Profile/Level（如 H.264 High Profile Level 4.1），決定編碼器可使用的特性集合與硬體相容性上限。

### GOP 結構與參考畫面控制
- `setIFrameInterval(interval)`：設定 I-frame 間隔（GOP 長度）。
- `setNumBFrames(num)`：設定每個 GOP 內 B-frame 數量。
- `setNumReferenceFrames(num_frames)`：設定可用參考畫面數量，影響運動補償搜尋範圍與記憶體用量。
- `forceIDR()`：強制下一張畫面編碼為 IDR（Instantaneous Decoder Refresh），常用於串流中途需要讓新加入的用戶端能從乾淨的參考點開始解碼。
- `setInsertSpsPpsAtIdrEnabled(enabled)`：是否在每個 IDR 畫面前重新插入 SPS/PPS 參數集（對串流容錯與用戶端中途加入很重要）。
- `setInsertVuiEnabled(enabled)`：是否插入 VUI（Video Usability Information，包含色彩空間、長寬比等播放提示資訊）。

### 進階特性
- `setROIParams(buffer_index, v4l2_enc_frame_ROI_params &params)`：設定該畫面的 Region of Interest（感興趣區域），讓編碼器對指定區域分配更多位元預算以保留較高畫質（常見於監控應用中只需臉部/車牌區域保持高清晰度的場景）。
- `setSliceLength(type, length)`：設定 slice 切分方式與長度，影響錯誤隔離粒度與低延遲串流的封包大小。
- `setHWPresetType(v4l2_enc_hw_preset_type type)`：硬體編碼器的速度/品質預設檔（類比 x86 NVENC 的 P1~P7 預設檔，見 [[nvEncodeAPI_h標頭檔解析]]）。
- `setVirtualBufferSize(size)`：設定編碼器內部虛擬緩衝區大小（CPB, Coded Picture Buffer），與碼率控制演算法的瞬時位元率波動容忍度相關。
- `getMetadata(buffer_index, ...)`：依 buffer index 查詢該畫面實際編碼結果的中繼資料（如實際使用的 QP、畫面類型等）。

## 與 NvVideoDecoder 的對照總結

| 面向 | NvVideoDecoder | NvVideoEncoder |
|---|---|---|
| 裝置節點 | `/dev/nvhost-nvdec` | `/dev/nvhost-msenc` |
| Output plane 內容 | 壓縮編碼資料（輸入） | 原始 YUV 影像（輸入） |
| Capture plane 內容 | 原始 YUV 影像（輸出） | 壓縮編碼資料（輸出） |
| 格式設定順序 | 先 output 再 capture（一般慣例） | 先 capture 再 output（API文件明確要求） |
| 特有控制 | AV1 operating point、GDR串流、DPB停用 | 碼率控制模式、QP範圍、ROI、GOP結構 |

兩者共同繼承 `NvV4l2Element`/`NvV4l2ElementPlane`（見 [[NvV4l2Element]]、[[NvV4l2ElementPlane]]），共用同一套 `CHECK_V4L2_RETURN`、三組防呆巨集（`RETURN_ERROR_IF_FORMATS_SET`等）的設計模式，實作風格高度一致——理解了 [[NvVideoDecoder]] 的實作細節後，`NvVideoEncoder.cpp` 的對應方法（`setBitrate`/`setIFrameInterval`等）幾乎都遵循同一套「防呆檢查 → memset歸零ext_control結構 → 填入V4L2_CID_xxx與值 → setExtControls() → CHECK_V4L2_RETURN」流程，不需要逐一重新分析。

## 待釐清 / 下一步

- `v4l2_enc_frame_ROI_params`、`v4l2_enc_slice_length_type` 等擴充結構體定義於 `v4l2_nv_extensions.h`，尚未逐欄位拆解。
- 實際範例中如何呼叫這些 API 組成完整編碼流程，見 `01_video_encode` 範例（另行整理）。

## 相關筆記

- [[NvVideoDecoder]]（解碼端對應類別，兩者 plane 語意互為鏡像）
- [[NvV4l2Element]]、[[NvV4l2ElementPlane]]（共同的父類別，V4L2 M2M 操作的基礎封裝）
- [[nvEncodeAPI_h標頭檔解析]]（x86 dGPU 平台 NVENC 的對應 C API，可對照理解 Jetson V4L2-based 介面 vs. x86 nvEncodeAPI 介面在設計哲學上的異同）
