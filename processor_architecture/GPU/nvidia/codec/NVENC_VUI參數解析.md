---
title: NVENC VUI 參數解析
source:
author:
published:
created: 2026-12-16
description: NVENC 編碼器的 VUI（Video Usability Information）設定說明，涵蓋各欄位用途、常用數值、HDR 與 SDR 組合、FFmpeg 對應參數與常見錯誤
categorization: processor_architecture/GPU/nvidia/codec
tags:
  - NVIDIA
  - VideoCodecSDK
  - NVENC
  - VUI
  - H264
  - HEVC
  - 色彩空間
---

# NVENC VUI 參數解析

## 什麼是 VUI

VUI（Video Usability Information）是 H.264 與 HEVC 位元流 SPS（Sequence Parameter Set）中的選擇性區段。它不影響解碼出來的像素值，只負責告訴播放器「這段影像應該怎麼正確顯示」，包括色彩標準、像素範圍（limited 或 full）、色度取樣位置與是否允許裁切邊緣。

NVENC 編碼器會把 VUI 寫入輸出碼流，因此設定錯誤時，播放器會用錯誤的色彩矩陣或範圍去還原畫面，造成偏色或亮度異常。

## 在 NVENC API 中的位置

設定路徑依編碼格式而不同，與 [[nvEncodeAPI_h標頭檔解析]] 中 `NV_ENC_INITIALIZE_PARAMS.encodeConfig`（型別為 `NV_ENC_CONFIG`）的巢狀結構一致：

```
NV_ENC_INITIALIZE_PARAMS
  └ encodeConfig (NV_ENC_CONFIG*)
      └ encodeCodecConfig
          ├ h264Config   → NV_ENC_CONFIG_H264  → VUI 結構 (H.264)
          └ hevcConfig   → NV_ENC_CONFIG_HEVC  → VUI 結構 (HEVC)
```

既有範例 [[VideoCodecSDK1216-AppEncode-01-CUDA核心編碼範例家族]] 中的寫法 `encodeConfig.encodeCodecConfig.h264Config.idrPeriod` 也是走同一條路徑。

- H.264 的 VUI 結構名稱為 `NV_ENC_CONFIG_H264_VUI_PARAMETERS`，欄位位於 `h264Config` 內。
- HEVC 有對應的 `NV_ENC_CONFIG_HEVC_VUI_PARAMETERS`，欄位大致相同。
- 欄位名稱（例如 `h264VUIParameters`）以 SDK 的 `nvEncodeAPI.h` 為準，本筆記未逐字核對標頭檔。

NVENC 只暴露 VUI 的一部分。像素長寬比、時序資訊（timing info）與 HRD 參數等 spec 欄位，通常不在這組設定中。

## 欄位說明

| 欄位 | 作用 | 常用值 |
|---|---|---|
| `overscanInfoPresentFlag` / `overscanInfo` | 是否允許播放器裁切邊緣（overscan） | `overscanInfo` 為 1 表示可裁切，0 表示必須顯示全部像素 |
| `videoSignalTypePresentFlag` | 是否寫入視訊訊號型別。為 0 時後續欄位都被忽略 | 設為 1 才會寫入下面的欄位 |
| `videoFormat` | 原始訊源格式 | 5 = unspecified（一般用途） |
| `videoFullRangeFlag` | 像素範圍 | 0 = limited（16 到 235，TV 範圍）；1 = full（0 到 255，PC 範圍） |
| `colourDescriptionPresentFlag` | 是否寫入色彩描述。為 0 時下面三個欄位被忽略 | 設為 1 才會寫入 |
| `colourPrimaries` | 色域（三原色座標） | 1 = BT.709；9 = BT.2020；2 = unspecified |
| `transferCharacteristics` | 傳輸函數（gamma 或 EOTF） | 1 = BT.709；13 = sRGB；16 = PQ（HDR10）；18 = HLG |
| `colourMatrix` | YUV 與 RGB 之間的轉換矩陣 | 1 = BT.709；5 或 6 = BT.601；9 = BT.2020 非恆定亮度（NCL）；2 = unspecified |
| `chromaSampleLocationFlag` / `chromaSampleLocationTop` / `chromaSampleLocationBottom` | 色度取樣位置（4:2:0 常用） | 0 = left；1 = center；2 = top-left；3 = top；4 = bottom-left；5 = bottom |
| `bitstreamRestrictionFlag` | 是否提供重排、DPB 與運動向量範圍等限制資訊 | 低延遲或需精準規劃緩衝區的播放器會讀取此資訊 |

## 常見組合

### SDR，BT.709，limited range（一般 1080p 或 4K 影片）

```c
NV_ENC_CONFIG_H264 *h264 = &config.encodeCodecConfig.h264Config;
h264->h264VUIParameters.videoSignalTypePresentFlag   = 1;
h264->h264VUIParameters.videoFormat                  = 5;  // unspecified
h264->h264VUIParameters.videoFullRangeFlag           = 0;  // limited
h264->h264VUIParameters.colourDescriptionPresentFlag = 1;
h264->h264VUIParameters.colourPrimaries              = 1;  // BT.709
h264->h264VUIParameters.transferCharacteristics      = 1;  // BT.709
h264->h264VUIParameters.colourMatrix                 = 1;  // BT.709
```

### HDR10（HEVC，10-bit）

- `colourPrimaries` = 9（BT.2020）
- `transferCharacteristics` = 16（PQ）
- `colourMatrix` = 9（BT.2020 NCL）
- 輸入格式需為 10-bit（例如 P010）。
- HDR 靜態中繼資料（Mastering Display、MaxCLL 與 MaxFALL）通常以 SEI 傳遞，不在 VUI 內。是否由 NVENC 支援需另外確認 SDK 版本。

## FFmpeg 對應

透過 `h264_nvenc` 或 `hevc_nvenc` 時，不需要直接呼叫 NVENC API。FFmpeg 會把下列通用選項寫入 VUI：

```bash
ffmpeg -i in.mp4 -c:v h264_nvenc \
  -color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv \
  out.mp4
```

| FFmpeg 選項 | 對應的 VUI 欄位 |
|---|---|
| `-color_primaries` | `colourPrimaries` |
| `-color_trc` | `transferCharacteristics` |
| `-colorspace` | `colourMatrix` |
| `-color_range` | `videoFullRangeFlag`（tv 為 limited，pc 為 full） |

## 注意事項

1. **VUI 只是標記，不會轉換色彩。** 若輸入的 YUV 實際為 full range，卻標成 limited，播放器會把畫面壓暗或偏色。標記必須與實際像素一致。
2. **RGB 轉 YUV 必須與 VUI 一致。** NVENC 接受的輸入格式（例如 NV12、P010、ARGB）決定是否需要先做色彩轉換。轉換矩陣要與 `colourMatrix` 相同，範例可參考 [[NvCodecUtils_其餘工具檔案]] 中的 `ColorSpace` 相關實作。
3. **未設定時的行為。** 多數欄位預設為 unspecified，播放器通常依解析度推測色彩標準。大於 HD 的影片建議明確標記，避免推測錯誤。
4. **HDR 不只靠 VUI。** 只設定 VUI 而沒有 10-bit 輸入與 SEI 中繼資料，播放器仍可能不進入 HDR 模式。

## Jetson MMAPI 的 VUI 行為（參考）

Jetson 的 MMAPI 不走 NVENC 桌面 API，VUI 由 `NvVideoEncoder` 的 `setInsertVuiEnabled` 控制。依 [[Jetson_MMAPI_編解碼參數]] 第 3.5 節與 2026-12-16 的 AGX 實驗：

- 完全不呼叫 `setInsertVuiEnabled`：輸出沒有 VUI。
- 呼叫並傳 `true` 或 `false`：輸出都有 VUI，因此「關閉」無效。

這個行為只適用於 Jetson MMAPI，不能直接套用到上面的 NVENC 桌面 API。

## 相關筆記（VUI 內容的其他位置）

- [[Jetson_MMAPI_編解碼參數]]：Jetson 的 VUI 插入開關與色彩參數實驗
- [[NvVideoEncoder]]：Jetson MMAPI 編碼器封裝，`setInsertVuiEnabled` 所在位置
- [[CUVIDEOFORMAT]]：解碼端從位元流 VUI 讀取的色彩欄位
- [[nvcuvid_h標頭檔解析]]：CUVID 結構中對應 H.264 E.2.1 VUI 語意的欄位說明

## 心智圖

```mermaid
mindmap
  root((NVENC VUI))
    定位
      SPS 選擇性區段
      不影響像素解碼
      告訴播放器如何顯示
    API 路徑
      encodeConfig
        encodeCodecConfig
          h264Config
          hevcConfig
    視訊訊號
      videoFormat
      videoFullRangeFlag limited 或 full
    色彩描述
      colourPrimaries 色域
      transferCharacteristics 傳輸函數
      colourMatrix 轉換矩陣
    常見組合
      SDR BT.709 limited
      HDR10 BT.2020 PQ 10-bit
    FFmpeg 對應
      color_primaries
      color_trc
      colorspace
      color_range
    常見錯誤
      標記與實際像素不符
      RGB 轉 YUV 矩陣不一致
      HDR 缺少 SEI 中繼資料
```

## 查證狀態

- 本筆記由 NVENC API 與 H.264/HEVC 規格的一般知識整理。vault 內的 Video Codec SDK 12.0.16 相關筆記沒有 VUI 章節。
- 欄位名稱、數值範圍與預設值，請以 SDK 的 `nvEncodeAPI.h` 逐一核對後再使用。

## 相關筆記

- [[nvEncodeAPI_h標頭檔解析]]：NVENC 底層 C API 與 `NV_ENC_CONFIG` 結構
- [[NvEncoder類別解析]]：`NvEncoder` 封裝類別，設定參數的位置
- [[NVIDIA硬體解編碼器架構]]：NVENC 硬體架構與資料路徑
- [[_index]]：本目錄索引
