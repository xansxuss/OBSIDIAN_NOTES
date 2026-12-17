---
title: Video Codec SDK 12.0.16 Samples 筆記索引
source: Video_Codec_SDK_12.0.16/Samples/
author: NVIDIA
published:
created: 2026-12-11
description: Video Codec SDK 12.0.16官方Samples（AppDecode/AppEncode/AppTranscode共23支應用）筆記總覽，與processor_architecture/GPU/nvidia/codec/目錄下核心類別/標頭檔筆記互相參照
categorization: processor_architecture/GPU/nvidia/Sample_code/Video_Codec_SDK
tags:
  - NVIDIA
  - VideoCodecSDK
  - index
---

# Video Codec SDK 12.0.16 Samples 筆記索引

本目錄整理 `/mnt/storage_1/Video_Codec_SDK_12.0.16/Samples/` 下全部 23 支範例應用程式（AppDecode 9支、AppEncode 11支、AppTranscode 3支），並與既有 `processor_architecture/GPU/nvidia/codec/` 目錄下的核心類別與底層標頭檔筆記合併整理，避免重複/分散（詳見該目錄下的 `_index.md`）。

## 完成狀態總覽

| 子目錄 | 範例數 | 涵蓋筆記 | 狀態 |
|---|---|---|---|
| AppDecode | 9 | [[VideoCodecSDK1216-AppDecode-01-核心解碼範例家族]]（AppDec/AppDecMem/AppDecMultiFiles/AppDecMultiInput/AppDecLowLatency/AppDecPerf，6支）、[[VideoCodecSDK1216-AppDecode-02-顯示與影像格式輸出範例家族]]（AppDecD3D/AppDecGL/AppDecImageProvider，3支） | ✅ 已完成（9/9） |
| AppEncode | 11 | [[VideoCodecSDK1216-AppEncode-01-CUDA核心編碼範例家族]]（AppEncCuda/AppEncPerf/AppEncQual/AppEncME/AppEncLowLatency/AppEncDec，6支）、[[VideoCodecSDK1216-AppEncode-02-顯示互通與Vulkan運動估計範例家族]]（AppEncD3D9/AppEncD3D11/AppEncD3D12/AppEncGL/AppMotionEstimationVkCuda，5支） | ✅ 已完成（11/11） |
| AppTranscode | 3 | [[VideoCodecSDK1216-AppTranscode-01-AllSamples]]（AppTrans/AppTransOneToN/AppTransPerf，3支） | ✅ 已完成（3/3） |

**合計：23/23 支 Samples 應用程式已全數整理完成。**

## 與 codec/ 目錄核心類別筆記的對應關係

| 範例依賴的核心類別/標頭檔 | 筆記位置 |
|---|---|
| `NvDecoder`（解碼器封裝類別） | [[NvDecoder類別解析]]（既有，位於 `codec/`） |
| `NvEncoder`/`NvEncoderCuda`/`NvEncoderD3D11`/`NvEncoderD3D12`/`NvEncoderGL`/`NvEncoderOutputInVidMem*`（編碼器封裝類別家族） | [[NvEncoder類別解析]]（本次新增，位於 `codec/`） |
| `cuviddec.h`（NVDEC 底層 C API） | [[cuviddec_h標頭檔解析]]（既有，位於 `codec/`） |
| `nvcuvid.h`（NVDEC Parser API） | [[nvcuvid_h標頭檔解析]]（既有，位於 `codec/`） |
| `nvEncodeAPI.h`（NVENC 底層 C API） | [[nvEncodeAPI_h標頭檔解析]]（本次新增，位於 `codec/`） |
| `Utils/NvCodecUtils.h`（`YuvConverter`/`StopWatch` 等核心工具） | [[NvCodecUtils]]（既有，位於 `codec/`） |
| `Utils/` 其餘檔案（ColorSpace/FFmpegDemuxer/FFmpegStreamer/Logger/NvEncoderCLIOptions/BitDepth/crc/Resize） | [[NvCodecUtils_其餘工具檔案]]（本次新增，位於 `codec/`） |
| CUVID 相關結構體（`CUVIDDECODECREATEINFO` 等4篇） | `codec/cuvid_struct/`（既有） |

## 跨筆記核心觀察

- **零拷貝設計哲學貫穿全系列**：NVDEC 解碼輸出的 NV12 格式與 NVENC 輸入的 NV12 格式一致（見 [[nvEncodeAPI_h標頭檔解析]]），使得 AppTranscode 家族能在單一 CUDA context 內完成「解碼→編碼」全程留在 GPU 顯示記憶體內，不需任何 CPU 中轉；同樣的設計哲學也體現在 AppDecMultiInput 的 CUDA kernel 後處理、AppEncCuda 的輸出留存顯存變體。
- **解碼端與編碼端的範例家族高度對稱**：AppDecPerf↔AppEncPerf↔AppTransPerf（效能基準測試三部曲）、AppDecLowLatency↔AppEncLowLatency（低延遲模式）、AppDec*的D3D/GL顯示互通↔AppEncode的D3D9/11/12/GL編碼輸入互通，都是同一套設計理念在解碼/編碼兩側的鏡像展現。
- **NVENC 的運動估計專用模式（ME-only Mode）** 是容易被忽略但獨特的進階特性：AppEncME 展示基本用法，AppMotionEstimationVkCuda 更進一步示範如何讓 Vulkan 渲染管線透過 CUDA 互通直接餵給這個硬體加速功能，完全不涉及壓縮編碼。
- **NVDEC/NVENC 是 GPU 上實體獨立的 ASIC 硬體單元**（不佔用 CUDA 核心算力，見 [[NVIDIA硬體解編碼器架構]]），這是 AppTransPerf 能把解碼/編碼拆成獨立執行緒真正並行運作的硬體基礎。

## 相關筆記

- `codec/_index.md`（整個 `processor_architecture/GPU/nvidia/codec/` 目錄的完整索引，含核心類別/標頭檔/本篇 Samples 的統整關係）
- [[hw-decode-pipeline]]（使用者跨 dGPU/iGPU 硬體解碼 pipeline 專案，本系列範例是其解碼/編碼整合層的主要參考）
- [[video-codec-sdk-decode-bench]]（使用者實際用 AppDecPerf 測試解碼效能的記錄）
