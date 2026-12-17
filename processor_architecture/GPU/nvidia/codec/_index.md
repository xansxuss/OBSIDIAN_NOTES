---
title: processor_architecture/GPU/nvidia/codec/ 目錄索引
source:
author:
published:
created: 2026-12-11
description: NVIDIA Video Codec SDK核心類別、底層標頭檔、CUVID結構體與架構說明的完整索引，含與Sample_code/Video_Codec_SDK/範例筆記的對應關係
categorization: processor_architecture/GPU/nvidia/codec
tags:
  - NVIDIA
  - VideoCodecSDK
  - index
---

# processor_architecture/GPU/nvidia/codec/ 目錄索引

本目錄收錄 NVIDIA Video Codec SDK（NVDEC/NVENC 硬體解編碼）的核心類別解析、底層 C API 標頭檔解析、CUVID 結構體參考，以及硬體架構概念說明。實際範例程式（AppDecode/AppEncode/AppTranscode）的筆記另置於 `Sample_code/Video_Codec_SDK/`（見該目錄 `_index.md`），兩者透過 `[[wikilink]]` 互相參照，避免內容重複或分散。

## 解碼端（NVDEC）

| 筆記 | 內容 |
|---|---|
| [[NvDecoder類別解析]] | `NvDecoder` C++ 封裝類別，依函式功能分類逐行說明（CUVID 解析器初始化、取幀、Reconfigure 動態重設） |
| [[cuviddec_h標頭檔解析]] | NVDEC 最底層 C API：`cuvidCreateDecoder`/`cuvidDecodePicture`/`cuvidMapVideoFrame` 等函式與 `CUVIDDECODECAPS` 等能力查詢結構體 |
| [[nvcuvid_h標頭檔解析]] | CUVID Parser API：`cuvidCreateVideoParser`/`cuvidParseVideoData`，負責把壓縮位元流解析成可送進 NVDEC 硬體的畫面單元 |
| `cuvid_struct/` | `CUVIDDECODECREATEINFO`、`CUVIDEOFORMAT`、`CUVIDPARSERDISPINFO`、`CUVIDPICPARAMS` 四篇核心結構體逐欄位解析 |

## 編碼端（NVENC）

| 筆記 | 內容 |
|---|---|
| [[NvEncoder類別解析]] | `NvEncoder` 抽象基底類別 + `NvEncoderCuda`/`NvEncoderD3D11`/`NvEncoderD3D12`/`NvEncoderGL`/`NvEncoderOutputInVidMem*` 子類別家族，依功能分類說明初始化/編碼主迴圈/Reconfigure/運動估計專用模式 |
| [[nvEncodeAPI_h標頭檔解析]] | NVENC 最底層 C API：函式指標表 `NV_ENCODE_API_FUNCTION_LIST`、編解碼器/預設檔 GUID、`NV_ENC_INITIALIZE_PARAMS`/`NV_ENC_CONFIG`、碼率控制模式、緩衝區格式列舉 |
| [[NVENC_VUI參數解析]] | 位元流 VUI 區段設定：色域、傳輸函數、轉換矩陣、像素範圍、色度取樣位置，附 SDR/HDR10 常見組合與 FFmpeg 對應參數 |

## 共用工具與架構說明

| 筆記 | 內容 |
|---|---|
| [[NvCodecUtils]] | `Utils/NvCodecUtils.h`：`YuvConverter`（半平面↔平面格式互轉）、`StopWatch` 等核心工具類別 |
| [[NvCodecUtils_其餘工具檔案]] | `Utils/` 其餘檔案：`ColorSpace.h/.cu`（YUV↔RGB色彩轉換kernel）、`FFmpegDemuxer.h`/`FFmpegStreamer.h`（容器讀寫封裝）、`Logger.h`（簡易日誌系統）、`NvEncoderCLIOptions.h`（編碼器命令列參數解析）、`BitDepth.cu`/`crc.cu`/`Resize.cu`（位元深度轉換/CRC校驗/影格縮放） |
| [[NVIDIA硬體解編碼器架構]] | NVENC/NVDEC 作為 GPU 上獨立 ASIC 區塊的硬體架構說明，dGPU（PCIe+CUDA/EGL interop）與 Jetson iGPU（V4L2 M2M + DMA-BUF zero-copy）兩條資料路徑的對照 |
| [[x86_NVIDIA_dGPU_硬體解編碼研究筆記]] | x86 dGPU 平台硬體解編碼器最精簡實作流程研究筆記 |

## 範例程式（詳見 Sample_code/Video_Codec_SDK/）

Video Codec SDK 12.0.16 官方 Samples 全部 23 支應用程式（AppDecode 9支、AppEncode 11支、AppTranscode 3支）的逐篇解析，見 `Sample_code/Video_Codec_SDK/_index.md`，每篇範例筆記內皆以 `[[wikilink]]` 回連本目錄對應的核心類別/標頭檔筆記。

## 相關專案筆記

- [[hw-decode-pipeline]]（使用者跨 dGPU/iGPU 硬體解碼 pipeline 主框架專案，本目錄全部筆記皆為其技術參考基礎）
- [[video-codec-sdk-decode-bench]]（使用者實際測試記錄：AppDecPerf 在 RTX 4070 SUPER / RTX PRO 6000 Blackwell Max-Q 上的解碼效能數據）
