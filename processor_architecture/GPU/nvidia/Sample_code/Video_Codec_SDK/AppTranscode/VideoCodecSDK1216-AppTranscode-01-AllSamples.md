---
title: Video Codec SDK 12.0.16 範例解析 - AppTranscode 轉碼範例家族（AppTrans + AppTransOneToN + AppTransPerf）
source: Video_Codec_SDK_12.0.16/Samples/AppTranscode/{AppTrans,AppTransOneToN,AppTransPerf}/
author: NVIDIA
published:
created: 2026-12-11
description: NvDecoder+NvEncoderCuda組合的單一行程內轉碼應用3篇範例，涵蓋基本轉碼(含位元深度轉換)/一路解碼多路不同解析度輸出(1:N)/多路轉碼效能測試
categorization: processor_architecture/GPU/nvidia/Sample_code/Video_Codec_SDK
tags:
  - NVIDIA
  - VideoCodecSDK
  - NVDEC
  - NVENC
  - Transcode
  - sample-code
---

# AppTranscode 轉碼範例家族（AppTrans + AppTransOneToN + AppTransPerf）

> 這 3 篇範例共同的核心概念是「解碼輸出直接作為編碼輸入」——把 [[VideoCodecSDK1216-AppDecode-01-核心解碼範例家族]] 介紹的 `NvDecoder` 與 [[VideoCodecSDK1216-AppEncode-01-CUDA核心編碼範例家族]] 介紹的 `NvEncoderCuda` 在**單一行程內**串接起來，形成「解壓縮 → （可選的格式/解析度轉換）→ 重新壓縮」的轉碼管線。這與放在 `AppEncode/` 目錄、強調「編碼與解碼兩端解耦、各自獨立執行緒/行程」的 AppEncDec（見 [[VideoCodecSDK1216-AppEncode-01-CUDA核心編碼範例家族]]）在設計重點上有明確區隔：轉碼範例著重單一行程內的高效銜接（可對照 [[nvEncodeAPI_h標頭檔解析]] 提到 NV12 格式在解碼/編碼端共通的設計用意），而非跨行程/跨機器的串流收發。

## 一、AppTrans——基本轉碼範例（含位元深度轉換）

```cpp
/* 程式註解: If requested by the user, the bit-depth of the decoded content will be
 *           converted to the target bit-depth before encoding. The only supported
 *           conversions are from 8 bit to 10 bit (per component) and vice versa. */
NvDecoder dec(cuContext, true, FFmpeg2NvCodecId(demuxer.GetVideoCodec()), false, true);
// 解碼迴圈中,若使用者要求輸出位元深度與來源不同:
pEnc.reset(new NvEncoderCuda(cuContext, dec.GetWidth(), dec.GetHeight(), nOutBitDepth == 8 ? NV_ENC_BUFFER_FORMAT_NV12 : NV_ENC_BUFFER_FORMAT_YUV420_10BIT, ...));
NvEncoderCuda::CopyToDeviceFrame(cuContext, dec.GetFrame(), ...);   // 解碼輸出直接拷貝進編碼器輸入緩衝區(同一CUDA context內,全程留在GPU)
```
這是最基本的轉碼範例：`NvDecoder` 解出一張影格後，直接透過 `NvEncoderCuda::CopyToDeviceFrame()` 把解碼輸出緩衝區的內容拷貝進編碼器的輸入緩衝區（因兩者都在同一個 CUDA context 內，這個拷貝是 GPU 內部的裝置對裝置拷貝，不經過 CPU），再呼叫 `EncodeFrame()` 完成轉碼。本範例額外示範了一個實務常見需求：**位元深度轉換**（8-bit↔10-bit，例如把一般 SDR 內容轉成 HDR 相容的 10-bit 格式、或反向把 10-bit 內容降為 8-bit 以相容舊裝置），這會呼叫 [[NvCodecUtils_其餘工具檔案]] 介紹的 `BitDepth.cu`（`ConvertUInt8ToUInt16`/`ConvertUInt16ToUInt8`）在拷貝過程中順便完成轉換。

## 二、AppTransOneToN——一路解碼、多路不同解析度輸出（1:N 轉碼）

```cpp
/* 程式註解: Decoding of frames from the input stream takes place on the main thread
 *           and new threads are spawned for each output stream. A different
 *           resolution can be specified for each output stream... */
NvDecoder dec(cuContext, true, FFmpeg2NvCodecId(demuxer.GetVideoCodec()), false, true);  // 主執行緒: 只解碼一次
for (每個輸出解析度設定) {
    NvEncCudaPtr encPtr(new NvEncoderCuda(cuContext, vResolution[i].x, vResolution[i].y, ...));  // 各自建立不同解析度的編碼器
}
void TranscodeOneToN(NvDecoder *pDec, ..., std::vector<NvEncCudaPtr>& vEncoders, ...) {
    // 主執行緒解碼後,為每一路輸出各自產生一條執行緒執行 EncProc(),在編碼前先做縮放(若目標解析度與來源不同)
    vpth.push_back(NvThread(std::thread(EncProc, vEncoders[i].get(), apSrcFrame, ...)));
}
```
這正是影音串流服務常見的 **ABR（Adaptive Bitrate，自適應位元率）多解析度輸出**架構的最小可行實作：來源只需解碼一次（避免重複解碼浪費算力），解碼輸出的單一份影格資料分送給多個獨立執行緒，各自依目標解析度先做縮放（呼叫 [[NvCodecUtils_其餘工具檔案]] 的 `Resize.cu`）再各自編碼成不同解析度/碼率的輸出串流——這就是 YouTube/Netflix 等影音平台同時產生 1080p/720p/480p 等多種畫質版本背後的基本原理，本範例預設產生 1280×720 與 800×480 兩種輸出。

## 三、AppTransPerf——多路轉碼效能基準測試

```cpp
/* 程式註解: This sample application takes a single input stream and spawns N pairs
 *           of thread. In each pair, one thread is responsible for decoding the input
 *           stream and making the decoded frames available to the other thread for encoding. */
void TransProc(CUcontext cuContext, NvDecoder *pDec, FFmpegDemuxer *pDemuxer, ...) {
    // 每一路轉碼工作: 一個decode thread + 一個encode thread 成對運作(透過共用緩衝區+索引iEnc/iDec交換資料)
    thread = NvThread(std::thread(EncProc, pEnc.get(), apFrameBuffer, nFrameBuffer, pDec->GetDeviceFramePitch(), &iEnc, &iDec, ...));
}
// main(): 為每一路輸入各自建立 NvDecoder + 呼叫 TransProc,統計總轉碼FPS(架構與AppDecPerf/AppEncPerf一致)
```
與 [[VideoCodecSDK1216-AppDecode-01-核心解碼範例家族]] 的 AppDecPerf、[[VideoCodecSDK1216-AppEncode-01-CUDA核心編碼範例家族]] 的 AppEncPerf 構成同一組「效能基準測試三部曲」，差別在於本範例測的是完整的「解碼+編碼」轉碼管線總吞吐量，而非單獨的解碼或編碼效能。架構上更進一步：每一路轉碼工作本身又拆成「解碼執行緒」與「編碼執行緒」一組 pair（而非單一執行緒做完整個轉碼流程），讓解碼與編碼兩個硬體引擎（NVDEC 與 NVENC 在同一張 GPU 上是實體獨立的硬體單元）能真正並行運作，是測試一張 GPU 在滿載轉碼情境下總共能支撐多少路即時轉碼的標準工具。

## 跨範例共通觀察

- 三篇範例共同確立的核心轉碼模式：`NvDecoder::GetFrame()` 取得解碼輸出 → `NvEncoderCuda::CopyToDeviceFrame()` 拷貝進編碼器輸入緩衝區（必要時經過 `Resize.cu`/`BitDepth.cu` 做解析度/位元深度轉換）→ `EncodeFrame()` 送入編碼——這整條路徑資料全程留在 GPU 顯示記憶體內，是 Video Codec SDK「零拷貝轉碼」設計理念的具體實現，也呼應使用者 [[hw-decode-pipeline]] 專案「解碼輸出留在GPU顯示記憶體內以供後續處理」的一貫設計原則。
- NVDEC 與 NVENC 是同一張 GPU 上實體獨立的硬體加速單元（不佔用 CUDA 核心算力），這正是 AppTransPerf 能把解碼/編碼拆成獨立執行緒並行運作、而不互相搶占計算資源的硬體基礎。

## 相關筆記

- [[VideoCodecSDK1216-AppDecode-01-核心解碼範例家族]]（NvDecoder 解碼端基礎，本家族所有範例的前半段）
- [[VideoCodecSDK1216-AppEncode-01-CUDA核心編碼範例家族]]（NvEncoderCuda 編碼端基礎，本家族所有範例的後半段；AppEncDec 與本家族在「跨執行緒/跨行程串流」vs.「單一行程內轉碼」的設計重點對照）
- [[NvCodecUtils_其餘工具檔案]]（`BitDepth.cu` 位元深度轉換、`Resize.cu` 影格縮放，皆為本家族範例實際呼叫的核心工具）
- [[nvEncodeAPI_h標頭檔解析]]（NV12 等緩衝區格式在解碼/編碼端共通設計，是零拷貝轉碼得以成立的格式相容性基礎）
- [[hw-decode-pipeline]]（使用者跨 dGPU/iGPU 硬體解碼 pipeline 專案，1:N 轉碼模式若未來擴展多解析度輸出可直接參考 AppTransOneToN）

---

## Video Codec SDK 12.0.16 Samples 整理完成總結

本次任務（Task #55）整合了 `/mnt/storage_1/Video_Codec_SDK_12.0.16` 的全部 Samples 內容，與既有 `processor_architecture/GPU/nvidia/codec/` 目錄下已整理完成的底層標頭檔筆記（cuviddec.h、nvcuvid.h）與核心解碼類別筆記（NvDecoder類別解析、NvCodecUtils）合併為一套完整覆蓋：解碼端（AppDecode 9篇，拆為2篇範例家族筆記）、編碼端（AppEncode 11篇，拆為2篇範例家族筆記）、轉碼（AppTranscode 3篇，合併為本篇）、核心類別（新增 NvEncoder類別解析）、底層標頭檔（新增 nvEncodeAPI_h標頭檔解析）、以及補充工具檔案（新增 NvCodecUtils_其餘工具檔案），共新增 8 篇筆記，與既有 7 篇筆記（含 cuvid_struct/ 子目錄 4 篇結構體筆記）共同構成 `codec/` 目錄下完整的 Video Codec SDK 參考體系，不再有分散或重複的疑慮。
