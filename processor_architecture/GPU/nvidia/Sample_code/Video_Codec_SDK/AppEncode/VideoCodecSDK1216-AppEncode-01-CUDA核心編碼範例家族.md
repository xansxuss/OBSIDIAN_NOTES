---
title: Video Codec SDK 12.0.16 範例解析 - AppEncode CUDA核心編碼範例家族（AppEncCuda + AppEncPerf + AppEncQual + AppEncME + AppEncLowLatency + AppEncDec）
source: Video_Codec_SDK_12.0.16/Samples/AppEncode/{AppEncCuda,AppEncPerf,AppEncQual,AppEncME,AppEncLowLatency,AppEncDec}/
author: NVIDIA
published:
created: 2026-12-11
description: NvEncoderCuda基礎編碼應用6篇範例，涵蓋基本編碼/輸出留顯存/多路效能測試/PSNR品質量測/運動估計專用模式/低延遲與動態解析度變更/編解合一HDR串流
categorization: processor_architecture/GPU/nvidia/Sample_code/Video_Codec_SDK
tags:
  - NVIDIA
  - VideoCodecSDK
  - NVENC
  - NvEncoderCuda
  - HardwareEncode
  - sample-code
---

# AppEncode CUDA核心編碼範例家族（AppEncCuda + AppEncPerf + AppEncQual + AppEncME + AppEncLowLatency + AppEncDec）

> 這 6 個範例全部建構在 [[NvEncoder類別解析]] 介紹的 `NvEncoderCuda` 子類別之上，輸入都來自 CUDA device memory（不涉及 D3D/GL/Vulkan 圖形 API 互通，那些另見 [[VideoCodecSDK1216-AppEncode-02-顯示互通與Vulkan運動估計範例家族]]）。

## 一、AppEncCuda——基本編碼範例 + 輸出留顯存變體

```cpp
std::unique_ptr<NvEncoderCuda> pEnc(new NvEncoderCuda(cuContext, nWidth, nHeight, eFormat));
pEnc->CreateDefaultEncoderParams(&initializeParams, codecGUID, presetGUID, tuningInfo);
pEnc->CreateEncoder(&initializeParams);
while (讀入一張未壓縮影格) {
    const NvEncInputFrame* encoderInputFrame = pEnc->GetNextInputFrame();
    NvEncoderCuda::CopyToDeviceFrame(..., encoderInputFrame->inputPtr, ...);   // 把CPU讀入的影格資料拷貝進輸入緩衝區
    pEnc->EncodeFrame(vPacket);
    fpOut.write(...vPacket...);
}
pEnc->EndEncode(vPacket);
```
這是整個 AppEncode 家族的基礎範例，示範最單純的「讀入未壓縮 YUV 檔案 → 逐張編碼 → 寫出壓縮碼流」流程。檔案內另外提供 `EncodeCudaOpInVidMem()` 變體，改用 [[NvEncoder類別解析]] 提到的 `NvEncoderOutputInVidMemCuda`（輸出留在顯示記憶體）：搭配 `NvCUStream`（自訂 CUDA stream 封裝）與 `CRC`（呼叫 `crc.cu` 的 GPU 端 CRC 校驗工具，見 [[NvCodecUtils_其餘工具檔案]]）額外驗證留在顯存中的輸出資料完整性，以及 `DumpVidMemOutput` 負責把顯存中的輸出資料另行搬運寫檔，整體示範「編碼輸出全程不經過 CPU」這條路徑的完整配套工具鏈。

## 二、AppEncPerf——多路平行編碼效能基準測試

```cpp
std::vector<NvThread> vThread;
for (每一路): vThread.push_back(NvThread(std::thread(EncProc, ...)));
// 彙總各執行緒編碼的影格數與耗時,計算總FPS
```
架構與 [[VideoCodecSDK1216-AppDecode-01-核心解碼範例家族]] 介紹的 AppDecPerf 完全對稱，只是量測對象從解碼換成編碼：多執行緒各自建立獨立的 `NvEncoderCuda` session 平行編碼，驗證 NVENC 硬體編碼引擎在多路並行下的總吞吐量，是評估系統能同時支撐多少路即時編碼（例如多路攝影機即時轉檔上雲）的標準工具。

## 三、AppEncQual——PSNR 客觀畫質量測

```cpp
// PSNR.h:
template <typename T>
void SumSquareErrorFor420Planar(T *p0, T *p1, int nWidth, int nHeight, int64_t *py, int64_t *pu, int64_t *pv, int shift) {
    // 逐像素計算原始影格與(解碼回來的)重建影格之間的平方誤差,YUV三個分量分別累加
}
// AppEncQual.cpp main流程: 編碼 → 立即解碼回去(NvDecoder) → 與原始輸入逐影格比較 → 計算PSNR
std::cout << "PSNR y:" << psnr(eySum, (int64_t)nWidth * nHeight * iEnc, MAX) ...
```
程式註解明確說明這是「編碼後立即解碼，計算與原始輸入之間 PSNR（Peak Signal-to-Noise Ratio，峰值信噪比）」的畫質客觀評估工具——這是在調整 NVENC 編碼參數（例如比較不同 preset/碼率）時，用來量化「畫質是否因為壓縮而劣化、劣化多少」的標準做法，比肉眼主觀判斷更適合用於自動化迴歸測試或參數調校腳本。

## 四、AppEncME——運動估計專用模式（ME-only Mode）

```cpp
std::vector<uint8_t> mvData;
pEnc->RunMotionEstimation(mvData);   // 呼叫NvEncoder基底類別的ME專用介面(見NvEncoder類別解析)
NV_ENC_H264_MV_DATA *outputMV = (NV_ENC_H264_MV_DATA *)mvData.data();    // H.264格式的運動向量輸出
NV_ENC_HEVC_MV_DATA *outputMV = (NV_ENC_HEVC_MV_DATA *)mvData.data();   // HEVC格式的運動向量輸出
```
本範例展示 [[NvEncoder類別解析]] 提到的「把 NVENC 硬體當成通用運動估計加速器」這個進階用法：輸入兩張影格（當前影格+參考影格），輸出 NVENC 硬體內部計算出的運動向量資料（依編解碼器格式解讀為 `NV_ENC_H264_MV_DATA` 或 `NV_ENC_HEVC_MV_DATA` 結構），完全不產生壓縮碼流——這對需要高速運動向量資訊、但不需要完整編碼壓縮的應用（例如視訊穩定化、動態偵測、光流估算前處理）有直接價值，且運算全部由硬體加速引擎完成，不佔用 CUDA 核心算力。

## 五、AppEncLowLatency——低延遲編碼 + 動態解析度變更（DRC）

```cpp
// EncodeLowLatency(): 設定NV_ENC_TUNING_INFO_LOW_LATENCY 或 ULTRA_LOW_LATENCY,搭配無限GOP長度(每幀都當P frame,除非強制IDR)
// EncodeLowLatencyDRC(): 額外示範 Dynamic Resolution Change ——編碼過程中動態改變輸入解析度而不中斷串流
encodeConfig.gopLength = NVENC_INFINITE_GOPLENGTH;
encodeConfig.frameIntervalP = 1;
if (pEncodeCLIOptions->IsCodecH264()) encodeConfig.encodeCodecConfig.h264Config.idrPeriod = NVENC_INFINITE_GOPLENGTH;
```
延續 [[VideoCodecSDK1216-AppDecode-01-核心解碼範例家族]] 介紹的 AppDecLowLatency 低延遲解碼概念，本範例是編碼端的對應版本：`NV_ENC_TUNING_INFO_LOW_LATENCY`/`ULTRA_LOW_LATENCY` 調校編碼器內部的緩衝策略以最小化延遲；`EncodeLowLatencyDRC` 進一步示範搭配 [[NvEncoder類別解析]] 提到的 `Reconfigure()` API，在編碼串流進行中動態改變輸入解析度（例如網路視訊會議因頻寬下降而即時降解析度）而不需要中斷重建整個編碼器 session——這正是即時互動應用（視訊會議、雲端遊戲串流）同時需要「低延遲」與「動態調整碼率/解析度」兩個特性的具體範例結合。

## 六、AppEncDec——編碼+解碼雙執行緒串流（含 HDR 支援）

```cpp
// 程式註解: "This sample application illustrates the encoding and streaming of a video
//            with one thread while another thread receives and decodes the video.
//            HDR video streaming is also demonstrated in this application."
void EncodeProc(...) {
    NvEncoderCuda enc(cuContext, nWidth, nHeight, eFormat, 3, false, false, false);
    NvEncoderCuda::CopyToDeviceFrame(...);
    // 編碼執行緒: 讀取本機YUV檔案 → 編碼 → 透過某種IPC/串流管道送出
}
// 另一執行緒: NvDecoder dec(cuContext, ..., FFmpeg2NvCodecId(demuxer.GetVideoCodec()), true);
//            負責接收並解碼剛才送出的串流,驗證端到端(編碼端→解碼端)管線正確性
```
雖然放在 `AppEncode/` 目錄下，本範例實質上是一個「編碼端執行緒 + 解碼端執行緒」各自獨立運作、模擬真實串流場景（一台機器編碼送出、另一台/另一執行緒接收解碼）的完整範例，額外示範了 HDR（高動態範圍）視訊串流的處理——與放在 `AppTranscode/` 目錄、強調「單一行程內解碼完立即重新編碼」的轉碼範例（見 [[VideoCodecSDK1216-AppTranscode-01-AllSamples]]）在設計重點上有所區隔：本範例重點在「編碼與解碼兩端解耦、各自獨立執行緒」的串流管線模式，而非轉碼本身的效能。

## 跨範例共通觀察

- AppEncCuda 的 `EncodeCudaOpInVidMem()` 變體與 [[NvEncoder類別解析]] 介紹的 `NvEncoderOutputInVidMemCuda` 子類別直接對應，是「輸出留存顯存」特性在實際範例中唯一完整示範的地方。
- AppEncPerf（多路效能測試）與 [[VideoCodecSDK1216-AppDecode-01-核心解碼範例家族]] 的 AppDecPerf 構成編碼/解碼兩端對稱的效能評估工具組。
- AppEncME 的運動估計專用模式是 NVENC 硬體功能中較少被提及、但對電腦視覺應用（而非單純視訊壓縮）有獨特價值的進階特性。

## 相關筆記

- [[NvEncoder類別解析]]（本家族所有範例共同依賴的核心編碼器類別，含 Reconfigure/ME-only/輸出留存顯存等進階特性）
- [[nvEncodeAPI_h標頭檔解析]]（`NV_ENC_TUNING_INFO`、GOP/碼率控制等參數的底層定義）
- [[NvCodecUtils_其餘工具檔案]]（`NvEncoderCLIOptions.h` 命令列參數解析、`crc.cu` GPU端CRC校驗工具）
- [[VideoCodecSDK1216-AppDecode-01-核心解碼範例家族]]（AppDecPerf/AppDecLowLatency 是本篇 AppEncPerf/AppEncLowLatency 的解碼端對應範例）
- [[VideoCodecSDK1216-AppEncode-02-顯示互通與Vulkan運動估計範例家族]]（AppEncode 分類中涉及圖形 API 顯示互通與 Vulkan 的另外 5 篇範例）
- [[VideoCodecSDK1216-AppTranscode-01-AllSamples]]（單一行程內解碼即編碼的轉碼範例，與 AppEncDec 的雙執行緒串流模式互為對照）
