---
title: Video Codec SDK 12.0.16 範例解析 - AppDecode 核心解碼範例家族（AppDec + AppDecMem + AppDecMultiFiles + AppDecMultiInput + AppDecLowLatency + AppDecPerf）
source: Video_Codec_SDK_12.0.16/Samples/AppDecode/{AppDec,AppDecMem,AppDecMultiFiles,AppDecMultiInput,AppDecLowLatency,AppDecPerf}/
author: NVIDIA
published:
created: 2026-12-11
description: NvDecoder基礎解碼應用6篇範例，涵蓋基本解碼/記憶體輸入/多檔序列解碼與Reconfigure API/多路並行解碼/低延遲模式/效能測試
categorization: processor_architecture/GPU/nvidia/Sample_code/Video_Codec_SDK
tags:
  - NVIDIA
  - VideoCodecSDK
  - NVDEC
  - NvDecoder
  - HardwareDecode
  - sample-code
---

# AppDecode 核心解碼範例家族（AppDec + AppDecMem + AppDecMultiFiles + AppDecMultiInput + AppDecLowLatency + AppDecPerf）

> 這 6 個範例都是建構在 [[NvDecoder類別解析]]（`NvCodec/NvDecoder/NvDecoder.h/.cpp`）這個核心解碼器類別之上，彼此差異僅在輸入來源、輸出去向、執行緒模型或延遲設定——不涉及任何圖形 API 顯示（顯示相關的 3 個範例另見 [[VideoCodecSDK1216-AppDecode-02-顯示與影像格式輸出範例家族]]）。先理解這一組「最純粹」的解碼流程，能作為後續所有變體的基礎。

## 一、AppDec——最基本的「解碼並存檔」範例

```cpp
FFmpegDemuxer demuxer(szInFilePath);
NvDecoder dec(cuContext, false, FFmpeg2NvCodecId(demuxer.GetVideoCodec()), false, false, &cropRect, &resizeDim, bExtractUserSEIMessage);
while (demuxer.Demux(&pVideo, &nVideoBytes)) {
    nFrameReturned = dec.Decode(pVideo, nVideoBytes);
    for (int i = 0; i < nFrameReturned; i++) {
        uint8_t *pFrame = dec.GetFrame();
        if (bOutPlanar) ConvertSemiplanarToPlanar(pFrame, dec.GetWidth(), dec.GetHeight(), dec.GetBitDepth());
        fpOut.write(...);
    }
}
```
這是整個 Video Codec SDK 解碼範例家族的「教科書範例」：用 `FFmpegDemuxer`（對照 [[research/FFmpeg學習路徑]]）從容器檔案解多工出壓縮的影像封包，餵給 `NvDecoder::Decode()`，再用 `GetFrame()` 逐張取出解碼完成的 NV12（或 P016，10-bit）影格寫入輸出檔；支援 `-crop`（裁切）、`-resize`（縮放，由硬體解碼器直接完成，省去額外的 GPU 縮放步驟）、`-oppoint`（operating point，用於可分層編碼串流如 SVC）等命令列選項。`bOutPlanar` 旗標決定輸出格式是 NVDEC 原生的半平面（UV 交錯）格式，還是透過 `ConvertSemiplanarToPlanar` 轉成一般播放器慣用的平面格式。

## 二、AppDecMem——從記憶體緩衝區解碼（不從檔案直接解多工）

```cpp
class FileDataProvider : public FFmpegDemuxer::DataProvider {
    // 實作 FFmpegDemuxer 要求的資料提供者介面：先把整個輸入檔讀進緩衝區，
    // 再透過自訂 AVIOContext 讓 FFmpeg demuxer 從記憶體讀取，而非直接開檔
};
```
本範例示範一個實務上常見的情境：輸入串流並非來自本機檔案，而是來自記憶體中的資料（例如網路串流接收緩衝區、或其他模組已讀入記憶體的資料）。做法是繼承 `FFmpegDemuxer::DataProvider` 介面並自行實作讀取邏輯，讓 `FFmpegDemuxer` 內部透過 FFmpeg 的自訂 `AVIOContext` 機制從記憶體而非檔案系統讀取——其餘解碼流程與 AppDec 完全相同。

## 三、AppDecMultiFiles——依序解碼多個檔案 + Reconfigure API

```cpp
typedef struct { char inFile[256]; char outFile[256]; Dim resizeDim; Rect cropRect; bool outplanar; } FILEINFO;

if (useReconfigure) {
    if (dec == nullptr) dec = new NvDecoder(cuContext, false, codecId, false, false, &cropRect, &resizeDim, ...);
    else dec->setReconfigParams(&fileData.cropRect, &fileData.resizeDim);   // 重用既有解碼器,只重設裁切/縮放參數
} else {
    dec = new NvDecoder(...);   // 每個檔案都重新建立一個全新的解碼器 session
}
```
本範例的重點在於比較兩種處理「連續解碼一系列不同檔案」的策略：**重新建立解碼器**（每個檔案呼叫一次 `new NvDecoder`，簡單但每次都要重新走過 session 建立/銷毀的開銷）vs. **Reconfigure API**（`setReconfigParams()`，重用同一個已建立好的解碼器 session，只更新裁切/縮放參數，前提是後續檔案的編碼格式、解析度上限等條件相容）——並實際計時展示兩者在解碼器建立/銷毀上的時間差異，這對需要連續處理大量短片段（例如縮圖產生服務）的應用有直接的效能意義。

## 四、AppDecMultiInput——多路平行解碼 + GPU端合成特效

```cpp
std::vector<NvThread> vThreads;
for (每一路輸入) {
    vThreads.push_back(NvThread(std::thread(DecProc, vDecoders[i].get(), szInFilePath, nWidth, nHeight, aapFrameBuffer[i], ...)));
}
// Image.cu: __global__ void Ripple(uint8_t *pImage, int nWidth, int nHeight, int xCenter, int yCenter, int iTime)
//   在解碼輸出的影格緩衝區上疊加一個以CUDA kernel即時運算的水波紋特效,展示解碼輸出可直接餵給自訂CUDA kernel做後處理
```
本範例展示 NvDecoder 的**多執行緒多路並行解碼**模式——每一路輸入各自用獨立的 `std::thread` 執行解碼迴圈，這是實作多路影像推論系統（可對照使用者 `/areas/multi-stream-inference.md` 的多路影像推論架構）時解碼端的基本骨架。`Image.cu` 額外展示解碼輸出的 GPU 緩衝區（NV12）可以直接交給一個自訂 CUDA kernel（本例是示範性質的水波紋視覺特效）做後處理，而不需要先複製回 CPU——這正是整個 Video Codec SDK 設計哲學「解碼輸出留在 GPU 顯示記憶體內以供後續 CUDA 處理」的具體示範。

## 五、AppDecLowLatency——低延遲解碼模式

```cpp
// 建構子中設定 bLowLatency=true
NvDecoder dec(cuContext, false, codecId, /*bLowLatency=*/true, ...);
nFrameReturned = dec.Decode(pVideo, nVideoBytes, CUVID_PKT_ENDOFPICTURE, n++);
```
程式註解明確警告：「請不要在非低延遲需求的場合使用這個旗標，因為它會犧牲 NVDEC 硬體 100% 使用率的機會」——`bLowLatency=true` 會關閉解碼器內部為了吞吐量最大化而做的封包緩衝/重排序最佳化，讓每個輸入封包都盡快產生對應輸出影格，而不是累積一批後才批次處理；`CUVID_PKT_ENDOFPICTURE` 旗標進一步明確告知解碼器「這個封包就是一張完整圖片的結尾」，避免解碼器自己猜測畫面邊界造成的額外延遲。這對即時視訊會議、遠端桌面等要求「輸入到顯示」最短延遲的應用至關重要，而對批次轉檔等吞吐量優先的應用則應避免使用。

## 六、AppDecPerf——多路解碼效能基準測試

```cpp
void DecProc(NvDecoder *pDec, FFmpegDemuxer *demuxer, int *pnFrame, std::exception_ptr &ex) { /* 每路一個執行緒的解碼迴圈 */ }
// main(): 為每一路輸入各自建立一個 NvDecoder + 一條 thread 執行 DecProc
// 所有執行緒解碼完成後: totalFPS += vnFrame[i] / decodeDuration;  (System FPS = 各路FPS相加)
std::cout << "Total Frames Decoded=" << nTotal << " FPS = " << totalFPS << std::endl;
```
這是 Video Codec SDK 官方提供的解碼效能基準測試工具，架構上與 AppDecMultiInput 類似（多執行緒多路解碼），但量測重點是**總處理量**而非特效展示：每一路獨立計時，最終加總得到整個系統的總解碼 FPS。使用者先前已實際用這支工具在 RTX 4070 SUPER 與 RTX PRO 6000 Blackwell Max-Q 上測試過 1080p H.264 的解碼效能（詳見 [[video-codec-sdk-decode-bench]]：RTX 4070 SUPER 單執行緒 647.684 FPS；RTX PRO 6000 Blackwell Max-Q 在 thread=8 時達 9256.1 FPS、解碼使用率99%），驗證了「增加平行解碼路數可逼近硬體解碼引擎的滿載吞吐量」這個結論。

## 跨範例共通觀察

- 所有範例共用 `Samples/AppDecode/Common/AppDecUtils.h` 提供的命令列解析、輸入檔案格式自動偵測（透過副檔名或內容探測編碼格式）等輔助函式。
- `useReconfigure` 的 Reconfigure API（AppDecMultiFiles 示範）與 `bLowLatency` 旗標（AppDecLowLatency 示範）都是 `NvDecoder` 建構子/成員函式提供的進階控制選項，可對照 [[NvDecoder類別解析]] 原文的完整介面說明。
- 多執行緒多路解碼模式（AppDecMultiInput、AppDecPerf）是建構 [[multi-stream-inference]] 這類多路影像推論系統時，解碼前端最直接可參考的實作骨架。

## 相關筆記

- [[NvDecoder類別解析]]（本家族所有範例共同依賴的核心解碼器類別）
- [[NvCodecUtils]]（`YuvConverter`、`ConvertSemiplanarToPlanar` 等影格格式轉換輔助工具的實作細節）
- [[video-codec-sdk-decode-bench]]（使用者實際用 AppDecPerf 在不同 GPU 上的解碼效能測試記錄）
- [[multi-stream-inference]]（使用者的多路影像推論架構構想，與 AppDecMultiInput/AppDecPerf 的多執行緒多路解碼模式直接相關）
- [[VideoCodecSDK1216-AppDecode-02-顯示與影像格式輸出範例家族]]（AppDecode 分類中涉及圖形 API 顯示與色彩格式轉換輸出的另外 3 篇範例）
