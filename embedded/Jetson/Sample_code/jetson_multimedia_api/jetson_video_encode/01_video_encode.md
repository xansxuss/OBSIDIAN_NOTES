---
title: Jetson Multimedia API 範例解析 - 01_video_encode（完整V4L2 M2M編碼主程式）
source: jetson_multimedia_api/samples/01_video_encode/
author: NVIDIA
published:
created: 2026-12-11
description: 使用NvVideoEncoder完成完整V4L2 M2M編碼主程式，含DQ Thread Callback驅動模式、動態RPS/ROI/GDR進階特性、CRC驗證
categorization: embedded/Jetson/Sample_code/jetson_multimedia_api
tags:
  - jetson
  - NVENC
  - v4l2
  - video-encode
  - sample-code
---

# 01_video_encode——完整 V4L2 M2M 編碼主程式

> 編碼端對應 [[00_video_decode]]，是 [[NvVideoEncoder]] 類別最完整的應用範例。相較解碼範例以「等待解析度確定」為核心難題，編碼範例的核心難題在於「驅動大量可調的編碼參數組合」與「處理編碼完成後的非同步回報」。

## 一、主流程與格式設定順序

```cpp
ctx.enc->setCapturePlaneFormat(ctx.encoder_pixfmt, ctx.width, ctx.height, ...);   // 先設定capture plane(壓縮碼流輸出格式)
ctx.enc->setOutputPlaneFormat(ctx.raw_pixfmt, ctx.encode_width, ctx.encode_height); // 再設定output plane(原始YUV輸入格式)
```
這個順序嚴格遵守 [[NvVideoEncoder]] 標頭檔文件所要求的「先 capture 後 output」——與直覺（先設定輸入再設定輸出）相反，也與解碼器的慣例相反，是編碼範例程式碼閱讀時第一個要留意的細節。`reset_output_plane()` 函式顯示：若執行期間需要變更輸入解析度（例如串流來源切換），必須重新呼叫 `setOutputPlaneFormat`。

## 二、Blocking 模式：DQ Thread Callback 驅動（與解碼範例手動輪迴圈不同）

```cpp
ctx.enc->capture_plane.setDQThreadCallback(encoder_capture_plane_dq_callback);
ctx.enc->capture_plane.startDQThread(&ctx);   // 內部啟動一條執行緒,每當capture plane有buffer被dequeue就自動呼叫callback
```
這是本範例與 [[00_video_decode]] 在架構上最大的不同：解碼範例的 blocking 模式仍是「主執行緒呼叫 `dqBuffer()` 阻塞等待」的輪迴圈寫法；編碼範例的 blocking 模式則進一步封裝成**回呼（callback）驅動**模式——應用程式只需註冊 `encoder_capture_plane_dq_callback`，底層執行緒會在每次有編碼完成的畫面可取出時主動呼叫它，應用程式邏輯完全反應式（reactive），不需要自己維護輪詢迴圈。non-blocking 模式則仍與解碼範例相同，用 `encoder_pollthread_fcn()` + semaphore 手動協調。

### `encoder_capture_plane_dq_callback()` 的典型內容
```cpp
if (buffer->planes[0].bytesused == 0) { /* 收到0大小buffer,代表EOS,回傳false停止DQ thread */ }
if (ctx->pBitStreamCrc)
    CalculateCrc(ctx->pBitStreamCrc, buffer->planes[0].data, buffer->planes[0].bytesused);  // 逐畫面累計CRC,用於golden結果比對驗證
write_encoder_output_frame(ctx->out_file, buffer);   // 寫出編碼後的壓縮碼流
```
回傳值 `false` 代表「不要再繼續 DQ」，用於告知底層執行緒收到 EOS（End Of Stream）或發生錯誤時停止——這個回傳值語意是 callback 驅動模式下控制生命週期的關鍵機制。

## 三、輸入畫面佇列：`queue_initial_raw_buffers()`

```cpp
read_video_frame(ctx.in_file, *buffer);   // 從原始YUV檔案讀取一張畫面到output plane buffer
```
在串流開始前先把 output plane 的所有初始 buffer 填滿原始畫面並 enqueue，建立好初始的生產-消費管線後才真正 `STREAMON`，避免一開始就發生 buffer 不足的情況。

## 四、進階編碼特性（`context_t` 欄位對應，可與 [[NvVideoEncoder]] API 對照）

| 欄位/特性 | 說明 |
|---|---|
| `RPS_param`/`RPS_List` | Reference Picture Set 參數，用於手動控制參考畫面結構（如三層 SVC：`RPS_threeLayerSvc`，可分層丟棄以支援可調式畫質/頻寬） |
| `enableROI` | 啟用 Region of Interest，對照 [[NvVideoEncoder]] 的 `setROIParams()` |
| `enableLossless` | 無損編碼模式 |
| `use_gold_crc`/`CrcRec` | 將每畫面編碼結果的 CRC 與預先儲存的「黃金結果」比對，用於自動化回歸測試（確保編碼器輸出在不同韌體版本間保持 bit-exact 一致） |
| `insert_sps_pps_at_idr` | 對照 [[NvVideoEncoder]] 的 `setInsertSpsPpsAtIdrEnabled()` |
| `input_metadata`/`set_inputmetadata()` | 允許應用程式為每張輸入畫面附加中繼資料（如外部動作估計結果），影響編碼器內部決策 |
| GDR（Gradual Decoder Refresh）相關（`enableGDR`、`gdr_out_file`） | 漸進式刷新串流，不依賴完整 IDR 畫面即可讓解碼端逐步恢復正確畫面，常用於頻寬受限且不能容忍 IDR 畫面大小突波的即時串流場景 |

## 相關筆記

- [[NvVideoEncoder]]（本範例呼叫的核心編碼器類別完整介面，含與 [[NvVideoDecoder]] 的 plane 語意對照表）
- [[00_video_decode]]（解碼端對應範例，blocking模式手動輪迴圈 vs. 本篇callback驅動模式的架構對照）
- [[nvEncodeAPI_h標頭檔解析]]（x86 dGPU平台對應的NVENC C API，RPS/ROI/GDR等概念在兩邊API中的對應關係可互相參照理解）
