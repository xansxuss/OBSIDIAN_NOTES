---
title: Jetson Multimedia API 範例解析 - 00_video_decode（完整V4L2 M2M解碼主程式）
source: jetson_multimedia_api/samples/00_video_decode/
author: NVIDIA
published:
created: 2026-12-11
description: 使用NvVideoDecoder完成完整V4L2 M2M解碼主程式，含動態解析度變更事件處理、EGL顯示、blocking/non-blocking兩種I/O模式、CSV參數解析
categorization: embedded/Jetson/Sample_code/jetson_multimedia_api
tags:
  - jetson
  - NVDEC
  - v4l2
  - video-decode
  - sample-code
---

# 00_video_decode——完整 V4L2 M2M 解碼主程式

> 這是 [[NvVideoDecoder]] 類別最完整的實際應用範例，涵蓋了 V4L2 M2M 解碼器從初始化、動態解析度偵測、到 EGL 顯示輸出的完整生命週期。`context_t` 結構體（`video_decode.h`）集中持有整個解碼流程所需的所有狀態——解碼器物件、EGL 渲染器、輸入/輸出檔案、各種旗標設定——是閱讀本範例時最適合先掌握的全域視角。

## 一、主流程骨架：`main()` → `decode_proc()`

```cpp
ret = ctx.dec->subscribeEvent(V4L2_EVENT_RESOLUTION_CHANGE, 0, 0);   // 訂閱解析度變更事件,解碼器偵測到串流實際解析度時會發出此事件
ret = ctx.dec->setOutputPlaneFormat(ctx.decoder_pixfmt, CHUNK_SIZE); // 設定輸出平面(壓縮資料輸入)的編碼格式與單一buffer大小
// 之後依 ctx.blocking_mode 選擇 decoder_proc_blocking() 或 decoder_proc_nonblocking()
```
由於壓縮串流的實際解析度往往要解析過 SPS（Sequence Parameter Set）之後才能確定，本範例不在一開始就設定 capture plane 格式，而是先訂閱 `V4L2_EVENT_RESOLUTION_CHANGE` 事件，等解碼器剖析出實際解析度後才動態設定——這是整個範例最核心的設計主軸。

## 二、動態解析度變更事件：`query_and_set_capture()`

```cpp
dec->capture_plane.getFormat(format);   // VIDIOC_G_FMT: 查詢解碼器判斷出的實際capture plane格式
dec->capture_plane.getCrop(crop);       // VIDIOC_G_CROP: 查詢實際顯示解析度(可能與編碼解析度不同,如H.264的對齊padding)
dec->getSAR(sar_width, sar_height);     // 查詢Sample Aspect Ratio,用於非正方形像素的播放校正

// 建立供後續格式轉換(NvBufSurf)用的PitchLinear輸出緩衝區
NvBufSurf::NvCommonAllocateParams params;
params.memType = NVBUF_MEM_SURFACE_ARRAY; params.colorFormat = NVBUF_COLOR_FORMAT_NV12; // 依out_pixfmt選擇
NvBufSurf::NvAllocate(&params, 1, &ctx->dst_dma_fd);

// 解析度確定後才真正建立EGL顯示視窗
delete ctx->renderer;   // 若是解析度變更觸發(而非首次),先刪除舊的renderer
ctx->renderer = NvEglRenderer::createEglRenderer("renderer0", window_width, window_height, ...);

dec->capture_plane.deinitPlane();          // 解除映射並以count=0呼叫REQBUFS,釋放舊的capture plane buffer
dec->setCapturePlaneFormat(format.fmt.pix_mp.pixelformat, ...);  // 更新格式(主要是更新類別內部狀態變數,實際不須再呼叫VIDIOC_S_FMT)
dec->getMinimumCapturePlaneBuffers(min_dec_capture_buffers);     // 查詢最少需要幾個capture buffer
dec->capture_plane.setupPlane(V4L2_MEMORY_MMAP, min_dec_capture_buffers + extra, ...);  // REQBUFS+QUERYBUF+EXPBUF
```
這個函式在首次收到 `V4L2_EVENT_RESOLUTION_CHANGE` 事件時呼叫一次，之後若串流中途解析度再變（例如 AV1 的 Super-resolution 或動態解析度切換特性，程式碼中特別註解處理這類情境），也會再次被呼叫——**先刪除舊的 EGL renderer 與舊的 capture plane buffer 配置，再依新格式重新建立**，是處理硬體解碼器「輸出格式在執行期才能確定、且可能中途改變」這個特性的標準模式。

## 三、Blocking 與 Non-blocking 兩種 I/O 模式

```cpp
if (ctx.blocking_mode) {
    // decoder_proc_blocking(): 直接呼叫 dqBuffer()/qBuffer() 阻塞式等待,搭配獨立的 dec_capture_loop 執行緒處理capture plane dequeue
} else {
    // decoder_proc_nonblocking(): 以 O_NONBLOCK 開啟裝置,搭配 decoder_pollthread_fcn() 呼叫 DevicePoll()
    //   輪詢執行緒偵測到可讀/可寫事件後,用 semaphore(pollthread_sema/decoderthread_sema) 通知主解碼執行緒繼續q/dq動作
}
```
兩種模式都要處理同一組狀態機，但同步機制不同：blocking 模式仰賴核心驅動本身的阻塞語意（呼叫端直接卡在 ioctl 呼叫上，直到有資料可讀/可寫），程式邏輯較單純；non-blocking 模式則需要應用程式自行用輪詢執行緒（poll thread）+ 號誌（semaphore）協調主執行緒與輪詢執行緒的執行時機，複雜度較高但能避免某一個 plane 阻塞住整個程式（適合需要同時處理多個 I/O 來源的場景）。`SetPollInterrupt()`/`ClearPollInterrupt()`（見 [[NvVideoDecoder]]）正是用來讓應用程式能從外部中斷卡在 non-blocking poll 的執行緒，避免程式結束時卡死。

## 四、Metadata 回報：`report_metadata()`

```cpp
report_metadata(context_t *ctx, v4l2_ctrl_videodec_outputbuf_metadata *metadata)
```
每一張解碼完成的畫面都可以透過 [[NvVideoDecoder]] 的 `getMetadata()`/`enableMetadataReporting()` 取得該畫面的中繼資料（畫面類型、HDR mastering display 資訊等），本函式負責把這些資訊格式化輸出，是除錯與驗證解碼器行為（例如確認 B-frame/P-frame 比例是否符合預期）的實用工具。

## 五、AV1 多視角（MVC）與特殊解析度變更處理

程式碼中針對 AV1 格式額外處理了「畫面內（inter-frame）解析度變更」與「Super-resolution」這類在逐畫面層級就可能改變輸出解析度的進階特性（相較 H.264/H.265 通常只在 IDR 邊界變更解析度），以及透過 `viewId`/`picture_width[MAX_VIEWID]`/`dst_dma_fd_mvc[MAX_VIEWID]` 等陣列支援 AV1 MVC（Multi-View Coding，3D 立體影像常用的雙視角編碼）——每個 view 各自維護獨立的輸出緩衝區與檔案輸出。

## 相關筆記

- [[NvVideoDecoder]]（本範例呼叫的核心解碼器類別完整介面）
- [[NvEglRenderer與GPU記憶體渲染]]（本範例用於顯示解碼結果的 EGL 渲染器）
- [[01_video_encode]]（編碼端對應範例，DQ callback 驅動模式與本篇 blocking/non-blocking 輪詢模式的設計對照）
