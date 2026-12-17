---
title: Jetson Multimedia API 範例解析 - 02~04（解碼/編碼+CUDA/TensorRT整合家族）
source: jetson_multimedia_api/samples/02_video_dec_cuda,03_video_cuda_enc,04_video_dec_trt/
author: NVIDIA
published:
created: 2026-12-11
description: 解碼/編碼後端與CUDA的零拷貝EGLImage互通模式(02,03)，以及多路解碼結果直接餵入TensorRT推論引擎的完整pipeline(04)
categorization: embedded/Jetson/Sample_code/jetson_multimedia_api
tags:
  - jetson
  - cuda
  - tensorrt
  - eglimage
  - video-decode
  - video-encode
  - sample-code
---

# 02_video_dec_cuda / 03_video_cuda_enc / 04_video_dec_trt——CUDA 與 TensorRT 整合家族

> 這三個範例共同示範 Jetson 上「硬體解碼/編碼 ↔ CUDA/TensorRT」之間**零拷貝互通**的標準做法：解碼或編碼用的 buffer 本質上是 dma-buf（以檔案描述符 `fd` 表示），要讓 CUDA kernel 直接操作同一塊實體記憶體，必須先把 dma-buf 包裝成 `EGLImage`，再用 CUDA 的 EGL 互通 API 映射成 CUDA 可讀寫的位址——全程不經過 CPU 記憶體拷貝。

## 一、零拷貝 EGLImage ↔ CUDA 互通模式（02, 03 共用）

```cpp
NvBufSurface *nvbuf_surf = NULL;
NvBufSurfaceFromFd(dma_buf_fd, (void**)(&nvbuf_surf));     // 1. dma-buf fd → NvBufSurface 結構(描述記憶體佈局)
NvBufSurfaceMapEglImage(nvbuf_surf, 0);                     // 2. 映射成EGLImage(plane index 0)
EGLImageKHR egl_image = nvbuf_surf->surfaceList[0].mappedAddr.eglImage;

HandleEGLImage(&egl_image);   // 3. 交給CUDA處理(內部呼叫cuGraphicsEGLRegisterImage+cuGraphicsResourceGetMappedEglFrame映射成CUDA可用位址,執行CUDA kernel)

NvBufSurfaceUnMapEglImage(nvbuf_surf, 0);                   // 4. 處理完畢後解除映射
```
這四步是 Jetson Multimedia API 中所有「硬解碼/硬編碼 buffer 要給 CUDA 處理」場景的固定模式，`HandleEGLImage()` 定義在 `common/classes/NvCudaProc.h`（跨多個範例共用的工具函式）。

- **02_video_dec_cuda**：解碼完成的畫面（capture plane 輸出）先映射成 EGLImage，呼叫 CUDA kernel 在畫面左上角繪製 32×32 黑色方塊（範例用的簡單示範），再視設定疊加 OSD 文字（`nvosd_put_text`）。展示「硬體解碼 → CUDA 後處理 → 顯示/輸出」的典型鏈路。
- **03_video_cuda_enc**：方向相反——在送進編碼器之前，先用 CUDA 在原始畫面（output plane 的輸入 buffer）上繪製相同的黑色方塊。額外多了 `NvBufSurfaceSyncForDevice()` 呼叫：因為 `read_video_frame()` 是 CPU 透過記憶體映射寫入畫面資料，寫入後必須呼叫此函式確保 GPU 端的 cache 一致性（CPU 寫入的資料對 GPU 可見），是 unified/zero-copy 記憶體模型中容易被忽略但關鍵的同步步驟。

## 二、04_video_dec_trt——多路解碼直接餵入 TensorRT 批次推論

這是規模最大的整合範例：同時啟動多路（`MAX_CHANNEL`）獨立解碼執行緒，各自解碼完成後**不落地到檔案**，而是將 dma-buf fd 直接放入共用佇列，由單一 `trtThread` 執行緒批次取出、轉換、送進 TensorRT 引擎推論。

### 資料流
```cpp
// 各解碼執行緒: 解碼完成的dma_buf_fd放入 dec_output_filled_queue (生產者)
// trtThread: extractdmabuf() 從每一路的 filled_queue 取出一個fd (消費者,組成一個batch)

CUeglFrame eglFrame = dec_ctx->dma_egl_map.find(dma_buf_fd)->second;   // 查表取得已預先建立好的EGL映射(避免每幀重新建立映射的開銷)
convertEglFrameIntToFloat(&eglFrame, netWidth, netHeight, COLOR_FORMAT_BGR/RGB,
                           cuda_buf + batch_offset, offsets, scales, pStream_conversion);
// CUDA kernel: 同時完成 (1)色彩格式轉換 (2)resize到模型輸入尺寸 (3)整數轉float (4)減去mean/scale正規化
// 四步合一,避免多次記憶體讀寫

ctx->trt_ctx->doInference(rectList_queue);   // 整個batch一次送進TensorRT引擎推論,輸出各類別的偵測框佇列
```

### 架構重點
- **`dma_egl_map`**：每路解碼執行緒維護一個 `dma_buf_fd → CUeglFrame` 的對照表，因為同一批 capture plane buffer 會被反覆循環使用（decoder 的 buffer pool 有限），**只需在第一次使用時建立映射，之後重複使用同一個 fd 時直接查表**，避免每一幀都重新呼叫 `cuGraphicsEGLRegisterImage`（這是較昂貴的操作）。
- **批次維度（batch dimension）**：`batch_offset = i * netWidth * netHeight * channel` 將每一路的轉換結果寫入同一塊 CUDA buffer 的不同偏移位置，组成 TensorRT 引擎預期的 `[batch, C, H, W]` 輸入張量，單次 `doInference()` 呼叫同時處理所有路。
- **生產者-消費者解耦**：解碼（I/O bound，受限於串流來源速度）與推論（GPU compute bound）各自獨立執行緒運作，透過 `pthread_cond_wait`/`pthread_cond_broadcast` 的 queue 同步，彼此速度不一致時不會互相阻塞拖累——這與使用者自己 [[multi-stream-inference]] 筆記中規劃的「multiprocessing 分多路、用 Queue 整合回主程序」設計思路相通，差別在於本範例全部跑在同一行程內用執行緒而非跨行程的 multiprocessing，且本範例的「整合」發生在 GPU 記憶體（zero-copy），而非主程序內的 Python 物件傳遞。
- **TRT_Context 類別**（`trt_inference.h`，位於 `common/` 或範例自己的子目錄）封裝了 TensorRT 引擎的建立、`getBuffer()`/`getNetWidth()`/`getNetHeight()`/`getChannel()` 等輸入張量屬性查詢、以及 `doInference()` 批次推論介面——是連接 Jetson Multimedia API 解碼輸出與 TensorRT 推論輸入的黏著層。

## 相關筆記

- [[NvVideoDecoder]]、[[NvVideoEncoder]]（底層解碼/編碼類別）
- [[NvBuffer類別解析]]（dma-buf/NvBuffer 記憶體管理的基礎）
- [[00_video_decode]]、[[01_video_encode]]（不含CUDA互通的基礎版本，可對照理解加入CUDA後多出的映射步驟）
- [[multi-stream-inference]]（使用者自己的多路推論架構構想，可與本範例的多路解碼+批次推論設計對照）
- [[project-556-ai-alert]]（使用者的YOLOv8多路推論告警專案，屬於同類應用場景）
