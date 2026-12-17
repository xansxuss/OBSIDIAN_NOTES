---
title: Jetson Multimedia API 範例解析 - 05~08（JPEG硬解編碼、格式轉換、DRM直接顯示家族）
source: jetson_multimedia_api/samples/05_jpeg_encode,06_jpeg_decode,07_video_convert,08_video_dec_drm/
author: NVIDIA
published:
created: 2026-12-11
description: NvJPEGEncoder/NvJPEGDecoder硬體JPEG編解碼(05,06)、NvBufSurf統一格式轉換API(07)、不透過X11直接用DRM/KMS顯示解碼結果(08)
categorization: embedded/Jetson/Sample_code/jetson_multimedia_api
tags:
  - jetson
  - jpeg
  - nvbufsurf
  - drm
  - video-decode
  - sample-code
---

# 05_jpeg_encode / 06_jpeg_decode / 07_video_convert / 08_video_dec_drm

> 四個範例共同主題：圍繞**非壓縮影像/壓縮影像之間的格式轉換**與**顯示路徑**，是解碼/編碼核心之外最常用的周邊處理能力。

## 一、05_jpeg_encode / 06_jpeg_decode——硬體 JPEG 編解碼

與 [[NvVideoDecoder]]/[[NvVideoEncoder]] 不同，JPEG 走獨立的 `NvJPEGEncoder`/`NvJPEGDecoder` 類別（非 V4L2 M2M 介面），且各自提供兩種記憶體路徑：

```cpp
// 編碼
jpegenc->setCropRect(crop_left, crop_top, crop_width, crop_height);   // 編碼前可先裁切
jpegenc->encodeFromBuffer(buffer, JCS_YCbCr, &out_buf, ...);   // 路徑A: 軟體buffer記憶體編碼,內部需做格式轉換,較慢
jpegenc->encodeFromFd(dst_dma_fd, JCS_YCbCr, &out_buf, ...);   // 路徑B: 硬體buffer(dma-buf fd)直接編碼,免去轉換,較快

// 解碼(對稱設計)
jpegdec->decodeToBuffer(&buffer, in_buffer, in_file_size);     // 路徑A: 解到軟體buffer
jpegdec->decodeToFd(fd, in_buffer, in_file_size, pixfmt, &width, &height);  // 路徑B: 解到硬體buffer(dma-buf),速度較快
```
**效能關鍵在於記憶體路徑的選擇**：`*FromFd`/`*ToFd` 系列直接操作 dma-buf（硬體緩衝區），避免了 `*FromBuffer`/`*ToBuffer` 系列需要的額外記憶體拷貝與格式轉換開銷，範例註解明確指出 `encodeFromFd()`/`decodeToFd()` 比對應的 Buffer 版本更快——這與 [[00_video_decode]]/[[01_video_encode]] 強調的「dma-buf 零拷貝」設計哲學一致，JPEG 編解碼器同樣提供了这个快速路徑。`scaled_encode` 選項可在編碼前先縮放畫面尺寸。

## 二、07_video_convert——NvBufSurf 統一格式轉換/縮放/翻轉 API

```cpp
NvBufSurf::NvCommonTransformParams transform_params;
transform_params.src_width/src_height = 輸入尺寸;   transform_params.dst_width/dst_height = 輸出尺寸;  // 縮放
transform_params.flag = NVBUFSURF_TRANSFORM_FILTER | NVBUFSURF_TRANSFORM_FLIP | NVBUFSURF_TRANSFORM_CROP_SRC;  // 旗標組合啟用對應功能
transform_params.flip = flip_method;           // 翻轉/旋轉方式(水平、垂直、90/180/270度等)
transform_params.filter = interpolation_method;  // 縮放時的插值演算法

NvBufSurf::NvTransform(&transform_params, in_dmabuf_fd, out_dmabuf_fd);        // 同步呼叫
NvBufSurf::NvTransformAsync(&transform_params, &syncobj, in_dmabuf_fd, out_dmabuf_fd);  // 非同步版本,搭配syncobj查詢完成狀態
```
`NvBufSurf::NvTransform`/`NvTransformAsync` 是 Jetson 上**格式轉換、縮放、裁切、翻轉/旋轉**的統一入口，底層由硬體的 VIC（Video Image Compositor）引擎加速完成，不佔用 CPU/GPU 運算資源。這個 API 在前面範例（如 [[02-04_decode_cuda_trt_family]] 筆記提到的解碼後處理）中也會用到，是 Jetson Multimedia API 中與 [[rk3588-rga-warpaffine]]（使用者在 RK3588 平台上用 RGA 硬體引擎做類似的縮放+平移+翻轉 letterbox 處理）屬於同一類「硬體影像後處理引擎」概念，可互相對照理解不同 SoC 廠商對這類常見影像前處理需求的硬體加速方案設計。

## 三、08_video_dec_drm——不透過 X11，直接用 DRM/KMS 顯示解碼結果

```cpp
ctx->drm_renderer = NvDrmRenderer::createDrmRenderer("renderer0", width, height, x, y, connector, crtc, drm_metadata, streamHDR);
ctx->drm_renderer->createDumbFB(image_w, image_h, ...);              // 建立DRM dumb framebuffer(用於疊加UI圖層)
ctx->drm_renderer->setPlane(plane_index, fb_id, ...);                 // 將解碼後的畫面或UI疊圖指定到特定硬體顯示平面(plane)
ctx->drm_renderer->getPlaneCount(); ctx->drm_renderer->getPlaneIndex(crtc, plane_index);  // 查詢/選擇可用的硬體overlay plane
```
相較 [[00_video_decode]] 使用的 `NvEglRenderer`（需要 X11/Wayland 視窗系統），`NvDrmRenderer` 直接透過 Linux DRM/KMS（Direct Rendering Manager / Kernel Mode Setting）子系統操作顯示硬體，**不需要啟動任何視窗系統**，適合無頭（headless）嵌入式顯示應用（如工業面板、數位看板）。範例額外展示了 HDR mastering display metadata 的傳遞路徑：

```cpp
dec->MasteringDisplayData(&v4l2_hdrmetadata);                          // 從NvVideoDecoder查詢解碼出的HDR metadata(見NvVideoDecoder筆記)
memcpy(&drm_metadata, &v4l2_hdrmetadata, sizeof(...));                  // 轉換成DRM子系統要求的struct格式
NvDrmRenderer::createDrmRenderer(..., drm_metadata, streamHDR);         // 建立renderer時一併告知顯示器HDR metadata,讓面板正確套用HDR色調映射
```
這條「解碼器解析出的 HDR metadata → DRM 顯示管線」路徑，補足了 [[NvVideoDecoder]] 筆記中提到的 `checkifMasteringDisplayDataPresent()`/`MasteringDisplayData()` API 實際應用場景。此外還展示了多重 DRM plane 的疊圖技巧：primary plane 顯示解碼後的影片畫面、overlay plane 顯示 UI（`ui_fb[3]`，用雙緩衝 `frame % 2 + 1` 避免畫面撕裂）。

## 相關筆記

- [[NvVideoDecoder]]、[[NvVideoEncoder]]（HDR metadata API 的定義處）
- [[NvEglRenderer與GPU記憶體渲染]]（EGL顯示路徑，與本篇DRM路徑互為替代方案）
- [[02-04_decode_cuda_trt_family]]（同樣用到 dma-buf/EGLImage 零拷貝概念）
- [[rk3588-rga-warpaffine]]（使用者在RK3588上用RGA硬體引擎實作類似NvBufSurf的縮放+平移+翻轉功能，可對照不同平台的硬體後處理引擎設計）
