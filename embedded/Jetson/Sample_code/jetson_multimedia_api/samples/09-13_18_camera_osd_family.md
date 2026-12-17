---
title: Jetson Multimedia API 範例解析 - 09~13,18（libargus相機/V4L2相機/OSD疊圖家族）
source: jetson_multimedia_api/samples/09_argus_camera_jpeg,10_argus_camera_recording,11_video_osd,12_v4l2_camera_cuda,13_argus_multi_camera,18_v4l2_camera_cuda_rgb/
author: NVIDIA
published:
created: 2026-12-11
description: libargus相機擷取API(EGLStream/Buffer兩種consumer模式,09/10/13)、純V4L2 UVC相機擷取+CUDA後處理(12/18)、NvOSD疊圖繪製引擎(11)
categorization: embedded/Jetson/Sample_code/jetson_multimedia_api
tags:
  - jetson
  - libargus
  - v4l2
  - nvosd
  - camera
  - sample-code
---

# 09_argus_camera_jpeg / 10_argus_camera_recording / 11_video_osd / 12_v4l2_camera_cuda / 13_argus_multi_camera / 18_v4l2_camera_cuda_rgb

> 這一組範例涵蓋 Jetson 上**兩套完全不同的相機擷取介面**：NVIDIA 專屬的 **libargus**（針對 CSI 相機模組，支援 ISP 進階控制）與標準 **V4L2**（適用一般 UVC USB 相機）。再加上獨立的 OSD（On-Screen Display）疊圖引擎。

## 一、libargus 基礎架構（09, 10, 13 共用）

```cpp
UniqueObj<CameraProvider> cameraProvider = CameraProvider::create();
ICameraProvider *iCameraProvider = interface_cast<ICameraProvider>(cameraProvider);
iCameraProvider->getCameraDevices(&cameraDevices);                              // 列舉可用相機裝置(對應 /dev/video* 的CSI感測器)

UniqueObj<CaptureSession> captureSession(iCameraProvider->createCaptureSession(cameraDevices[SENSOR_ID]));
ICaptureSession *iCaptureSession = interface_cast<ICaptureSession>(captureSession);

UniqueObj<OutputStreamSettings> streamSettings(iCaptureSession->createOutputStreamSettings(STREAM_TYPE_EGL)); // 或 STREAM_TYPE_BUFFER
UniqueObj<OutputStream> stream(iCaptureSession->createOutputStream(streamSettings.get()));

UniqueObj<Request> request(iCaptureSession->createRequest());
IRequest *iRequest = interface_cast<IRequest>(request);
iRequest->enableOutputStream(stream.get());
iSourceSettings->setSensorMode(sensorMode);     // 指定感測器模式(解析度/幀率/位元深度組合)

iCaptureSession->capture(request);              // 單次拍攝, 或 iCaptureSession->repeat(request) 連續串流
```
**設計模式特色**：libargus 採用 `UniqueObj<T>` + `interface_cast<I>()` 的介面導向（interface-based）設計——每個物件本身是不透明的，必須透過 `interface_cast` 取得特定功能介面（`ICameraProvider`/`ICaptureSession`/`IRequest`/`ISourceSettings`…）才能呼叫對應方法，這與 [[NvVideoDecoder]]/[[NvVideoEncoder]] 直接繼承類別呼叫方法的風格完全不同，更接近 COM/Qt 的介面查詢慣例，是初次接觸 libargus 程式碼時最需要適應的地方。

## 二、兩種 Output Stream 類型：EGL vs. Buffer

- **`STREAM_TYPE_EGL`（09_argus_camera_jpeg）**：畫面透過 EGLStream 傳遞，消費端用 `FrameConsumer::create(stream)` 建立消費者，再以 `iFrameConsumer->acquireFrame()` 取得 `Frame` 物件。適合需要與 EGL/GL 渲染管線整合的場景；本範例取得畫面後交給 `NvJPEGEncoder`（見 [[05-08_jpeg_convert_drm_family]]）編碼成 JPEG 存檔。
- **`STREAM_TYPE_BUFFER`（10_argus_camera_recording）**：直接以 `IBufferOutputStream::acquireBuffer()`/`releaseBuffer()` 取得/歸還**原生 dma-buf**（`Argus::Buffer`），不經過 EGL。範例自訂 `DmaBuffer` 類別維護 `Argus::Buffer ↔ NvBuffer fd` 的雙向對照，取得的 dma-buf 直接 `qBuffer()` 送進 [[NvVideoEncoder]] 的 output plane 編碼成 H.264/H.265 影片——**這是 libargus 相機擷取與 V4L2 M2M 編碼器之間最直接的零拷貝橋接方式**，相機 ISP 輸出的畫面全程不經 CPU 拷貝就送進硬體編碼器。

## 三、13_argus_multi_camera——多感測器同時擷取

```cpp
class CaptureHolder : public Destructable { ... };   // 每個感測器各自一份CaptureSession + Stream + Request的封裝
captureHolders[i].get()->initialize(cameraDevices[i], iCameraProvider, renderer);  // 為每一路相機各自初始化
uint32_t frameId = iCaptureSession->capture(request);   // 各自獨立呼叫capture/repeat
```
每個實體相機感測器各自擁有獨立的 `CaptureSession`（libargus 的 session 與感測器是一對一關係，不能像 V4L2 M2M 解碼器那樣共用一個裝置處理多路），`CaptureHolder` 類別把「單一相機的完整生命週期」封裝起來，`main()` 只需對一個陣列的 `CaptureHolder` 做迴圈初始化/擷取/銷毀——這種「每路資源獨立封裝 + 陣列迴圈管理」的模式，與 [[02-04_decode_cuda_trt_family]] 筆記中 `04_video_dec_trt` 用陣列管理多路解碼 context 的設計思路相通，都是處理「同性質資源多路並行」的典型寫法。

## 四、12_v4l2_camera_cuda / 18_v4l2_camera_cuda_rgb——標準 V4L2 UVC 相機 + CUDA 後處理

```cpp
ioctl(ctx->cam_fd, VIDIOC_S_FMT, &fmt);           // 標準單平面V4L2 ioctl(非M2M雙plane),直接對USB相機裝置節點操作
ioctl(ctx->cam_fd, VIDIOC_REQBUFS, &rb);  mmap(...);  ioctl(ctx->cam_fd, VIDIOC_QBUF, &buf);
ioctl(ctx->cam_fd, VIDIOC_STREAMON, &type);

cuda_postprocess(ctx, fd) {
    NvBufSurfaceFromFd(fd, &pSurf);               // 與02/03範例相同的EGLImage映射模式,對映出的USB相機畫面做CUDA處理
    ...
}
```
與前述 CSI 相機（libargus）不同，USB UVC 相機走**標準單平面 V4L2 介面**（不是 M2M 雙 plane 架構），程式碼風格更接近傳統 Linux V4L2 擷取程式（`VIDIOC_REQBUFS`+`mmap`+`VIDIOC_QBUF`/`VIDIOC_DQBUF`+`VIDIOC_STREAMON`）。擷取到的畫面同樣可以透過 `NvBufSurfaceFromFd`+EGLImage 模式交給 CUDA 處理（繪製黑色方塊示範），與 [[02-04_decode_cuda_trt_family]] 中介紹的零拷貝互通手法完全一致。`18_v4l2_camera_cuda_rgb` 是本範例的變形版本，差異在於輸出色彩格式轉為 RGB（而非 YUV），用於需要 RGB 格式輸入的下游處理（如某些 CV/ML 模型的輸入格式要求）。

## 五、11_video_osd——NvOSD 疊圖引擎

```cpp
void *nvosd_context = nvosd_create_context();
nvosd_draw_rectangles(nvosd_context, MODE_CPU/MODE_GPU, dmabuf_fd, num_rects, rect_params);
nvosd_draw_arrows(...);  nvosd_draw_circles(...);  nvosd_draw_lines(...);
nvosd_put_text(nvosd_context, mode, dmabuf_fd, num_strings, text_params);
nvosd_gpu_apply(nvosd_context, dmabuf_fd);   // MODE_GPU時,先累積所有繪製請求,最後一次性套用到畫面上(減少GPU呼叫次數)
```
`NvOSD`（`nvosd.h`）是獨立於解碼/編碼/CUDA之外的疊圖繪製引擎，支援矩形框、箭頭、圓形、線段、文字疊圖——常見於物件偵測結果可視化（畫出 bounding box + 類別文字）。提供 `MODE_CPU`/`MODE_GPU`/`MODE_HW` 三種實作後端：CPU 模式直接在記憶體操作像素（簡單但較慢）；GPU 模式透過 `nvosd_gpu_apply()` 批次套用（累積多個繪製呼叫後一次性執行，減少逐次呼叫的 overhead）。這個 API 與 [[project-556-ai-alert]]（使用者的YOLOv8多路推論告警專案）中「把推論出的偵測框畫回原始畫面」的需求直接對應，是 Jetson 平台上比純 CPU 畫框更有效率的替代方案。

## 相關筆記

- [[00_video_decode]]、[[01_video_encode]]（V4L2 M2M 解碼/編碼器，與本篇 libargus/V4L2 相機擷取互為上游/下游）
- [[02-04_decode_cuda_trt_family]]（EGLImage/CUDA 零拷貝互通模式，本篇12/18範例沿用同一套手法）
- [[05-08_jpeg_convert_drm_family]]（NvJPEGEncoder，09範例的畫面編碼出口）
- [[project-556-ai-alert]]（NvOSD疊圖可用於使用者YOLOv8告警系統的畫面標註需求）
