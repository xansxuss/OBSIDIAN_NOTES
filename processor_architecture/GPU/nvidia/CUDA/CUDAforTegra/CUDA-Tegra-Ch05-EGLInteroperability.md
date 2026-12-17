---
title: CUDA for Tegra Ch05 - EGL Interoperability
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-for-tegra-appnote/index.html#egl-interoperability
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: CUDA 與其他 API 經 EGLStream、EGLImage、EGLSync 共享影格、影像與同步物件。
categorization: processor_architecture/GPU/nvidia/CUDA/CUDAforTegra
tags:
  - CUDA
  - Tegra
  - EGL
  - EGLStream
  - EGLImage
  - EGLSync
  - nvidia
---

# 第 5 章 EGL Interoperability

> 官方章節：5. EGL Interoperability（5.1 EGLStream〔5.1.1–5.1.6〕、5.2 EGLImage〔5.2.1〕、5.3 EGLSync〔5.3.1–5.3.3〕）
> 相關：[[CUDA-Tegra-Ch04-PortingConsiderations]]、[[CUDA-Tegra-Ch07-cuDLA]]

## 5 概述
- **Interop** 是在兩個 API 間共享資源的有效機制；若每個 API 組合都要各寫一套會太繁瑣。**EGL 當作樞紐**，只要每個 API 實作 EGL 的 interop 擴充，就能互通。
- CUDA 支援的 EGL interop：**EGLStream、EGLImage、EGLSync**。
- 好處：換 API 不必改寫程式。例：NvMedia 當 producer、CUDA 當 consumer 的 EGLStream 應用，可把 consumer 換成 OpenGL 而不用動 producer。
- **DRIVE OS**：安全關鍵應用以 **NVSCI** 取代 EGL interop。

## 5.1 EGLStream
- 在不同 API 之間有效傳遞「一連串影格」，可串接 CPU、GPU、ISP 等多個 Tegra 引擎。一個 stream 只有**一個 producer、一個 consumer**。
- 好處：高效傳送影格、**隱式同步**、跨行程、dGPU／iGPU 皆可、支援 Linux／QNX／Android。

### 5.1.1 EGLStream Flow
1. 初始化 producer 與 consumer API。
2. 建立 EGLStream（`eglCreateStreamKHR()`，以 `eglDestroyStreamKHR()` 銷毀），連接 consumer 與 producer——**consumer 一定要先於 producer 連接**。
3. 配置 EGL 影格用的記憶體。
4. Producer 填好影格並 present 到 stream。
5. Consumer 從 stream acquire 影格，處理完 release 回 stream。
6. Producer 取回被釋放的影格。
7. Producer 再 present 同一影格或新影格。
8. 重複 4–7 直到完成；之後 consumer／producer 斷線、釋放記憶體、反初始化。

CUDA 的 producer／consumer API（Table 3，Driver API 為 `cu*`、Runtime API 為 `cuda*`）：

| 角色 | 功能 | API |
|------|------|-----|
| Producer | 連接 | `cu/cudaEGLStreamProducerConnect()` |
| Producer | present 影格 | `cu/cudaEGLStreamProducerPresentFrame()` |
| Producer | 取回已釋放的影格 | `cu/cudaEGLStreamProducerReturnFrame()` |
| Producer | 斷線 | `cu/cudaEGLStreamProducerDisconnect()` |
| Consumer | 連接 | `cu/cudaEGLStreamConsumerConnect()`、`...ConnectWithFlags()` |
| Consumer | acquire 影格 | `cu/cudaEGLStreamConsumerAcquireFrame()` |
| Consumer | release 影格 | `cu/cudaEGLStreamConsumerReleaseFrame()` |
| Consumer | 斷線 | `cu/cudaEGLStreamConsumerDisconnect()` |

### 5.1.2 CUDA as Producer
- 支援的 consumer：CUDA、NvMedia、OpenGL。除了連線／斷線，其餘呼叫都是**非阻塞**。
- 影格以 `cudaEglFrame` 表示，`frameType` 指出記憶體配置（CUDA array 或 device pointer）。影格寬高若與 `cudaEGLStreamProducerConnect()` 指定的不符 → **未定義行為**。CUDA **最多同時 present 64 個 active 影格**。
- `cudaEGLStreamProducerReturnFrame()` 會**等待** consumer 釋放影格。第一次 present 後，stream 至少保留一個影格給 consumer（避免最後一個影格被移走而使 ReturnFrame 阻塞）；可用 `EGL_NV_stream_reset` 把 `EGL_SUPPORT_REUSE_NV` 設 false，允許移除最後一個影格。

```cpp
// Producer 流程（官方範例骨架，說明用）
cudaEglFrame* f = (cudaEglFrame*)malloc(sizeof(cudaEglFrame));
f->planeDesc[0].width = WIDTH;  f->planeDesc[0].height = HEIGHT;
f->planeDesc[0].numChannels = 4;
f->planeDesc[0].pitch = WIDTH * f->planeDesc[0].numChannels;
f->frameType = cudaEglFrameTypePitch;          // 以 device pointer 表示
f->planeCount = 1;
f->eglColorFormat = cudaEglColorFormatARGB;
cudaMalloc(&(f->pPitch[0].ptr), f->planeDesc[0].pitch * HEIGHT);
cudaEGLStreamProducerConnect(&conn, eglStream, WIDTH, HEIGHT); // 連線（阻塞）
K1<<<...>>>(f->pPitch[0].ptr, 1, numElem);                     // 填資料
cudaEGLStreamProducerPresentFrame(&conn, *f, NULL);            // present
cudaEGLStreamProducerReturnFrame(&conn, f, eglStream);         // 等 consumer 釋放
cudaEGLStreamProducerDisconnect(&conn);
```

### 5.1.3 CUDA as Consumer
- 支援的 producer：CUDA、OpenGL、NvMedia、Argus、Camera。同樣除了連線／斷線外非阻塞。
- 流程：`ConsumerConnect` → `AcquireFrame`（帶 timeout）→ `cudaGraphicsResourceGetMappedEglFrame()` 取得影格 → 處理 → `ReleaseFrame` → `Disconnect`。
- `AcquireFrame` 若在 timeout 內沒拿到新影格，會**重新 acquire 前一個影格**。
- 可用 `eglQueryStreamKHR()` 查詢是否有新影格。使用已釋放的影格 → 未定義行為；consumer 只定義了「讀」，**寫入影格為未定義行為**。
- CUDA context 在連線期間被銷毀 → stream 進入 `EGL_STREAM_STATE_DISCONNECTED_KHR`，連線 handle 失效。

### 5.1.4 Implicit Synchronization
- EGLStream 提供**隱式同步**：producer 的 K1 與 consumer 的 K2 存取同一影格，但 `cudaEGLStreamConsumerAcquireFrame()` 會在 **GPU 端**等待 K1 完成，確保 K2 在 K1 之後；同理 `cudaEGLStreamProducerReturnFrame()` 在 consumer 釋放（K2 完成）後才取得影格。
- 這些非阻塞呼叫讓 CPU 可做別的事。範例見 `EGLStreams_CUDA_Interop`。

### 5.1.5 Data Transfer Between Producer and Consumer
- 同一裝置上 producer／consumer 之間**不需搬資料**。
- 在含 dGPU 的 Tegra 平台（如 DRIVE PX 2）若兩者在不同裝置，內部會多一次記憶體複製；EGLStream 允許兩端跑在任何 GPU 而不需改碼。
- 注意：若 producer 影格用 **CUDA array**，兩端必須在**同一 GPU**；若用 **device pointer**，consumer 可在任一 GPU。

### 5.1.6 EGLStream Pipeline
- 可串接多個 EGLStream 形成 pipeline，例如 NvMedia →（Stream 1）→ CUDA →（Stream 2）→ OpenGL：
  1. NvMedia 送影格給 CUDA；2. CUDA 運算後送 OpenGL 顯示；3. OpenGL 消費後釋放回 CUDA；4. CUDA 釋放回 NvMedia。
- 優點：跨多個 API 傳遞影格，**不需額外配置記憶體、也不需顯式資料搬移**。

## 5.2 EGLImage
- EGLImage interop 讓 EGL client API 之間共享**影像資料**（例如 OpenGL texture 與 CUDA 共用，不必另外配置記憶體）；一個 EGLImage 可被多個 client API 共享並修改。
- **沒有隱式同步**，應用程式必須自行同步避免 race condition。
- 以 `eglCreateImageKHR()` 建立、`eglDestroyImageKHR()` 銷毀。

### 5.2.1 CUDA interop with EGLImage
- CUDA 可讀寫 EGLImage 的資料。EGLImage 可為單平面或多平面：單平面 → 一個 CUDA array 或 device pointer；多平面 → 一組。支援 Tegra 上的 Linux、QNX、Android。
- 流程：
  1. `cudaGraphicsEGLRegisterImage()` 註冊 → 得到 graphics resource（**只接受旗標 `0`**，其他保留）。
  2. `cudaGraphicsResourceGetMappedEglFrame()` 取得 `cudaEglFrame`（看 `frameType`）。
  3. 單平面可直接用 `cudaGraphicsResourceGetMappedPointer()` 或 `cudaGraphicsSubResourceGetMappedArray()`。
  4. CUDA array 可綁 texture/surface 在 kernel 內存取，也可用 `cudaMemcpy3D()` 讀寫。
- **注意**：EGLImage **無法從 CUDA 物件建立**；`cudaGraphicsEGLRegisterImage()` 僅 Tegra 支援。
- 官方範例：用 OpenGL texture 建 EGLImage → 註冊進 CUDA 變成 `CUarray` → 建立 surface object → kernel `changeTexture` 用 `surf2Dwrite` 修改 → 用 `glGetTexImage` 驗證。該範例用 `glFinish()` 與 `cudaThreadSynchronize()` 同步，兩者都會**阻塞 CPU**；要避免就改用 EGLSync。

```cpp
// kernel：以 surface object 改寫 texture（官方範例）
__global__ void changeTexture(cudaSurfaceObject_t arr, unsigned int width, unsigned int height){
    unsigned int x = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int y = threadIdx.y + blockIdx.y * blockDim.y;
    uchar4 data = make_uchar4(1, 2, 3, 4);
    surf2Dwrite(data, arr, x * 4, y);   // x 以位元組計
}
```

## 5.3 EGLSync
- **跨 API 的同步原語**，讓 EGL client API 共享同步物件（例如 OpenGL 的 sync 物件與 CUDA 互通）。以 `eglCreateSyncKHR()` 建立、`eglDestroySyncKHR()` 銷毀。

### 5.3.1 CUDA Interop with EGLSync
- 兩個 client 在 GPU 上共享資源時，若無跨 API 的 GPU 同步物件，只能用 CPU 端同步。EGLSync interop 可直接交換同步物件，**免 CPU 同步**，CPU 可做其他事。
- 在 CUDA 中，EGLSync 物件**對應成 CUDA event**。目前**僅 Tegra 支援**。

### 5.3.2 Creating EGLSync from a CUDA Event
- 流程：`cudaEventCreate` → `cudaEventRecord(event, stream)` → 用 `EGL_CUDA_EVENT_HANDLE_NV` 屬性呼叫 `eglCreateSync(dpy, EGL_NV_CUDA_EVENT_NV, attribs)` → `eglWaitSyncKHR()`。
- **EGLSync 必須在 CUDA event 剛 record 之後立即建立**；event 必須先初始化，否則未定義行為。

### 5.3.3 Creating a CUDA Event from EGLSync
```cpp
EGLSync eglsync = eglCreateSyncKHR(dpy, EGL_SYNC_FENCE_KHR, NULL);   // 由 GL fence 建 EGLSync
cudaEvent_t event;
cudaEventCreateFromEGLSync(&event, eglsync, cudaEventDefault);       // 轉成 CUDA event
cudaStreamWaitEvent(stream, event, 0);   // GPU 端等 OpenGL 完成，不阻塞 CPU
```
- **限制**：由 EGLSync 建立的 event **不支援 `cudaEventRecord()` 與 `cudaEventElapsedTime()`**。
- 官方把 5.2.1 的範例改寫：以 `cuEventCreateFromEGLSync` + `cuStreamWaitEvent` 取代 `glFinish()`，並用 `eglCreateSync64KHR(dpy, EGL_SYNC_CUDA_EVENT_NV, eglattrib)` + `eglWaitSyncKHR()` 讓 OpenGL 等 CUDA kernel 完成，全程不阻塞 CPU。

---
上一章：[[CUDA-Tegra-Ch04-PortingConsiderations]]｜索引：[[CUDAforTegra/_index|CUDA for Tegra 索引]]｜下一章：[[CUDA-Tegra-Ch06-CUDAUpgradablePackageforJetson]]
