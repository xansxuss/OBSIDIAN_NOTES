---
title: EGLStream 與 EGLImage 的差異
source: 
author: 
published: 
created: 2026-10-30
description: EGLStream 是 producer／consumer 影格輸送通道並內建同步，與以單張影像共享為主的 EGLImage 定位不同。
categorization: foundation/OS/DMA/EGL
tags:
  - EGLStream
  - EGLImage
  - zero-copy
  - producer-consumer
  - CUDA
  - OpenGLES
  - Jetson
---

# EGLStream 與 EGLImage 的差異

> 一句話：**EGLImage 是「共用一張照片」，EGLStream 是「建立一條輸送帶」。**

## 核心概念對比

| 項目 | [[EGLImage]] | EGLStream |
|---|---|---|
| 本質 | 單一影像資源的共享 handle（靜態） | 連續影格序列的傳遞通道（動態） |
| 模型 | 資源共享，大家看同一塊記憶體 | 生產者／消費者 |
| 同步 | 自行處理（fence、`EGLSync`） | 內建（acquire／release 隱含同步） |
| 緩衝管理 | 自己管（數量、回收） | stream 內部管理 |
| 跨程序 | 傳遞 dma-buf fd | `EGL_KHR_stream_cross_process_fd` |
| 典型用途 | 解碼器輸出 → GL／CUDA，彈性高 | 相機／CUDA → GL 顯示，流程固定 |
| 控制權 | 高 | 低 |
| 採用度 | 廣泛（Wayland、Android、V4L2） | 主要是 NVIDIA 平台 |

## 資料流

```
EGLImage：Decoder ─▶ NvBuffer(dma_fd) ─▶ EGLImage ─┬─▶ GL 紋理
                                                   └─▶ CUDA   （buffer 池、fence 自己管）

EGLStream：Producer ──present──▶ [ EGLStream ] ──acquire──▶ Consumer
          (CUDA/相機)             內部排隊與同步   ◀─release─  (GL 紋理/CUDA)
```

## 運作模型

- **Producer**：CUDA kernel、相機、`eglSurface`。
- **Consumer**：GL 外部紋理、CUDA、`EGLOutput`。
- 影格流程：`present` → `acquire` → `release`。

### 核心 API

```c
EGLStreamKHR eglCreateStreamKHR(EGLDisplay dpy, const EGLint *attrib_list);
EGLBoolean   eglDestroyStreamKHR(EGLDisplay dpy, EGLStreamKHR stream);
EGLBoolean   eglStreamConsumerGLTextureExternalKHR(EGLDisplay dpy, EGLStreamKHR stream); // 接到外部紋理
EGLBoolean   eglStreamConsumerAcquireKHR(EGLDisplay dpy, EGLStreamKHR stream);           // 取得新影格
EGLBoolean   eglStreamConsumerReleaseKHR(EGLDisplay dpy, EGLStreamKHR stream);           // 歸還影格

/* 跨程序：stream 與 fd 互轉 */
EGLNativeFileDescriptorKHR eglGetStreamFileDescriptorKHR(EGLDisplay dpy, EGLStreamKHR stream);
EGLStreamKHR eglCreateStreamFromFileDescriptorKHR(EGLDisplay dpy, EGLNativeFileDescriptorKHR fd);
```

CUDA 對應（`cudaEGL.h`）：

```c
/* CUDA 當 consumer */
cuEGLStreamConsumerConnect(&conn, stream);
cuEGLStreamConsumerAcquireFrame(&conn, &res, &cudaStream, timeout);
cuEGLStreamConsumerReleaseFrame(&conn, res, &cudaStream);
/* CUDA 當 producer */
cuEGLStreamProducerConnect(&conn, stream, width, height);
cuEGLStreamProducerPresentFrame(&conn, eglframe, &cudaStream);
```

## 範例：CUDA Producer → GL Consumer（骨架）

```c
/* 分類一：建立 Stream（FIFO 模式，最多排 4 張） */
EGLStreamKHR create_stream(EGLDisplay dpy)
{
    const EGLint attrs[] = { EGL_STREAM_FIFO_LENGTH_KHR, 4, EGL_NONE };
    return eglCreateStreamKHR(dpy, attrs);   /* 擴充函式須先用 eglGetProcAddress 取得 */
}

/* 分類二：Consumer（GL 端）：影格以外部紋理進來，因格式可能是 YUV */
GLuint connect_gl_consumer(EGLDisplay dpy, EGLStreamKHR stream)
{
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, tex);
    eglStreamConsumerGLTextureExternalKHR(dpy, stream);  /* consumer 綁到目前外部紋理 */
    return tex;
}

/* 分類三：Producer（CUDA 端） */
CUeglStreamConnection connect_cuda_producer(EGLStreamKHR stream, int w, int h)
{
    CUeglStreamConnection conn;
    cuEGLStreamProducerConnect(&conn, stream, w, h);     /* 宣告 CUDA 為 producer 並告知尺寸 */
    return conn;
}

void produce_one_frame(CUeglStreamConnection *conn, CUeglFrame *frame)
{
    cuEGLStreamProducerPresentFrame(conn, *frame, NULL); /* present 後所有權交給 stream，不可再寫 */
}

/* 分類四：渲染迴圈 */
void render_loop_once(EGLDisplay dpy, EGLStreamKHR stream)
{
    eglStreamConsumerAcquireKHR(dpy, stream);  /* 有新影格則紋理自動更新 */
    /* glDrawArrays ... shader 使用 samplerExternalOES */
    /* GL consumer 於下次 acquire 時隱含 release 上一張 */
}
```

| 分類 | 函式 | 作用 |
|---|---|---|
| 通道建立 | `create_stream` | 建立 stream、設定緩衝模式 |
| 消費端 | `connect_gl_consumer` | 接到 GL 外部紋理 |
| 生產端 | `connect_cuda_producer`、`produce_one_frame` | CUDA 連線並送出影格 |
| 渲染 | `render_loop_once` | acquire 最新影格後繪製 |

## 緩衝模式

| 模式 | 設定 | 行為 | 適用 |
|---|---|---|---|
| **Mailbox**（預設） | 不設 `EGL_STREAM_FIFO_LENGTH_KHR` | 只保留最新一張，舊的被覆蓋 | 即時預覽、低延遲、可丟幀 |
| **FIFO** | `FIFO_LENGTH > 0` | 依序排隊不丟幀 | 影片播放、錄影 |

丟幀策略由 stream 內建；用 EGLImage 時須自行實作 ring buffer，可參考 [[Main_memory_vs_CUDA_memory_ringbuffer_differences]]。

## 選用建議

| 情境 | 建議 |
|---|---|
| 硬體解碼 → GL／CUDA 推論，自管 buffer 池 | EGLImage |
| 多路串流、精細控制 buffer 生命週期 | EGLImage |
| 整合 Wayland、V4L2、DRM 等通用生態 | EGLImage |
| 單純 CUDA 輸出 → GL 顯示，省同步程式碼 | EGLStream |
| 跨程序連續影格、producer／consumer 速度不一 | EGLStream |

- 跨平台硬體解碼 pipeline 建議以 **EGLImage 為主**（通用機制，dGPU 與 Jetson 容易統一抽象）。
- EGLStream 偏 NVIDIA 專屬，近年重心轉向 `NvBufSurface` 與 dma-buf，使用前確認驅動與 JetPack 版本。
- 檢查擴充：`eglQueryString(dpy, EGL_EXTENSIONS)` 需含 `EGL_KHR_stream`、`EGL_KHR_stream_consumer_gltexture`、`EGL_KHR_stream_producer_eglsurface`、`EGL_KHR_stream_cross_process_fd`。

## 相關筆記

- [[EGLImage]]、[[NvBufSurface]]、[[NvEglRenderer與GPU記憶體渲染]]、[[deepstream]]

## 語言學習

- *producer / consumer* 成對使用；*acquire a frame from the stream*（介系詞注意）；*dropped frames*＝丟幀。
- 日本語：「CUDA を**プロデューサー**、OpenGL を**コンシューマー**として EGLStream で**接続する**。」（フレームドロップ）
