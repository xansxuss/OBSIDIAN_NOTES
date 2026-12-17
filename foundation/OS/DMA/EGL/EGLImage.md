---
title: EGLImage 詳細說明
source: 
author: 
published: 
created: 2026-10-30
description: EGLImage 是跨 API 共享同一塊 GPU 影像記憶體的控制代碼，用來實現解碼器到 GL／CUDA 的零拷貝。
categorization: foundation/OS/DMA/EGL
tags:
  - EGLImage
  - zero-copy
  - dma-buf
  - NvBuffer
  - Jetson
  - OpenGLES
  - CUDA
  - x86
  - ARM
  - cross-platform
---

# EGLImage 詳細說明

## 概念

- **EGLImage** 是 Khronos EGL 規範中的跨 API、跨程序影像資源共享 **handle（控制代碼）**，本身不存像素，只「指向」已存在的 GPU 影像記憶體。
- 讓不同 API 存取同一塊記憶體，達成 **zero-copy（零拷貝）**。
- 對照 [[EGLStream]]：EGLImage 是「共用一張照片」，EGLStream 是「建立一條輸送帶」。

| 角色 | 說明 |
|---|---|
| 來源（Source） | 建立影像資源的一方：GL 紋理、dma-buf、Android native buffer |
| EGLImage | 中介 handle，由 `eglCreateImage` 產生 |
| 目標（Target） | 使用者：GL 紋理、`GL_TEXTURE_EXTERNAL_OES`、CUDA、VPU、Display |

## 為什麼需要

```
無 EGLImage：Decoder → CPU 記憶體 (memcpy) → glTexImage2D → GPU 紋理
有 EGLImage：Decoder → dma-buf/NvBuffer → EGLImage → GL 紋理 / CUDA（同一塊實體記憶體）
```

高解析度、多路串流時可大幅降低記憶體頻寬與 CPU 負載，與 [[zerocopy_pipeline_in_cuda]]、[[Multimedia_API_手刻ffmpeg_nvidia_hardware_decode]] 的目標一致。

## 核心 API

```c
EGLImageKHR eglCreateImageKHR(EGLDisplay dpy, EGLContext ctx, EGLenum target,
                              EGLClientBuffer buffer, const EGLint *attrib_list);
EGLBoolean  eglDestroyImageKHR(EGLDisplay dpy, EGLImageKHR image);

/* 綁定到 GL ES 紋理，需用 eglGetProcAddress 取得 */
void glEGLImageTargetTexture2DOES(GLenum target, GLeglImageOES image);
```

- `KHR` 為擴充版；EGL 1.5 起有核心版 `eglCreateImage`，屬性列表改用 `EGLAttrib`（指標寬度）。

## 常見來源類型（target）

| target 常數 | 來源 | 典型用途 |
|---|---|---|
| `EGL_GL_TEXTURE_2D_KHR` | GL 2D 紋理 | 跨 context 共享紋理 |
| `EGL_GL_RENDERBUFFER_KHR` | GL renderbuffer | 離屏渲染結果共享 |
| `EGL_LINUX_DMA_BUF_EXT` | Linux dma-buf fd | **解碼器／相機輸出（最常見）** |
| `EGL_NATIVE_BUFFER_ANDROID` | Android native buffer | Android 平台 |
| `EGL_NATIVE_PIXMAP_KHR` | 平台原生 pixmap | X11 等 |

dma-buf 相關背景見 [[使用者空間中的DMA-BUF]]、[[DRM_PRIME]]。

## Jetson 上的 EGLImage

資料流：

```
V4L2 解碼器 → NvBuffer (dma_fd)
   ├─ NvEGLImageFromFd() → EGLImageKHR
   │     ├─ glEGLImageTargetTexture2DOES → OpenGL 顯示
   │     └─ cuGraphicsEGLRegisterImage  → CUDA 處理／推論
   └─ NvDestroyEGLImage() 釋放
```

```c
EGLImageKHR NvEGLImageFromFd(EGLDisplay display, int dmabuf_fd);  // nvbuf_utils.h
int NvDestroyEGLImage(EGLDisplay display, EGLImageKHR eglImage);
```

- 新版 JetPack（R34 以後）改用 `NvBufSurface`，`nvbuf_utils.h` 逐步被取代，使用前確認 JetPack 版本。
- 相關筆記：[[NvBuffer類別解析]]、[[NvEglRenderer與GPU記憶體渲染]]、[[NvBufSurface]]、[[NvBufSurfaceMemType]]、[[NvBufSurface_API_reference]]、[[NvVideoDecoder]]。

## 範例：dma-buf → EGLImage → GL 紋理

```c
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>

/* 擴充函式指標：不在核心標頭，須執行期動態取得 */
static PFNEGLCREATEIMAGEKHRPROC            p_eglCreateImageKHR;
static PFNEGLDESTROYIMAGEKHRPROC           p_eglDestroyImageKHR;
static PFNGLEGLIMAGETARGETTEXTURE2DOESPROC p_glEGLImageTargetTexture2DOES;

/* 初始化：取得擴充函式位址，任一為空代表驅動不支援 */
int init_egl_ext(void)
{
    p_eglCreateImageKHR = (PFNEGLCREATEIMAGEKHRPROC)eglGetProcAddress("eglCreateImageKHR");
    p_eglDestroyImageKHR = (PFNEGLDESTROYIMAGEKHRPROC)eglGetProcAddress("eglDestroyImageKHR");
    p_glEGLImageTargetTexture2DOES =
        (PFNGLEGLIMAGETARGETTEXTURE2DOESPROC)eglGetProcAddress("glEGLImageTargetTexture2DOES");
    if (!p_eglCreateImageKHR || !p_eglDestroyImageKHR || !p_glEGLImageTargetTexture2DOES)
        return -1;
    return 0;
}

/* 資源建立：單平面 dma-buf 包成 EGLImage
 * fd=dma-buf 描述子, w/h=尺寸, fourcc=像素格式, pitch=每列位元組數 */
EGLImageKHR create_image_from_dmabuf(EGLDisplay dpy, int fd, int w, int h,
                                     int fourcc, int pitch)
{
    const EGLint attrs[] = {
        EGL_WIDTH, w, EGL_HEIGHT, h,
        EGL_LINUX_DRM_FOURCC_EXT,      fourcc,
        EGL_DMA_BUF_PLANE0_FD_EXT,     fd,
        EGL_DMA_BUF_PLANE0_OFFSET_EXT, 0,
        EGL_DMA_BUF_PLANE0_PITCH_EXT,  pitch,
        EGL_NONE                       /* 屬性列表結尾 */
    };
    /* dma-buf 不屬於任何 GL context：ctx 傳 EGL_NO_CONTEXT，buffer 傳 NULL */
    return p_eglCreateImageKHR(dpy, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT,
                               (EGLClientBuffer)NULL, attrs);
}

/* 資源綁定：紋理儲存空間改由 EGLImage 提供 */
GLuint bind_image_to_texture(EGLImageKHR img)
{
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    p_glEGLImageTargetTexture2DOES(GL_TEXTURE_2D, (GLeglImageOES)img);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    return tex;
}
```

| 分類 | 函式 | 作用 |
|---|---|---|
| 初始化 | `init_egl_ext` | 取得擴充函式位址 |
| 資源建立 | `create_image_from_dmabuf` | dma-buf → EGLImage |
| 資源綁定 | `bind_image_to_texture` | EGLImage → GL 紋理 |

## 與 CUDA 互通

```c
#include <cuda.h>
#include <cudaEGL.h>

CUgraphicsResource res;
cuGraphicsEGLRegisterImage(&res, eglImage, CU_GRAPHICS_REGISTER_FLAGS_NONE); // 註冊給 CUDA
CUeglFrame frame;
cuGraphicsResourceGetMappedEglFrame(&frame, res, 0, 0);  // 取得指標、pitch、格式
/* frame.frame.pPitch[0] 即 GPU 位址，可交給 kernel */
cuGraphicsUnregisterResource(res);                       // 用完務必解除註冊
```

## 跨平台：x86 與 ARM

EGL 是介面規範，與 CPU 指令集（x86／ARM）無關；實際限制在 **GPU 驅動** 實作了哪些擴充。

| 平台 | EGL 實作 | 備註 |
|---|---|---|
| x86 + NVIDIA dGPU | NVIDIA 專有驅動 | 支援 EGL（含 headless 模式）；dma-buf 匯入需較新驅動，須實測 |
| x86 + Intel／AMD | Mesa | `EGL_EXT_image_dma_buf_import` 支援成熟 |
| ARM + Jetson | NVIDIA L4T 驅動 | `NvEGLImageFromFd`、`NvBufSurface` 與 EGLImage 互通最完整 |
| ARM + Mali／Adreno 等 | 廠商驅動或 Mesa | Android、嵌入式 Linux 常用 |

### 對跨平台硬體解碼 pipeline 的影響

- **可移植層**：標準 `eglCreateImageKHR` + `EGL_LINUX_DMA_BUF_EXT` 在兩種架構都有。
- **Jetson 專用**：`NvEGLImageFromFd`、`NvBufSurface` 的 surface array 記憶體只在 Jetson 可用，不能直接搬到 dGPU。
- **dGPU 解碼輸出**通常是 CUDA device memory（NVDEC 給的 `CUdeviceptr`），可直接交給 CUDA，不一定經過 EGL。
- `cuGraphicsEGLRegisterImage` 在 dGPU 上的支援程度尚未確認，需以實機（RTX 4070 SUPER）或 NVIDIA 官方文件驗證。

建議抽象層：

```
解碼輸出（介面統一）
   ├─ Jetson：NvBuffer / dma-buf → EGLImage → CUDA／GL
   └─ dGPU  ：CUdeviceptr → CUDA 直接處理
```

執行期以驅動回報為準，不要憑架構判斷：

```c
const char *ext = eglQueryString(dpy, EGL_EXTENSIONS);
/* 檢查是否含 EGL_EXT_image_dma_buf_import、EGL_KHR_stream 等 */
```

相關筆記：[[x86_NVIDIA_dGPU_硬體解編碼研究筆記]]、[[NVIDIA硬體解編碼器架構]]、[[NvBufSurfaceMemType]]。

## 常見陷阱

1. **生命週期**：銷毀 EGLImage 不會釋放來源 buffer；來源釋放後 EGLImage 失效，兩者須成對管理。
2. **同步**：多 API 同時讀寫需 fence／`EGLSync`／`cudaStreamSynchronize`。
3. **格式**：NV12 等 YUV 不一定能直接當 `GL_TEXTURE_2D`，常需 `GL_TEXTURE_EXTERNAL_OES` + `samplerExternalOES` 或先轉 RGBA。
4. **擴充檢查**：`eglQueryString(dpy, EGL_EXTENSIONS)` 需含 `EGL_KHR_image_base`、`EGL_EXT_image_dma_buf_import`。
5. **Context**：GL 來源需指定來源 context；dma-buf 必須為 `EGL_NO_CONTEXT`。

## 相關筆記

- [[EGLStream]]：連續影格的 producer／consumer 通道
- [[nveglglessink]]、[[NvV4l2ElementPlane]]、[[V4L2M2M]]、[[deepstream]]

## 語言學習

- *zero-copy*：作形容詞建議加連字號；*handle*＝控制代碼；*import / export*＝匯入／匯出。
- 日本語：「dma-buf を EGLImage として**インポート**し、テクスチャに**バインド**する。」（ゼロコピー／コピーレス）
- 英文句型修正：*Does EGL work on both x86 and ARM?*（疑問句以助動詞 *Does* 開頭、主詞不可省；*x86* 小寫、*ARM* 大寫；「兩者都」用 *both … and …*）
- 日本語：「x86 と ARM の**両方で動作しますか**？」
