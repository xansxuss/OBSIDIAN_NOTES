---
title: DRM PRIME
source: 
author: 
published: 
created: 2026-10-30
description: DRM PRIME 是 Linux 以 dma-buf 為基礎、在 GEM handle 與 dma-buf fd 之間轉換，讓不同裝置或程序零拷貝共享 GPU buffer 的機制。
categorization: foundation／OS／DMA（Linux 核心、DRM 子系統、零拷貝 buffer 共享）
tags:
  - DRM
  - PRIME
  - dma-buf
  - zero-copy
  - Linux-kernel
  - GEM
  - libdrm
  - FFmpeg
  - 硬體解碼
  - x86
  - ARM
---

# DRM PRIME

## 1. 概念總覽

**PRIME** 是 DRM（Direct Rendering Manager）子系統中，讓**不同裝置或驅動程式共享同一塊 GPU buffer** 的機制，底層建立在 [[使用者空間中的DMA-BUF]] 所介紹的 **dma-buf** 框架上。

| 層級 | 角色 |
|---|---|
| **GEM handle** | DRM 內部 buffer 代號，**只在單一 DRM fd 內有效**，無法跨程序、跨裝置 |
| **dma-buf fd** | 標準檔案描述子，可跨程序（Unix socket 傳遞）、跨驅動共享 |
| **PRIME** | 負責「GEM handle ⇄ dma-buf fd」互相轉換 |

- 名稱由來：最初為 NVIDIA Optimus 類雙 GPU 筆電（iGPU 顯示、dGPU 運算）設計，現已泛用於整個多媒體 pipeline。
- 關鍵觀念：**handle 是區域性的，fd 才是可傳遞的全域憑證**。

## 2. Exporter 與 Importer

```
 Exporter (擁有記憶體)                Importer (使用記憶體)
┌──────────────────┐   dma-buf fd   ┌──────────────────┐
│ GPU A / Decoder  │ ─────────────▶ │ GPU B / Display  │
│  GEM handle ─┐   │                │   ┌─ GEM handle  │
│              ▼   │                │   ▼              │
│  PRIME_HANDLE_   │                │  PRIME_FD_       │
│  TO_FD           │                │  TO_HANDLE       │
└──────────────────┘                └──────────────────┘
        同一塊實體記憶體（零拷貝 zero-copy）
```

- **Exporter**：實際配置記憶體的一方，把 GEM handle 匯出成 dma-buf fd。
- **Importer**：取得 fd 後匯入成自己 DRM fd 下的 GEM handle。
- 雙方存取同一塊實體記憶體，不需要 `memcpy`。
- fd 的傳遞方式可參考 [[dma-buf_由淺入深(五)——_File_dma-buf_fd_傳輸]]。

## 3. Userspace 介面

定義於 `<drm/drm.h>`，核心只有兩個 ioctl：

```c
struct drm_prime_handle {
    __u32 handle;   // GEM handle
    __u32 flags;    // DRM_CLOEXEC | DRM_RDWR
    __s32 fd;       // dma-buf fd
};

#define DRM_IOCTL_PRIME_HANDLE_TO_FD  DRM_IOWR(0x2d, struct drm_prime_handle)
#define DRM_IOCTL_PRIME_FD_TO_HANDLE  DRM_IOWR(0x2e, struct drm_prime_handle)
```

| ioctl | 方向 | 說明 |
|---|---|---|
| `PRIME_HANDLE_TO_FD` | handle → fd | 匯出，`flags` 通常傳 `DRM_CLOEXEC \| DRM_RDWR` |
| `PRIME_FD_TO_HANDLE` | fd → handle | 匯入，`handle` 為輸出參數 |

- libdrm 封裝：`drmPrimeHandleToFD()`、`drmPrimeFDToHandle()`。
- 同一個 dma-buf 在同一個 DRM fd 重複匯入，會得到**相同的 handle**（核心以 rbtree 去重）。
- **參照計數風險**：因為重複匯入回傳同一個 handle，處理任意 dma-buf 的 userspace 必須**自己維護 handle 查詢表並做參照計數**；否則呼叫 `DRM_IOCTL_GEM_CLOSE` 時，可能把別處仍在使用的 handle 關掉。
- 標頭檔逐段解析見 [[drm_h標頭檔解析]]。

## 4. 範例程式：匯出 dumb buffer 並 mmap 存取

不使用 libdrm 與標準函式庫，只用 `open` / `ioctl` / `mmap` / `close` 等系統呼叫封裝。程式碼依功能分為四段：

| 分類 | 函式 | 功用 |
|---|---|---|
| [A] 建立 | `create_dumb` | 建立 dumb buffer，取得 GEM handle、pitch、size |
| [B] 匯出 | `export_prime` | GEM handle → dma-buf fd |
| [C] 存取 | `cpu_fill` | 直接 `mmap` dma-buf fd，以 SYNC 包住 CPU 存取 |
| [D] 匯入 | `import_prime` | dma-buf fd → 另一個 DRM fd 的 GEM handle |

```c
// prime_export.c
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <drm/drm.h>
#include <drm/drm_mode.h>
#include <linux/dma-buf.h>

/* [A] 建立 dumb buffer，取得 GEM handle */
static int create_dumb(int drm_fd, unsigned w, unsigned h,
                       unsigned *handle, unsigned *pitch, unsigned long *size)
{
    struct drm_mode_create_dumb c = {0};   // 必須清零，殘留值會讓 ioctl 失敗
    c.width  = w;
    c.height = h;
    c.bpp    = 32;                         // XRGB8888

    if (ioctl(drm_fd, DRM_IOCTL_MODE_CREATE_DUMB, &c) < 0)
        return -1;

    *handle = c.handle;                    // 只在這個 drm_fd 內有效
    *pitch  = c.pitch;                     // 每列實際位元組數（含對齊 padding）
    *size   = c.size;
    return 0;
}

/* [B] 匯出：GEM handle → dma-buf fd */
static int export_prime(int drm_fd, unsigned handle)
{
    struct drm_prime_handle p = {0};
    p.handle = handle;
    p.flags  = DRM_CLOEXEC | DRM_RDWR;     // CLOEXEC：exec 時自動關閉；RDWR：允許 mmap 寫入

    if (ioctl(drm_fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &p) < 0)
        return -1;
    return p.fd;
}

/* [C] 透過 dma-buf fd 直接 mmap（CPU 端） */
static int cpu_fill(int dmabuf_fd, unsigned long size)
{
    unsigned char *ptr = mmap(0, size, PROT_READ | PROT_WRITE,
                              MAP_SHARED, dmabuf_fd, 0);
    if (ptr == MAP_FAILED)
        return -1;

    // CPU 存取前後必須以 SYNC 通知核心做 cache 維護
    struct dma_buf_sync s;
    s.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE;
    ioctl(dmabuf_fd, DMA_BUF_IOCTL_SYNC, &s);

    for (unsigned long i = 0; i < size; i++)
        ptr[i] = 0x80;

    s.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
    ioctl(dmabuf_fd, DMA_BUF_IOCTL_SYNC, &s);

    munmap(ptr, size);
    return 0;
}

/* [D] 匯入：dma-buf fd → 另一個 DRM fd 的 GEM handle */
static int import_prime(int drm_fd2, int dmabuf_fd, unsigned *handle)
{
    struct drm_prime_handle p = {0};
    p.fd = dmabuf_fd;

    if (ioctl(drm_fd2, DRM_IOCTL_PRIME_FD_TO_HANDLE, &p) < 0)
        return -1;
    *handle = p.handle;
    return 0;
}

int main(void)
{
    int fd_a = open("/dev/dri/card0", O_RDWR | O_CLOEXEC);  // Exporter
    int fd_b = open("/dev/dri/card0", O_RDWR | O_CLOEXEC);  // Importer（模擬另一個使用者）
    if (fd_a < 0 || fd_b < 0) return 1;

    unsigned h, pitch, h2;
    unsigned long size;

    if (create_dumb(fd_a, 1920, 1080, &h, &pitch, &size)) return 2;
    int dmabuf = export_prime(fd_a, h);
    if (dmabuf < 0) return 3;
    if (cpu_fill(dmabuf, size)) return 4;
    if (import_prime(fd_b, dmabuf, &h2)) return 5;

    close(dmabuf);
    close(fd_a);
    close(fd_b);
    return 0;
}
```

**邏輯重點**
1. `handle` 是區域性的，`fd` 才是可傳遞的憑證。
2. dma-buf fd 可直接 `mmap`，不必回到原驅動的 API（參考 [[dma-buf_由淺入深(四)——_mmap_dmabuf_vmap]]）。
3. CPU 存取要包在 `DMA_BUF_IOCTL_SYNC` 之間以確保 cache coherency（參考 [[dma-buf_由淺入深(六)_——_begin___end_cpu_access_dma_buf_begin]]）。

## 5. 核心端（Kernel Driver）實作要點

| Callback | 說明 |
|---|---|
| `drm_gem_object_funcs.export` | 匯出時呼叫，通常用 `drm_gem_prime_export()` |
| `drm_gem_object_funcs.get_sg_table` | 回傳 buffer 的 scatter-gather table，供 importer 做 DMA mapping |
| `drm_gem_object_funcs.vmap / vunmap` | 提供核心端虛擬位址映射 |
| `drm_driver.gem_prime_import` | 匯入外部 dma-buf，通常用 `drm_gem_prime_import()` |
| `drm_driver.gem_prime_import_sg_table` | 把外部 sg_table 包成自己的 GEM 物件 |

- 底層流程：`attach → map_attachment → unmap → detach`，細節見 [[dma-buf_由淺入深(一)——_最簡單的dma-buf_驅動程式]]。
- 同步機制：`dma_resv`（reservation object）搭配 `dma_fence`，存取順序與 GPU 工作是否完成皆靠 fence 傳遞。

## 6. Modifier 與像素格式

dma-buf 只是一塊記憶體，**不攜帶格式資訊**，跨元件傳遞時必須另外帶：

- **fourcc**：像素格式，如 `DRM_FORMAT_NV12`（格式背景見 [[NV12_YV12_YUV的主要格式]]）。
- **pitch / offset**：各 plane 的步幅與偏移。
- **modifier**：記憶體排列方式（linear、tiled、壓縮），如 `DRM_FORMAT_MOD_LINEAR`。

> modifier 不一致是 PRIME 共享後畫面花掉最常見的原因。

## 7. 多媒體 pipeline 中的應用

### FFmpeg：`AV_PIX_FMT_DRM_PRIME`

硬體解碼（VAAPI、V4L2 request、Rockchip MPP 等）輸出的 frame（見 [[AVFrame]]），`data[0]` 指向 `AVDRMFrameDescriptor`：

```c
typedef struct AVDRMObjectDescriptor {
    int fd;                  // dma-buf fd
    size_t size;
    uint64_t format_modifier;
} AVDRMObjectDescriptor;

typedef struct AVDRMPlaneDescriptor {
    int object_index;        // 對應哪個 object
    ptrdiff_t offset;
    ptrdiff_t pitch;
} AVDRMPlaneDescriptor;

typedef struct AVDRMLayerDescriptor {
    uint32_t format;         // fourcc
    int nb_planes;
    AVDRMPlaneDescriptor planes[4];
} AVDRMLayerDescriptor;

typedef struct AVDRMFrameDescriptor {
    int nb_objects;
    AVDRMObjectDescriptor objects[4];
    int nb_layers;
    AVDRMLayerDescriptor layers[4];
} AVDRMFrameDescriptor;
```

取得 frame 後可直接匯入 **EGL**（`EGL_EXT_image_dma_buf_import`）或 **DRM/KMS** 顯示，全程零拷貝。

### 其他場景

- **V4L2**：`V4L2_MEMORY_DMABUF` 讓 camera／codec 共用 buffer（參考 [[V4L2M2M]]、[[v4l2_format]]）。
- **EGL / Vulkan**：`EGL_LINUX_DMA_BUF_EXT`、`VK_EXT_external_memory_dma_buf`。
- **Wayland**：`linux-dmabuf` protocol，client 以 PRIME fd 把 buffer 交給 compositor。
- **NVIDIA 平台**：dGPU 需開 `nvidia-drm.modeset=1` 才有完整 PRIME／dma-buf 支援；Jetson 以 [[NvBufSurface]] 的 `dmabuf_fd` 對應 dma-buf，可與 V4L2、EGL 互通（相關：[[NvBuffer類別解析]]、[[Multimedia_API_手刻ffmpeg_nvidia_hardware_decode]]）。

## 8. 跨架構支援（x86／ARM）

DRM PRIME 是 Linux 核心的 ioctl 與 dma-buf 介面，**不綁定 CPU 架構**，x86 與 ARM／ARM64 都能用，範例程式不需修改即可編譯。能否成功取決於**驅動與硬體**，而非 CPU 架構。

| 項目 | x86 | ARM / ARM64 |
|---|---|---|
| **Cache coherency** | 多數情況 CPU 與 DMA 為 coherent，漏掉 `DMA_BUF_IOCTL_SYNC` 常「看起來沒事」 | 許多 SoC 為 **non-coherent**，漏掉 SYNC 會讀到舊資料或畫面花掉 |
| **記憶體連續性** | 有 IOMMU 時不要求實體連續 | 顯示控制器若無 IOMMU，常要求**實體連續**（需 CMA） |
| **裝置組合** | iGPU + dGPU，跨 GPU 需驅動支援 P2P 或走系統記憶體 | 顯示、GPU、VPU 常為不同驅動，需確認 exporter 與 importer 限制相容 |
| **典型情境** | VAAPI → EGL／KMS | V4L2 decoder、Rockchip MPP、Jetson → EGL／KMS |

### 實務注意事項

1. **x86 沒出錯不代表 ARM 也正確**：開發時就養成使用 `DMA_BUF_IOCTL_SYNC` 的習慣，否則移植到 ARM 才會出問題。
2. **裝置節點要開對**：ARM SoC 上 `/dev/dri/card0` 可能只是顯示控制器，GPU 則是 `renderD128`；dumb buffer 需要 card 節點，render node 不一定允許。
3. **modifier 要一致**：ARM 平台常用 tiled、AFBC 等壓縮格式，匯入端不支援就會失敗或花屏。
4. **NVIDIA 平台差異**：
   - x86 dGPU：需 `nvidia-drm.modeset=1`。
   - Jetson（ARM64）：主要走 [[NvBufSurface]] 的 `dmabuf_fd`，並非標準 Mesa 的 DRM PRIME 流程，但 fd 仍可與 V4L2、EGL 互通。
5. **32／64 位元混用**：ioctl 結構有 compat 路徑；純 64 位元環境不需擔心。

> 待辦想法：Jetson 與 x86 dGPU 共用同一份程式時，可做跨平台抽象層，以 `#ifdef` 或函式指標分開 `NvBufSurface` 與標準 PRIME 路徑。

## 9. 常見問題

| 現象 | 可能原因 |
|---|---|
| `ioctl` 回傳 `EINVAL` | 結構未清零、`flags` 錯誤、驅動不支援 PRIME |
| `FD_TO_HANDLE` 失敗 | 兩裝置無法共享記憶體（跨廠商且不支援 P2P／系統記憶體） |
| 畫面顏色或排列錯亂 | modifier 或 pitch 傳錯 |
| CPU 讀到舊資料 | 少了 `DMA_BUF_IOCTL_SYNC` |
| fd 洩漏 | 匯出的 fd 未 `close()`；GEM handle 與 fd 是各自獨立的參考，都要釋放 |
| 沒有 `/dev/dri/renderD*` 權限 | 使用者需加入 `video` 或 `render` 群組 |

## 10. 語言學習

- zero-copy：零拷貝（ゼロコピー）
- buffer sharing：緩衝區共享（バッファ共有）
- exporter / importer：匯出端／匯入端（エクスポータ／インポータ）
- 英文糾正：「on X86 and ARM can work??」→ **Does it work on both x86 and ARM?**（疑問句助動詞 Does／Can 放前面，一個問號即可；架構名寫成 x86，x 小寫）
- 日文：x86とARMの両方で動きますか？
- 英文慣用：「export a buffer **as** a dma-buf fd」，as 表示轉換成某種形式；「import **from** an fd」才是從 fd 匯入。

## 延伸筆記

- [[ffmpeg_nvidia硬體解碼器系列]]、[[FFmpeg_reference]]
- [[Linux行程虛擬位址空間佈局]]
