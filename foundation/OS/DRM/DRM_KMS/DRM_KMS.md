---
title: DRM/KMS 詳細說明
source: 
author: 
published: 
created: 2026-11-02
description: Linux 核心顯示子系統 DRM/KMS 的架構、顯示管線物件、legacy 與 atomic API、緩衝區管理與 libdrm 實作範例。
categorization: Linux 顯示子系統（foundation/OS/DRM_KMS）
tags:
  - DRM
  - KMS
  - linux-kernel
  - display
  - libdrm
  - atomic-modeset
  - dma-buf
  - zero-copy
---

# DRM/KMS 詳細說明

## 1. 概觀

- **DRM（Direct Rendering Manager）**：Linux 核心中管理 GPU／顯示硬體的子系統，負責記憶體管理（GEM／TTM）、命令提交、權限控管。
- **KMS（Kernel Mode Setting）**：DRM 的「顯示」那一半，由**核心**負責設定解析度、更新率、輸出埠與圖層，而不是由使用者空間的 X driver 直接寫暫存器（舊的 UMS，User-space Mode Setting）。
- 發展脈絡：
  - UMS（X driver 直接操作硬體）→ KMS（約 Linux 2.6.29，2009 年）
  - 引進 render node（Linux 3.12）：把「算圖」與「顯示控制」權限拆開
  - 引進 atomic modesetting（Linux 4.2）：整組顯示狀態一次提交、可先測試再套用
  - 搭配 dma-buf／PRIME，讓不同裝置（GPU、解碼器、相機）零複製共享緩衝區
- 取代了舊的 fbdev（`/dev/fb0`）。現在的 fbdev 多半只是 DRM 提供的相容層（fbdev emulation）。

> [!note] 一句話記憶
> DRM 管「記憶體與 GPU」，KMS 管「畫面怎麼從記憶體送到螢幕」。

## 2. 裝置節點與 DRM master

| 節點 | 用途 | 權限 |
|---|---|---|
| `/dev/dri/cardN` | primary node：modeset、顯示控制、也可算圖 | 需要 DRM master 才能改顯示設定 |
| `/dev/dri/renderD128+` | render node：只能算圖／運算，**不能** modeset | 一般使用者（`render` 群組）即可 |

- **DRM master**：同一時間只有一個行程能對某個 card 做 modeset。通常由 Wayland compositor／X server／`kmscube` 等取得。
  - 在 TTY 上第一個開啟 `cardN` 的行程自動成為 master。
  - 桌面環境執行中，你自己的程式呼叫 `drmModeSetCrtc` 會失敗（`EACCES`／`EBUSY`）→ 切到純文字 TTY 再執行。
  - 相關 API：`drmSetMaster()`／`drmDropMaster()`；實務上由 logind／seatd 代為管理。
- 一台機器可能有多個 card（例如 iGPU + dGPU）；編號不保證固定，建議用 `/dev/dri/by-path/` 或 udev 選擇。

## 3. KMS 顯示管線

### 3.1 管線圖

```mermaid
flowchart LR
    FB1["Framebuffer<br/>(GEM / dma-buf)"] --> PP["Primary Plane"]
    FB2["Framebuffer<br/>(例如 NV12 影片)"] --> OP["Overlay Plane"]
    FB3["Cursor FB"] --> CP["Cursor Plane"]
    PP --> CRTC["CRTC<br/>mode / 混合 / gamma"]
    OP --> CRTC
    CP --> CRTC
    CRTC --> ENC["Encoder<br/>(TMDS / DP / DSI...)"]
    ENC --> CONN["Connector<br/>HDMI / DP / eDP / DSI"]
    CONN --> MON[("螢幕 / 面板")]
```

### 3.2 各物件職責

| 物件 | 白話說明 | 重點欄位／屬性 |
|---|---|---|
| **Framebuffer（FB）** | 一塊「可被掃描輸出的像素記憶體」的描述 | 寬高、pixel format（fourcc）、pitch、offset、modifier |
| **Plane** | 硬體圖層；把 FB 的某個區域貼到 CRTC 的某個位置 | `FB_ID`、`CRTC_ID`、`SRC_*`、`CRTC_*`、`zpos`、`alpha`、`rotation`、`type` |
| **CRTC** | 時序產生器＋圖層混合器（名稱源自 CRT Controller） | `MODE_ID`、`ACTIVE`、`GAMMA_LUT`、`CTM`、`VRR_ENABLED` |
| **Encoder** | 把 CRTC 的像素流編成特定訊號格式 | `possible_crtcs`（bitmask） |
| **Connector** | 實體輸出埠＋所接的螢幕 | `connection` 狀態、`modes`、`EDID`、`DPMS`、`CRTC_ID` |

- Plane 類型：`PRIMARY`（主畫面，必有）、`OVERLAY`（疊加層，例如影片）、`CURSOR`（滑鼠游標）。
- 對應關係是**有限制**的：`possible_crtcs` 這個 bitmask 的第 N 位元代表可接 `resources->crtcs[N]`。
- 在核心中，Encoder 常由 `drm_bridge`（橋接晶片）與 `drm_panel`（面板）接續。

### 3.3 Display mode（時序）

`drmModeModeInfo` 的主要欄位：

```text
clock (kHz)
hdisplay, hsync_start, hsync_end, htotal
vdisplay, vsync_start, vsync_end, vtotal
flags (PHSYNC/NHSYNC/PVSYNC/NVSYNC/INTERLACE...)
type  (DRM_MODE_TYPE_PREFERRED / DRIVER ...)
name  ("1920x1080")
```

更新率計算：

```text
refresh(Hz) = clock * 1000 / (htotal * vtotal)

範例 1080p60：clock = 148500 kHz，htotal = 2200，vtotal = 1125
→ 148500000 / (2200 * 1125) = 60 Hz
```

- `htotal > hdisplay` 的差距就是水平消隱區（blanking），垂直同理（對應日文的 垂直帰線期間，vblank 事件即在此時發出）。
- `connector->modes[0]` 通常是 preferred mode，但請檢查 `type & DRM_MODE_TYPE_PREFERRED` 再決定。
- 相關：[[Progressive_vs_Interlaced]]、[[Display_Aspect_Ratio]]。

### 3.4 Plane 座標與格式

- `SRC_X/Y/W/H` 是**來源矩形，採 16.16 固定小數**（所以 1920 要寫 `1920 << 16`）。
- `CRTC_X/Y/W/H` 是**目的矩形，整數像素**。來源與目的大小不同 ＝ 硬體縮放（不是每個 plane 都支援）。
- 每個 plane 支援的格式／modifier 由 `IN_FORMATS` blob 描述，常見格式：`XRGB8888`、`ARGB8888`、`NV12`、`P010`。
- 影片播放的常見做法：解碼輸出 NV12 → 直接掛在 overlay plane，由顯示硬體做 YUV→RGB 與縮放，**CPU／GPU 都不用複製**。相關：[[NV12_YV12_YUV的主要格式]]、[[影像取樣格式(YUV_RGB)詳解]]。

## 4. 緩衝區管理

### 4.1 GEM 與 handle

- **GEM（Graphics Execution Manager）**：核心配置的緩衝區物件，使用者空間拿到的是**per-fd 的 32-bit handle**（只在同一個 DRM fd 內有意義）。
- 配置來源：
  - dumb buffer（`DRM_IOCTL_MODE_CREATE_DUMB`）：純 CPU 可寫、無加速，最適合 bring-up／測試。
  - 驅動專屬 ioctl（i915、amdgpu 等）：可配置 tiled／VRAM 緩衝區。
  - **GBM（Generic Buffer Management）**：Mesa 提供的抽象層，`gbm_bo_create(..., GBM_BO_USE_SCANOUT | GBM_BO_USE_RENDERING)` 可配置「能掃描輸出又能給 EGL 算圖」的緩衝區。

### 4.2 建立 Framebuffer

- 舊式：`drmModeAddFB(fd, w, h, depth, bpp, pitch, handle, &fb_id)`（只適用單平面 RGB）。
- 建議：`drmModeAddFB2(fd, w, h, fourcc, handles[4], pitches[4], offsets[4], &fb_id, flags)`
  - 多平面格式（如 NV12）：`handles[0]` 放 Y、`handles[1]` 放 UV（可指向同一個 handle，用 `offsets[1]` 區分）。
  - 有 modifier 時加 `DRM_MODE_FB_MODIFIERS` 並使用 `drmModeAddFB2WithModifiers`。

### 4.3 PRIME：跨裝置分享（dma-buf）

```text
Handle（只在這個 fd 有效）
   │  drmPrimeHandleToFD()   → dma-buf fd（可跨行程／跨裝置，可用 UNIX socket 傳送）
   ▼
dma-buf fd
   │  drmPrimeFDToHandle()   → 另一個 DRM 裝置匯入成它的 handle
   ▼
Handle'  →  drmModeAddFB2()  → 可直接掃描輸出
```

- 這是「解碼器／相機 → 顯示」零複製的基礎。詳見 [[DRM_PRIME]]、[[drm_h標頭檔解析]]、[[使用者空間中的DMA-BUF]]。
- 匯入端必須能存取該記憶體（連續性、cache 一致性、位址範圍）；不行時 `AddFB2` 或 atomic check 會失敗。

## 5. Legacy API 與 Atomic API

| 項目 | Legacy | Atomic |
|---|---|---|
| 設定方式 | 一個功能一個函式 | 以「屬性（property）」描述整組狀態 |
| 範例函式 | `drmModeSetCrtc`、`drmModePageFlip`、`drmModeSetPlane`、`drmModeSetCursor` | `drmModeAtomicAddProperty` + `drmModeAtomicCommit` |
| 一次改多個物件 | 做不到，可能出現中間狀態 | 一個 commit 全部生效或全部失敗 |
| 預先檢查 | 無 | `DRM_MODE_ATOMIC_TEST_ONLY` |
| 非同步 | 有限 | `DRM_MODE_ATOMIC_NONBLOCK` |
| 需要的 cap | 無 | `DRM_CLIENT_CAP_UNIVERSAL_PLANES` + `DRM_CLIENT_CAP_ATOMIC` |

### 5.1 Atomic commit 旗標

| 旗標 | 意義 |
|---|---|
| `DRM_MODE_ATOMIC_ALLOW_MODESET` | 允許改變 mode／啟用或關閉 CRTC（可能造成螢幕閃一下） |
| `DRM_MODE_ATOMIC_TEST_ONLY` | 只做 `atomic_check`，不真的套用 |
| `DRM_MODE_ATOMIC_NONBLOCK` | 不等待完成，立刻返回 |
| `DRM_MODE_PAGE_FLIP_EVENT` | 完成時在 DRM fd 送出事件 |
| `DRM_MODE_PAGE_FLIP_ASYNC` | 不等 vblank（可能撕裂，低延遲用） |

### 5.2 Atomic 的核心端流程

```text
使用者空間 drmModeAtomicCommit
   → drm_mode_atomic_ioctl
   → 建立 drm_atomic_state（只含「新狀態」）
   → atomic_check   ：各物件檢查（格式、縮放、頻寬、plane 與 CRTC 組合）
   → atomic_commit  ：swap state → 寫硬體 → 等 vblank → 送出事件
```

## 6. Page flip、vblank 與 fence

- **雙緩衝**：螢幕掃描 A 緩衝區時，CPU／GPU 畫 B；在 vblank 時切換 A↔B，避免撕裂（tearing）。對應概念可參考 [[ringbuffer]]。
- 事件機制：commit 時帶 `DRM_MODE_PAGE_FLIP_EVENT` 與 `user_data`；之後 `poll(fd)` 並呼叫 `drmHandleEvent()`，在回呼中得到「這次 flip 已完成」。
- **Explicit sync（fence）**：
  - plane 的 `IN_FENCE_FD`：告訴顯示硬體「等這個 fence 完成（例如 GPU 畫完）才可掃描」。
  - CRTC 的 `OUT_FENCE_PTR`：commit 後回傳一個 fence fd，代表「這個 commit 完成」。
  - 底層為 `dma_fence`／`sync_file`。
- VRR（Variable Refresh Rate）：CRTC 的 `VRR_ENABLED`、connector 的 `vrr_capable`。

## 7. 熱插拔與 EDID

- Connector 的 `connection`：`DRM_MODE_CONNECTED`／`DISCONNECTED`／`UNKNOWNCONNECTION`。
- 插拔時核心送 udev `change` 事件（subsystem=drm, `HOTPLUG=1`），使用者空間重新讀取 connector。
- EDID：connector 的 `EDID` blob 屬性（`/sys/class/drm/cardN-<connector>/edid`），內含螢幕支援的 mode、色域、HDR 能力。
  - 解析工具：`edid-decode`。
- HDR／色彩：connector 的 `HDR_OUTPUT_METADATA`、`Colorspace`，CRTC 的 `DEGAMMA_LUT`、`CTM`、`GAMMA_LUT`。相關：[[High_Dynamic_Range]]。

## 8. 核心端驅動架構（寫驅動時的角度）

```text
struct drm_device
 ├─ struct drm_driver              → 驅動入口、GEM／PRIME 操作
 ├─ struct drm_mode_config         → 全域 KMS 設定、funcs（atomic_check / atomic_commit）
 ├─ drm_plane   + funcs / helper_funcs（atomic_check / atomic_update / atomic_disable）
 ├─ drm_crtc    + funcs / helper_funcs（atomic_enable / atomic_disable / atomic_flush）
 ├─ drm_encoder + helper_funcs
 └─ drm_connector + helper_funcs（get_modes / detect）
      └─ 後端：drm_bridge → drm_panel
```

- 常用 helper：`drm_atomic_helper_check`、`drm_atomic_helper_commit`、`drm_mode_config_reset`、`drm_kms_helper_poll_init`、`drm_dev_register`。
- GEM 後端 helper：DMA helper（舊名 CMA helper，連續記憶體，嵌入式 SoC 常用）、shmem helper、TTM（具獨立 VRAM 的 GPU）。
- 常見驅動：`i915`／`xe`（Intel）、`amdgpu`、`nouveau`、`vc4`（Raspberry Pi）、`rockchipdrm`、`imx-drm`、`mediatek-drm`、`tegra`。
- NVIDIA 專有驅動需要 `nvidia-drm.modeset=1` 才會提供 KMS；Jetson 的顯示堆疊會依 JetPack 版本而異，請以官方文件為準。相關：[[NVIDIA_Jetson_reference]]、[[yocto_reference]]。

## 9. 使用者空間生態

```mermaid
flowchart TB
    APP["應用程式 / 媒體播放器"] --> WL["Wayland compositor<br/>(Weston / sway / mutter / KWin)"]
    APP --> SDL["SDL2 KMSDRM / Qt EGLFS /<br/>GStreamer kmssink"]
    WL --> LIBDRM["libdrm"]
    SDL --> LIBDRM
    WL --> GBM["GBM + EGL / Vulkan"]
    GBM --> LIBDRM
    LIBDRM --> KERNEL["/dev/dri/cardN → DRM/KMS 核心"]
```

- 桌面：Wayland compositor 本身就是 DRM master；X.org 用 `modesetting` DDX。
- 嵌入式／kiosk：不跑桌面，直接用 KMS（SDL2 KMSDRM、Qt EGLFS、GStreamer `kmssink`、`kmscube`）。
- FFmpeg：`AV_HWDEVICE_TYPE_DRM`、`AVDRMFrameDescriptor`（描述 dma-buf 的 layer／plane／modifier）、`-f kmsgrab`（擷取畫面）。
- 相關：[[SDL_使用EGL]]、[[EGLImage]]、[[nveglglessink]]、[[nv3dsink]]、[[NvEglRenderer與GPU記憶體渲染]]、[[gstreamer_command]]。

## 10. 零複製：解碼 → 顯示

```mermaid
flowchart LR
    DEC["硬體解碼器<br/>(V4L2 / VAAPI / NVDEC)"] -->|"輸出 NV12 緩衝區"| EXP["匯出 dma-buf fd<br/>(VIDIOC_EXPBUF)"]
    EXP --> IMP["drmPrimeFDToHandle"]
    IMP --> ADD["drmModeAddFB2<br/>(NV12, pitch, offset)"]
    ADD --> COMMIT["Atomic commit<br/>到 Overlay Plane"]
    COMMIT --> OUT["螢幕"]
```

重點檢查清單：

1. 解碼器輸出的 **pixel format** 是否在 plane 的 `IN_FORMATS` 內（NV12／P010／帶 modifier）。
2. 緩衝區的 **pitch 與 offset** 要填對（UV 平面的 offset 常是 `pitch * 對齊後高度`，不要自己猜，用解碼器回報的值）。
3. 記憶體屬性：顯示控制器可能要求**實體連續**或限定位址範圍，否則 atomic check 失敗。
4. 同步：解碼完成前不可掃描 → 使用 `IN_FENCE_FD` 或確保 dequeue 後才 commit。
5. 緩衝區生命週期：commit 完成事件到來前，不可把該緩衝區還給解碼器重用。

相關：[[V4L2M2M]]、[[v4l2_format]]、[[NvBufSurface]]、[[Multimedia_API_手刻ffmpeg_nvidia_hardware_decode]]。

## 11. 實作範例（libdrm，C 語言）

> 只用 C 標準函式庫的基本功能（`printf`、`mmap`、`open`）與 libdrm，不依賴 C++ STL。
> 編譯：`gcc modeset.c -o modeset $(pkg-config --cflags --libs libdrm)`
> 執行：**切到純文字 TTY**（Ctrl+Alt+F3），並確保使用者在 `video` 群組或使用 sudo；桌面環境執行中會因為 DRM master 被佔用而失敗。

### 範例 A：Legacy modeset（dumb buffer）

依功能分為：**標頭與結構 → 緩衝區 → 輸出選擇 → 主流程**。

#### A-1 標頭與結構

```c
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <xf86drm.h>
#include <xf86drmMode.h>
#include <drm_fourcc.h>

/* 一塊 dumb buffer 的所有資訊：
 * handle  : GEM handle（只在這個 DRM fd 內有效）
 * fb_id   : 向 KMS 註冊後得到的 framebuffer id
 * pitch   : 每一列實際佔用的位元組數（可能大於 w*4，繪圖時必須用 pitch）
 * map     : CPU 可寫的映射位址 */
struct dumb_buf {
    uint32_t handle, fb_id, pitch, w, h;
    uint64_t size;
    uint8_t *map;
};
```

#### A-2 緩衝區：建立、繪圖、釋放

```c
/* 建立 dumb buffer → 註冊為 framebuffer → mmap 給 CPU 寫
 * 回傳 0 成功、-1 失敗（失敗時會自行清理已配置的資源） */
static int dumb_create(int fd, struct dumb_buf *b, uint32_t w, uint32_t h)
{
    /* 1) 請核心配置：32 bpp 對應 XRGB8888（每像素 4 位元組） */
    struct drm_mode_create_dumb creq = { .width = w, .height = h, .bpp = 32 };
    if (drmIoctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &creq))
        return -1;

    b->w = w; b->h = h;
    b->handle = creq.handle;
    b->pitch  = creq.pitch;   /* 核心依硬體對齊需求決定 */
    b->size   = creq.size;

    /* 2) 註冊成 framebuffer；單平面格式只用第 0 組 handle/pitch/offset */
    uint32_t handles[4] = { creq.handle };
    uint32_t pitches[4] = { creq.pitch };
    uint32_t offsets[4] = { 0 };
    if (drmModeAddFB2(fd, w, h, DRM_FORMAT_XRGB8888,
                      handles, pitches, offsets, &b->fb_id, 0))
        goto err_destroy;

    /* 3) 取得 mmap 用的 fake offset，再 mmap 到使用者空間 */
    struct drm_mode_map_dumb mreq = { .handle = creq.handle };
    if (drmIoctl(fd, DRM_IOCTL_MODE_MAP_DUMB, &mreq))
        goto err_fb;
    void *m = mmap(NULL, creq.size, PROT_READ | PROT_WRITE,
                   MAP_SHARED, fd, mreq.offset);
    if (m == MAP_FAILED)
        goto err_fb;
    b->map = (uint8_t *)m;
    return 0;

err_fb:
    drmModeRmFB(fd, b->fb_id);
err_destroy: {
        struct drm_mode_destroy_dumb d = { .handle = creq.handle };
        drmIoctl(fd, DRM_IOCTL_MODE_DESTROY_DUMB, &d);
    }
    return -1;
}

/* 釋放順序：取消映射 → 移除 FB → 銷毀 GEM 物件 */
static void dumb_destroy(int fd, struct dumb_buf *b)
{
    munmap(b->map, b->size);
    drmModeRmFB(fd, b->fb_id);
    struct drm_mode_destroy_dumb d = { .handle = b->handle };
    drmIoctl(fd, DRM_IOCTL_MODE_DESTROY_DUMB, &d);
}

/* 填漸層圖：R 隨 x 變化、G 隨 y 變化、B 隨 t（時間）變化
 * 每列起點必須用 y * pitch 計算，不能用 y * w * 4 */
static void fill_pattern(struct dumb_buf *b, uint32_t t)
{
    for (uint32_t y = 0; y < b->h; y++) {
        uint32_t *row = (uint32_t *)(b->map + (uint64_t)y * b->pitch);
        for (uint32_t x = 0; x < b->w; x++) {
            uint32_t r = x * 255 / b->w;
            uint32_t g = y * 255 / b->h;
            uint32_t bl = (t * 4) & 0xFF;
            row[x] = (r << 16) | (g << 8) | bl;   /* XRGB8888 */
        }
    }
}
```

#### A-3 輸出選擇：找 connector 與 CRTC

```c
/* 找第一個「已連接且有 mode」的 connector，並決定要用哪個 CRTC。
 * 簡化：未檢查該 CRTC 是否已被其他 connector 佔用，多螢幕請自行擴充。 */
static int pick_output(int fd, drmModeRes *res,
                       drmModeConnector **out_conn, uint32_t *out_crtc)
{
    for (int i = 0; i < res->count_connectors; i++) {
        drmModeConnector *c = drmModeGetConnector(fd, res->connectors[i]);
        if (!c) continue;
        if (c->connection != DRM_MODE_CONNECTED || c->count_modes == 0) {
            drmModeFreeConnector(c);
            continue;
        }

        uint32_t crtc = 0;

        /* 方案 1：沿用目前 connector 已綁定的 encoder → CRTC（不會閃爍） */
        if (c->encoder_id) {
            drmModeEncoder *e = drmModeGetEncoder(fd, c->encoder_id);
            if (e) { crtc = e->crtc_id; drmModeFreeEncoder(e); }
        }

        /* 方案 2：逐一檢查此 connector 可用的 encoder，
         * 用 possible_crtcs 位元遮罩找出可接的 CRTC */
        for (int k = 0; !crtc && k < c->count_encoders; k++) {
            drmModeEncoder *e = drmModeGetEncoder(fd, c->encoders[k]);
            if (!e) continue;
            for (int j = 0; j < res->count_crtcs; j++) {
                if (e->possible_crtcs & (1u << j)) { crtc = res->crtcs[j]; break; }
            }
            drmModeFreeEncoder(e);
        }

        if (crtc) { *out_conn = c; *out_crtc = crtc; return 0; }
        drmModeFreeConnector(c);
    }
    return -1;
}
```

#### A-4 主流程

```c
int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "/dev/dri/card0";
    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) { perror("open"); return 1; }

    drmModeRes *res = drmModeGetResources(fd);   /* 列舉 connector/crtc/encoder/fb */
    if (!res) { fprintf(stderr, "no KMS resources\n"); return 1; }

    drmModeConnector *conn; uint32_t crtc_id;
    if (pick_output(fd, res, &conn, &crtc_id)) {
        fprintf(stderr, "no connected output\n");
        return 1;
    }

    /* 挑選 mode：優先 preferred，否則第一個 */
    drmModeModeInfo mode = conn->modes[0];
    for (int i = 0; i < conn->count_modes; i++)
        if (conn->modes[i].type & DRM_MODE_TYPE_PREFERRED) { mode = conn->modes[i]; break; }
    printf("mode: %s @ %u Hz\n", mode.name, mode.vrefresh);

    struct dumb_buf buf;
    if (dumb_create(fd, &buf, mode.hdisplay, mode.vdisplay)) {
        perror("dumb_create");
        return 1;
    }
    fill_pattern(&buf, 0);

    /* 先保存舊狀態，結束時還原終端機畫面 */
    drmModeCrtc *old = drmModeGetCrtc(fd, crtc_id);

    /* Legacy modeset：CRTC ← FB，輸出到 connector，使用 mode */
    if (drmModeSetCrtc(fd, crtc_id, buf.fb_id, 0, 0,
                       &conn->connector_id, 1, &mode)) {
        perror("drmModeSetCrtc (是否在 TTY？DRM master 是否被佔用？)");
    } else {
        sleep(5);
    }

    if (old) {
        drmModeSetCrtc(fd, old->crtc_id, old->buffer_id, old->x, old->y,
                       &conn->connector_id, 1, &old->mode);
        drmModeFreeCrtc(old);
    }
    dumb_destroy(fd, &buf);
    drmModeFreeConnector(conn);
    drmModeFreeResources(res);
    close(fd);
    return 0;
}
```

### 範例 B：Atomic modeset + 雙緩衝 page flip

在範例 A 的同一個檔案內**新增以下函式**，並把 `main` 中 `drmModeSetCrtc` 那段換成呼叫 `atomic_demo()`（需配置兩塊 `dumb_buf`）。額外需要 `#include <poll.h>`。

#### B-1 屬性查詢工具

```c
#include <poll.h>

/* 以「名稱」找出某個 KMS 物件的屬性 id 與目前值。
 * 迴圈條件使用 ret：找到後 ret 變 0 即停止。 */
static int get_prop(int fd, uint32_t obj, uint32_t type, const char *name,
                    uint32_t *id, uint64_t *val)
{
    drmModeObjectProperties *ps = drmModeObjectGetProperties(fd, obj, type);
    if (!ps) return -1;
    int ret = -1;
    for (uint32_t i = 0; ret && i < ps->count_props; i++) {
        drmModePropertyRes *p = drmModeGetProperty(fd, ps->props[i]);
        if (p && strcmp(p->name, name) == 0) {
            if (id)  *id  = p->prop_id;
            if (val) *val = ps->prop_values[i];
            ret = 0;
        }
        if (p) drmModeFreeProperty(p);
    }
    drmModeFreeObjectProperties(ps);
    return ret;
}

/* 將「物件.屬性 = 值」加入 atomic request。
 * 實務上建議事先快取 prop id，避免每次 commit 都重新查詢。 */
static int add_prop(drmModeAtomicReq *req, int fd, uint32_t obj,
                    uint32_t type, const char *name, uint64_t v)
{
    uint32_t id;
    if (get_prop(fd, obj, type, name, &id, NULL)) return -1;
    return drmModeAtomicAddProperty(req, obj, id, v) < 0 ? -1 : 0;
}
```

#### B-2 找 primary plane 與設定 plane

```c
/* 找「可接到指定 CRTC」且 type 為 PRIMARY 的 plane */
static uint32_t find_primary_plane(int fd, drmModeRes *res, uint32_t crtc_id)
{
    int idx = -1;
    for (int i = 0; i < res->count_crtcs; i++)
        if (res->crtcs[i] == crtc_id) idx = i;
    if (idx < 0) return 0;

    drmModePlaneRes *pr = drmModeGetPlaneResources(fd);  /* 需先開 UNIVERSAL_PLANES */
    if (!pr) return 0;

    uint32_t found = 0;
    for (uint32_t i = 0; !found && i < pr->count_planes; i++) {
        drmModePlane *pl = drmModeGetPlane(fd, pr->planes[i]);
        if (!pl) continue;
        uint64_t type = ~0ull;
        if ((pl->possible_crtcs & (1u << idx)) &&
            !get_prop(fd, pl->plane_id, DRM_MODE_OBJECT_PLANE, "type", NULL, &type) &&
            type == DRM_PLANE_TYPE_PRIMARY)
            found = pl->plane_id;
        drmModeFreePlane(pl);
    }
    drmModeFreePlaneResources(pr);
    return found;
}

/* 設定 plane：把整張 FB 原尺寸貼到 CRTC 左上角 */
static int queue_plane(drmModeAtomicReq *req, int fd, uint32_t plane,
                       uint32_t crtc, uint32_t fb, uint32_t w, uint32_t h)
{
#define P(name, v) \
    do { if (add_prop(req, fd, plane, DRM_MODE_OBJECT_PLANE, name, (v))) return -1; } while (0)
    P("FB_ID", fb);   P("CRTC_ID", crtc);
    P("SRC_X", 0);    P("SRC_Y", 0);
    P("SRC_W", (uint64_t)w << 16);          /* 16.16 固定小數 */
    P("SRC_H", (uint64_t)h << 16);
    P("CRTC_X", 0);   P("CRTC_Y", 0);
    P("CRTC_W", w);   P("CRTC_H", h);
#undef P
    return 0;
}
```

#### B-3 Atomic modeset 與 flip 迴圈

```c
/* flip 完成時由 drmHandleEvent 呼叫；把 pending 旗標清掉 */
static void on_flip(int fd, unsigned seq, unsigned sec, unsigned usec, void *user)
{
    (void)fd; (void)seq; (void)sec; (void)usec;
    *(int *)user = 0;
}

static int atomic_demo(int fd, drmModeRes *res, drmModeConnector *conn,
                       uint32_t crtc, drmModeModeInfo *mode,
                       struct dumb_buf bufs[2])
{
    /* 啟用 atomic（會連帶啟用 universal planes） */
    if (drmSetClientCap(fd, DRM_CLIENT_CAP_UNIVERSAL_PLANES, 1) ||
        drmSetClientCap(fd, DRM_CLIENT_CAP_ATOMIC, 1))
        return -1;

    uint32_t plane = find_primary_plane(fd, res, crtc);
    if (!plane) return -1;

    /* mode 需包成 property blob 才能放進 MODE_ID */
    uint32_t blob = 0;
    if (drmModeCreatePropertyBlob(fd, mode, sizeof(*mode), &blob)) return -1;

    /* ---- (1) 第一次 commit：modeset ---- */
    drmModeAtomicReq *req = drmModeAtomicAlloc();
    int bad = 0;
    bad |= add_prop(req, fd, conn->connector_id, DRM_MODE_OBJECT_CONNECTOR, "CRTC_ID", crtc);
    bad |= add_prop(req, fd, crtc, DRM_MODE_OBJECT_CRTC, "MODE_ID", blob);
    bad |= add_prop(req, fd, crtc, DRM_MODE_OBJECT_CRTC, "ACTIVE", 1);
    bad |= queue_plane(req, fd, plane, crtc, bufs[0].fb_id, mode->hdisplay, mode->vdisplay);

    int ret = -1;
    if (!bad) {
        /* 先 TEST_ONLY 預檢；通過再真正套用 */
        ret = drmModeAtomicCommit(fd, req,
                  DRM_MODE_ATOMIC_ALLOW_MODESET | DRM_MODE_ATOMIC_TEST_ONLY, NULL);
        if (!ret)
            ret = drmModeAtomicCommit(fd, req, DRM_MODE_ATOMIC_ALLOW_MODESET, NULL);
    }
    drmModeAtomicFree(req);
    if (ret) { drmModeDestroyPropertyBlob(fd, blob); return -1; }

    /* ---- (2) 雙緩衝 flip：畫「後台」那塊，commit 切換 ---- */
    drmEventContext ev = { .version = 2, .page_flip_handler = on_flip };
    for (uint32_t n = 1; n <= 120; n++) {
        struct dumb_buf *back = &bufs[n & 1];
        fill_pattern(back, n);

        req = drmModeAtomicAlloc();
        int pending = 1;
        if (queue_plane(req, fd, plane, crtc, back->fb_id,
                        mode->hdisplay, mode->vdisplay) == 0)
            ret = drmModeAtomicCommit(fd, req,
                      DRM_MODE_PAGE_FLIP_EVENT | DRM_MODE_ATOMIC_NONBLOCK, &pending);
        else
            ret = -1;
        drmModeAtomicFree(req);
        if (ret) break;

        /* 等待 vblank 後的 flip 完成事件，之後才能重畫另一塊 */
        struct pollfd pfd = { .fd = fd, .events = POLLIN };
        while (pending) {
            if (poll(&pfd, 1, -1) < 0) break;
            drmHandleEvent(fd, &ev);
        }
    }
    drmModeDestroyPropertyBlob(fd, blob);
    return ret;
}
```

> [!tip] 範例要點
> - 每次 flip 只更新 plane 的 `FB_ID`，其餘屬性維持上次狀態。
> - 沒有 `ALLOW_MODESET` 的 commit 不得更動 mode，因此能保證畫面不閃爍。
> - 結束時別忘了把 CRTC 還原或 `ACTIVE=0`，否則 TTY 可能維持黑屏。

## 12. 除錯工具

| 工具／路徑 | 用途 |
|---|---|
| `modetest -c` / `-p` / `-e` | 列出 connector／plane（含格式）／encoder |
| `modetest -s <conn>:1920x1080` | 快速測試 modeset（顯示彩條） |
| `drm_info` | 以樹狀列出所有 KMS 物件與屬性 |
| `kmscube` | 驗證 GBM + EGL + KMS 全鏈路 |
| `/sys/class/drm/card0-HDMI-A-1/{status,modes,edid}` | 連線狀態、mode 清單、EDID |
| `/sys/kernel/debug/dri/0/state` | 目前 atomic 狀態（需 root，掛載 debugfs） |
| `drm.debug=0x1e`（開機參數）或 `/sys/module/drm/parameters/debug` | 開啟核心 DRM 日誌：driver(0x02)、kms(0x04)、prime(0x08)、atomic(0x10) |
| `edid-decode` | 解析 EDID |
| IGT GPU Tools | 核心 KMS 自動化測試 |

## 13. 常見問題

- **`drmModeSetCrtc` 回傳 `EACCES`／`EBUSY`**：DRM master 被 compositor 佔用 → 切 TTY，或停止顯示管理員。
- **`open("/dev/dri/card0")` 權限不足**：加入 `video` 群組，或透過 seatd／logind。
- **atomic commit 回傳 `EINVAL`**：用 `TEST_ONLY` 搭配 `drm.debug=0x14` 看核心拒絕原因（常見：格式不支援、縮放超限、頻寬不足、plane 與 CRTC 不相容）。
- **畫面撕裂**：確認使用 page flip 而非直接寫掃描中的 FB；必要時才啟用 `PAGE_FLIP_ASYNC`。
- **畫面顏色錯誤**：確認 `XRGB8888` 的位元組順序（記憶體為 B,G,R,X 的 little-endian）與 YUV 色彩空間。
- **NVIDIA 沒有 `/dev/dri/card*` 或無法 modeset**：確認載入 `nvidia_drm modeset=1`。
- **多螢幕**：每個 connector 需要不同的 CRTC，要檢查 `possible_crtcs` 與頻寬。

## 14. 術語對照（英／日）

| English | 繁中 | 日本語 |
|---|---|---|
| Kernel Mode Setting | 核心模式設定 | カーネルモード設定 |
| Framebuffer | 畫面緩衝區 | フレームバッファ |
| Plane | 圖層 | プレーン |
| Connector | 連接器（輸出埠） | コネクタ |
| Page flip | 換頁（緩衝區切換） | ページフリップ |
| Vertical blanking | 垂直消隱 | 垂直帰線期間 |
| Atomic commit | 原子提交 | アトミックコミット |
| Hotplug | 熱插拔 | ホットプラグ |

## 15. 相關筆記

- 緩衝區共享：[[DRM_PRIME]]、[[drm_h標頭檔解析]]、[[使用者空間中的DMA-BUF]]
- EGL 與顯示：[[EGLImage]]、[[EGLStream]]、[[SDL_使用EGL]]
- 解碼與 V4L2：[[V4L2M2M]]、[[v4l2_format]]
- 暫存器存取背景：[[MMIO]]
- 平台：[[NVIDIA_Jetson_reference]]、[[yocto_reference]]、[[linux]]
