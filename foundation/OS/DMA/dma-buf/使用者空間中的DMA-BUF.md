---
title: 使用者空間中的 DMA-BUF
source: https://eh5.me/zh-tw/blog/dmabuf-in-instance/
author: EHfive
published: 
created: 2026-11-04
description: 從使用者空間角度說明 DMA-BUF FD 如何達成零複製的影像共享，涵蓋 memfd 對照、DRM format modifier、Vulkan／EGL 與桌面應用。
categorization: foundation/OS/DMA
tags:
  - dma-buf
  - zero-copy
  - memfd
  - DRM-format-modifier
  - Vulkan
  - EGL
  - PipeWire
---

# 使用者空間中的 DMA-BUF

> 相關筆記：核心驅動面的系列整理見 [[dma-buf-系列整理]]｜EGL 匯入見 [[EGLImage]]｜配置入口見 [[dma-heap]]

## 一、TL;DR
- DMA-BUF 是使用者程序以**檔案（FD）**形式從核心引用、並可傳遞給其他程序或核心元件的儲存區域，**不一定位於 RAM**。
- 主要用途：在使用者空間以**零複製（zero-copy）**的方式，把硬體 A 的儲存區域傳給硬體 B，且兩者都能直接存取。例：把 Vulkan 的顯存區域匯出為 DMA-BUF，再匯入成 EGL／OpenGL 的儲存。

## 二、出現的領域
V4L2／DRM、Mesa、Vulkan、Wayland、GNOME／KDE。這些領域的共通點是**影像的渲染、顯示或接收**，而 DMA-BUF 的最大用處就是以更高效能共享、傳遞影像資料。

## 三、零複製
- 定義（引自維基百科）：電腦執行操作時，CPU 不需要先把資料從某處記憶體複製到另一個特定區域。
- 情境：A 產生影像、B 顯示影像，需把 A 的影像傳給 B。
- 為什麼要避免 `memcpy`：1920×1080、32 bit（RGBA）、60 Hz 的未壓縮影像，頻寬約 **475 MB/s**；4K（2160p）更是 4 倍。即使是現代桌面 CPU，這也是很大的負擔。

### memfd：同機器上最簡單的共享
- **A、B 同一程序**：位址空間共享，只需傳遞資料位址並確保不同時使用，不必複製。
- **A、B 不同程序**：需要檔案作為中介。**memfd** 是核心建立、以記憶體為後端的匿名檔案（FD），可用 `mmap` 映射進虛擬位址空間，因此在 A、B 之間傳遞 memfd 即可零複製共享。
- FD 的傳遞方式：socket 的 `SCM_RIGHTS` 訊息、`pidfd_getfd`、D-Bus 等 IPC 通道。

#### 示例：用 `/proc/[PID]/fd/[FD]` 傳遞 memfd

```c
// exporter.c：建立 memfd、寫入字串並印出路徑
#define _GNU_SOURCE
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>
#define LEN 1024

int main(void)
{
    int fd = memfd_create("image", 0);                        // 建立以記憶體為後端的匿名檔案
    ftruncate(fd, LEN);                                       // 設定大小
    void *data = mmap(NULL, LEN, PROT_WRITE, MAP_SHARED, fd, 0);
    sprintf(data, "Hello World!\n");                          // 寫入資料
    printf("/proc/%d/fd/%d\n", getpid(), fd);                 // 其他程序可由此路徑開啟
    pause();                                                  // 保持程序存活
    return 0;
}
```

```c
// importer.c：開啟另一個程序的 FD 並讀取
int main(int argc, char *argv[])
{
    int fd = open(argv[1], O_RDWR);                           // argv[1] = /proc/<PID>/fd/<FD>
    void *data = mmap(NULL, LEN, PROT_READ, MAP_SHARED, fd, 0);
    printf("%s", (char *)data);
    return 0;
}
```

```bash
gcc -o exporter exporter.c && ./exporter    # 印出 /proc/123456/fd/3
./importer /proc/123456/fd/3                # Hello World!
```

## 四、DMA-BUF FD
在使用者空間，DMA-BUF 的形式就是 FD，因此與 memfd 有相似性質：可像其他 FD 一樣傳遞，視實作也可 `mmap`。

| 差異 | memfd | DMA-BUF FD |
|---|---|---|
| 建立者 | 使用者可自行 `memfd_create` | **不能由使用者建立**，是核心模組對儲存區域的抽象引用 |
| 取得方式 | 系統呼叫 | 只能透過核心模組提供的 `ioctl` 或檔案介面匯出、匯入 |
| 儲存後端 | RAM | 可位於顯存、RAM 或硬體專屬儲存，**對使用者不透明** |
| 資料傳遞 | 以 `mmap` 共享同一塊記憶體 | 不一定經過 DMA，也可能由 CPU 傳遞 |

- 通常只有 DRM、V4L2 等圖形相關核心模組會提供匯出／匯入介面，滿足高效能零複製傳遞影像的需求。
- 使用者可把模組 A 匯出的 DMA-BUF FD 匯入模組 B 或 A 自身，在這過程中，使用者扮演的只是**路由**。

## 五、圖形 API 中的 DMA-BUF

### 背景
Wayland 需要在使用者空間共享螢幕或視窗內容，DMA-BUF 在桌面軟體的應用因此展開。作者的出發點是自己寫的 **pw-capture**：用 Vulkan 與 EGL／GLX API 匯出 DMA-BUF FD 影像串流，傳給 PipeWire。

### Vulkan 與 OpenGL 的關係
- `VkImage` 有寬、高、層數、像素格式等屬性，並連結 `VkMemory` 作為儲存；`VkMemory` 可選擇性地**匯出為 DMA-BUF FD**，也可從 DMA-BUF FD **匯入**成 `VkImage` 的儲存。
- OpenGL 類似，只是從 Texture 匯出匯入，而且需要 EGL 等中間層（X11 用 GLX、Wayland 用 EGL、Windows 用 WGL）。
- 如此即可利用 FD 可分享的性質，在**跨程序、跨 API** 間傳輸與共享影像儲存。

### DRM format modifier
使用 Vulkan／OpenGL 時，通常不直接用核心介面，而是廠商實作的圖形 API，因此除了匯出匯入，還需要提供或取得像素格式、尺寸等**元資訊**。

**DRM format modifier** 是更底層、用來描述 DMA-BUF 像素結構的 **64-bit 整數描述符**：

| 值 | 意義 |
|---|---|
| `DRM_FORMAT_MOD_LINEAR`（`0x0`） | **線性排列**：從第一行到最後一行依序排放，以 `x + y * 列寬` 定址 |
| 廠商自訂（Intel、AMD 等） | 私有、可能效能更佳的像素排列，各自使用不同的 64-bit 整數 |
| `DRM_FORMAT_MOD_INVALID` | 私有但不需區分的排列 |

- 通常只有 **LINEAR** 的資料能被使用者直接解析，其他格式只能由使用者中轉匯出匯入。

### API 擴充

| API | 擴充 | 用途 |
|---|---|---|
| Vulkan | `VK_EXT_external_memory_dma_buf` | 匯入／匯出 DMA-BUF FD |
| Vulkan | `VK_EXT_image_drm_format_modifier` | 查詢特定影像格式支援的 modifier，匯入時使用正確格式 |
| EGL | `EGL_EXT_image_dma_buf_import` / `EGL_EXT_image_dma_buf_export` | 驅動實作 DMA-BUF FD 匯入、匯出，參見 [[EGLImage]] |

## 六、利用情況

| 領域 | 用法 |
|---|---|
| 桌面環境（KDE、GNOME 的 Wayland） | 螢幕／視窗共享。最通行的是 **XDG Desktop Portal**，使用者程式呼叫 `org.freedesktop.portal.ScreenCast` 取得螢幕或視窗的 DMA-BUF FD |
| PipeWire | 影音資料交換中心；影像支援依賴 DRM format modifier 的 DMA-BUF 共享。XDG Desktop Portal 的螢幕共享與攝影機介面都以 PipeWire 為後端 |
| VA-API | 硬體影片編解碼加速 API，可選擇以 DMA-BUF 作為編碼輸入；螢幕錄製可先匯出為 DMA-BUF FD 再匯入編碼，減少傳輸損耗 |
| GStreamer | 支援以 DMA-BUF 作為影片儲存格式（`video/x-raw(memory:DMABuf)`），只要外掛支援即可。例：`pipewiresrc` + `glimagesink` 以 EGL／OpenGL 零複製顯示 PipeWire 的 DMA-BUF 影片源；配合 VA-API 外掛可做高效能錄製編碼 |

## 七、總結
- DMA-BUF 已是使用者空間 Linux **影像共享的通行證**；現在與可預見的影像共享應用，都應該且需要使用它。
- 核心驅動如何配置與匯出 dma-buf，見 [[dma-buf-系列整理]]；現行的使用者空間配置入口是 [[dma-heap]]。
