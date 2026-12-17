---
title: dma-heap（DMA-BUF Heaps）詳細說明
source: 
author: 
published: 
created: 2026-11-03
description: Linux 5.6 起取代 ION 的使用者空間 DMA 緩衝區配置框架，以 dma-buf fd 在 CPU／RGA／VPU／GPU 間共享並達成零複製。
categorization: foundation/OS/DMA
tags:
  - dma-heap
  - dma-buf
  - CMA
  - zero-copy
  - Linux-kernel
  - RK3588
  - RGA
  - embedded-memory
---

# dma-heap（DMA-BUF Heaps）

## 一、概念

- **dma-heap** 是 Linux 核心 **5.6** 起提供的使用者空間記憶體配置框架。
- 從 `/dev/dma_heap/*` 配置出 **實體連續** 或 **可被裝置共享** 的緩衝區，並以 **dma-buf fd** 傳遞，在 CPU、GPU、RGA、VPU、ISP、Display 之間達成 **零複製（zero-copy）**。
- 用來取代舊的 **ION allocator**（Android 早期使用，已移出 mainline），參見 [[dma-buf 由浅入深(八)—— ION 简化版_dma ion]]。
- dma-heap 負責「配置」，跨裝置共享與同步則由 dma-buf 負責，詳見 [[使用者空間中的DMA-BUF]]。

## 二、為什麼需要它

| 問題 | dma-heap 的解法 |
|---|---|
| RGA、VPU 等加速器需要**實體連續**記憶體，`malloc` 做不到 | 從 CMA 或 system heap 配置，核心保證 DMA 可存取 |
| 裝置間傳資料要 `memcpy`，浪費頻寬 | 以 fd 傳遞同一塊 buffer，各裝置自行 attach／map |
| ION 介面混亂、缺乏統一權限管理 | 每個 heap 一個字元裝置，可用檔案權限（udev）控制 |

## 三、常見 heap 種類

位於 `/dev/dma_heap/`：

| 裝置節點                | 說明                                        | 特性                     |
| ------------------- | ----------------------------------------- | ---------------------- |
| `system`            | 一般系統記憶體（page 分散）                          | 不連續，需 IOMMU 才能給裝置使用    |
| `system-uncached`   | 同上，但**不經 CPU cache**                      | CPU 存取較慢，免做 cache sync |
| `cma` / `linux,cma` | 從 **CMA（Contiguous Memory Allocator）** 配置 | **實體連續**，適合無 IOMMU 的裝置 |
| `cma-uncached`      | CMA + uncached                            | 同上，免 cache 同步          |

## 四、運作流程

```text
open("/dev/dma_heap/cma")    -> 取得 heap 的 fd
ioctl(DMA_HEAP_IOCTL_ALLOC)  -> 配置 buffer，回傳 dma-buf fd
mmap(fd)                     -> CPU 取得虛擬位址
DMA_BUF_IOCTL_SYNC           -> CPU 存取前後同步 cache
把 fd 傳給 RGA / VPU / GPU   -> 各裝置 attach + map_attachment
close(fd) + munmap           -> 參考計數歸零後釋放
```

- 虛擬位址與 mmap 的背景可參考 [[Linux行程虛擬位址空間佈局]]、[[page_fault]]。

## 五、C 範例程式碼

只使用 Linux syscall，不依賴 C++ 標準函式庫，依功能分為四個部分。

### 1. 標頭與結構

```c
#include <fcntl.h>          // open
#include <unistd.h>         // close
#include <sys/ioctl.h>      // ioctl
#include <sys/mman.h>       // mmap, munmap
#include <linux/dma-heap.h> // dma_heap_allocation_data, DMA_HEAP_IOCTL_ALLOC
#include <linux/dma-buf.h>  // dma_buf_sync, DMA_BUF_IOCTL_SYNC
#include <string.h>         // memset
#include <stdio.h>
```

```c
struct dma_heap_allocation_data {
    __u64 len;        // 要配置的大小 (bytes)
    __u32 fd;         // [輸出] 回傳的 dma-buf fd
    __u32 fd_flags;   // 對 fd 的旗標，通常 O_RDWR | O_CLOEXEC
    __u64 heap_flags; // 保留，必須為 0
};
```

### 2. 配置 buffer

```c
/*
 * 功能：從指定 heap 配置一塊 dma-buf
 * 參數：heap_path 例如 "/dev/dma_heap/cma"
 *       size      需要的位元組數（核心會對齊到 page size）
 * 回傳：成功回傳 dma-buf fd，失敗回傳 -1
 */
int dma_heap_alloc(const char *heap_path, size_t size)
{
    int heap_fd = open(heap_path, O_RDONLY | O_CLOEXEC);
    if (heap_fd < 0) {
        perror("open heap");
        return -1;
    }

    struct dma_heap_allocation_data data;
    memset(&data, 0, sizeof(data));      // heap_flags 必須為 0，先整塊清零
    data.len      = size;
    data.fd_flags = O_RDWR | O_CLOEXEC;  // 之後 mmap 需要可讀寫

    int ret = ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &data);
    close(heap_fd);                      // 配置完即可關閉 heap fd，不影響 buffer
    if (ret < 0) {
        perror("DMA_HEAP_IOCTL_ALLOC");
        return -1;
    }
    return (int)data.fd;                 // 此 fd 即為 dma-buf
}
```

### 3. CPU 存取（mmap + cache 同步）

```c
/* 功能：把 dma-buf 映射到使用者空間，CPU 才能讀寫 */
void *dma_buf_map(int fd, size_t size)
{
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    return (p == MAP_FAILED) ? NULL : p;
}

/*
 * 功能：通知核心 CPU 存取的開始／結束，處理 cache coherency
 * flags：DMA_BUF_SYNC_START 或 DMA_BUF_SYNC_END，
 *        搭配 DMA_BUF_SYNC_READ / WRITE / RW
 */
int dma_buf_sync(int fd, __u64 flags)
{
    struct dma_buf_sync sync;
    sync.flags = flags;
    return ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
}
```

### 4. 使用範例

```c
int main(void)
{
    const size_t size = 1920 * 1080 * 3 / 2;   // NV12 1080p

    int fd = dma_heap_alloc("/dev/dma_heap/cma", size);
    if (fd < 0) return 1;

    unsigned char *va = dma_buf_map(fd, size);
    if (!va) { close(fd); return 1; }

    // CPU 寫入前通知開始（cached heap 才需要）
    dma_buf_sync(fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    memset(va, 0x80, size);
    // 寫入後通知結束，核心會 flush cache，裝置才讀得到最新資料
    dma_buf_sync(fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

    // 這裡把 fd 交給 RGA / MPP / GPU（例如 RGA 的 importbuffer_fd）
    printf("dma-buf fd = %d\n", fd);

    munmap(va, size);
    close(fd);
    return 0;
}
```

## 六、重點觀念與常見陷阱

1. **cached vs uncached**
   - `cma`（cached）：CPU 存取快，但存取必須以 `DMA_BUF_IOCTL_SYNC` 包住，否則裝置可能讀到舊資料。
   - `cma-uncached`：免同步，但 CPU 逐位元組讀寫很慢，不適合讓 CPU 做大量運算。
2. **fd 即所有權**：dma-buf 以參考計數管理，所有 fd（含被其他裝置 import 的）都關閉後才會釋放。
3. **CMA 大小有限**：由 kernel cmdline 或 device tree 的 `cma=` 決定，配置失敗多半是 CMA 池不足，用 `dmesg` 查看。
4. **權限**：`/dev/dma_heap/*` 預設通常只有 root 可開，需用 udev 規則或 `chmod` 開放給 `video` 等群組。
5. **對齊**：`len` 會向上對齊到 page size（4KB）；影像寬高也要考慮硬體對齊（RGA 常要求 stride 為 16 的倍數），對齊觀念見 [[C&CPP記憶體對齊]]。
6. **與 RGA 搭配**：用 `importbuffer_fd(fd, size)` 取得 handle，再以 `wrapbuffer_handle` 包成 `rga_buffer_t`，實際應用見 [[warpaffine]]。

## 七、除錯指令

```bash
ls -l /dev/dma_heap/                      # 查看可用的 heap
cat /sys/kernel/debug/dma_buf/bufinfo     # 查看目前所有 dma-buf（需 debugfs）
grep -i cma /proc/meminfo                 # CMA 總量與剩餘
dmesg | grep -i -E "cma|dma_heap"         # 配置失敗原因
```

## 八、與其他機制比較

| 機制 | 實體連續 | 跨裝置共享 | 備註 |
|---|---|---|---|
| `malloc` | ✗ | ✗ | 一般記憶體 |
| ION | ✓ | ✓ | 已淘汰 |
| **dma-heap** | ✓（cma） | ✓ | 現行標準 |
| DRM GEM / dumb buffer | ✓ | ✓（PRIME） | 偏顯示用途，見 [[DRM_PRIME]] |
| V4L2 `VIDIOC_EXPBUF` | 視驅動 | ✓ | 從 V4L2 匯出 dma-buf，見 [[V4L2M2M]] |

- 匯入 EGL／GLES 做零複製顯示可參考 [[EGLImage]]。
- NVIDIA 平台的對應概念可參考 [[NvBufSurfaceMemType]]。

## 九、英日用語（學習用）

- **heap**：堆，常說 *allocate from a heap*。
- **contiguous**：連續的，例：*physically contiguous memory*。
- **zero-copy**：零複製。
- 日文：**連続メモリ**（連續記憶體）、**共有バッファ**（共享緩衝區）、**キャッシュ同期**（cache 同步）。
