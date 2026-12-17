---
title: dma-buf 由淺入深(六)—— begin / end cpu_access
source: https://blog.csdn.net/hexiaolong2009/article/details/102596825
author: hexiaolong2009
published: 2019-11-26
created: 2026-11-04
description: 說明 CPU 與 DMA 之間的 Cache 一致性問題，以及 dma-buf 的 begin／end cpu_access 與 DMA_BUF_IOCTL_SYNC 的用法與適用時機。
categorization: foundation/OS/DMA
tags:
  - dma-buf
  - cache-coherency
  - begin_cpu_access
  - DMA_BUF_IOCTL_SYNC
  - Linux-kernel
---

# dma-buf 由淺入深(六)—— begin / end cpu_access

> 系列導覽：上一篇 [[dma-buf_由淺入深(五)——_File_dma-buf_fd_傳輸]]｜下一篇 [[dma-buf_由淺入深(七)——_alloc_page_版本_dma_buf_begin_cpu_access_dma_bidirectional]]｜整合版 [[dma-buf-系列整理]]

## 一、Cache 一致性

### 問題
- CPU 存取記憶體會經過 **Cache**；DMA 外設則**直接存取 DDR**。
- 因此會有 Cache 一致性問題：DMA 已把 DDR 的資料改寫，CPU 卻仍在讀 Cache 裡的舊資料。
- 只有**CPU 參與存取**時才會發生。若 dma-buf 自始至終只由單一硬體（只有 CPU 或只有 DMA）存取，就沒有問題。
- 若記憶體本身是 **uncached（一致性記憶體）**，或以 coherent 方式配置，CPU 不經 Cache 直接存取 DDR，同樣沒有問題。
- 延伸閱讀：宋寶華〈關於 DMA ZONE 和 dma alloc coherent 若干誤解的徹底澄清〉。

## 二、為什麼 map／unmap 還不夠，需要 begin／end
第三篇的 `dma_buf_map_attachment()` 已會同步 Cache，但它通常用 `dma_map_{single,sg}` 這種**串流 DMA 映射**，特點是同步只做一次：
- dma map 時做一次 **Cache Flush**；
- dma unmap 時做一次 **Cache Invalidate**；
- 中間期間**不保證** Cache 與 DDR 一致。

若 CPU 在 map 與 unmap 之間又存取這塊記憶體，就可能讀到舊資料。通常不會是 DMA 傳輸進行中才被 CPU 存取，而是在 **DMA 傳輸前**或**傳輸後**、但仍處於 map 與 unmap 之間。

| 範例 | 時機 | 說明 |
|---|---|---|
| 網卡驅動（核心文件 DMA-API-HOWTO.txt） | DMA 傳輸**後** | 先 `dma_map_single()` 映射接收緩衝區並發起傳輸；中斷中 CPU 讀封包頭檢查資料有效性，有效才 `dma_unmap_single()`，無效則丟棄並繼續等待 |
| SPI 屏（RGB565） | DMA 傳輸**前** | 螢幕要求先送高 8 bit，而 SoC 的 SPI DMA 只能以 byte 由低位址往高位址送，順序相反；因此送出前 CPU 要先交換位元組順序。DRM GEM 拿到 GPU 繪製好的 buffer 後先 `dma_map_single()`，CRTC 驅動讓 CPU 交換位元組後才送 SPI DMA，完成後再 unmap |

解法：CPU 存取前先把 DDR 資料同步進 Cache（**Invalidate**）；CPU 存取結束後把 Cache 資料回寫 DDR（**Flush**），讓 DMA 拿到最新資料。這就是 dma-buf 預留 `{begin,end}_cpu_access` 的原因。

## 三、Kernel API

| API | 對應 `dma_buf_ops` |
|---|---|
| `dma_buf_begin_cpu_access()` | `begin_cpu_access` |
| `dma_buf_end_cpu_access()` | `end_cpu_access` |

通常以串流 DMA 介面實作 Cache 同步：

| 時機 | 介面 | 效果 |
|---|---|---|
| CPU 存取前 | `dma_sync_single_for_cpu()` / `dma_sync_sg_for_cpu()` | **Invalidate** Cache，CPU 重新從 DDR 載入最新資料 |
| CPU 存取後 | `dma_sync_single_for_device()` / `dma_sync_sg_for_device()` | **Flush** Cache，回寫 DDR，讓 DMA 讀到正確資料 |

延伸閱讀：wowotech 翻譯的《Dynamic DMA mapping Guide》。

## 四、User API
考慮到 `mmap()`，dma-buf 也提供 userspace 同步介面：`ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync)`。`struct dma_buf_sync` 的 `flags` 指明是 **START／END**、**READ／WRITE／RW**。

```c
struct dma_buf_sync sync = { 0 };

sync.flags = DMA_BUF_SYNC_RW | DMA_BUF_SYNC_START;   // 開始 CPU 存取
ioctl(dmabuf_fd, DMA_BUF_IOCTL_SYNC, &sync);

// 執行 CPU 存取，例如 memset() ...

sync.flags = DMA_BUF_SYNC_RW | DMA_BUF_SYNC_END;     // 結束 CPU 存取
ioctl(dmabuf_fd, DMA_BUF_IOCTL_SYNC, &sync);
```

## 五、範例
僅示範 API 呼叫方式，未考慮真實場景的可靠性。

### exporter（exporter-sync.c）
基於第四篇示例一的 `exporter-fd.c`，新增兩個回呼：

```c
static int exporter_begin_cpu_access(struct dma_buf *dmabuf, enum dma_data_direction dir)
{
    dma_addr_t dma_addr = virt_to_phys(dmabuf->priv);
    dma_sync_single_for_cpu(NULL, dma_addr, PAGE_SIZE, dir);      // Invalidate
    return 0;
}

static int exporter_end_cpu_access(struct dma_buf *dmabuf, enum dma_data_direction dir)
{
    dma_addr_t dma_addr = virt_to_phys(dmabuf->priv);
    dma_sync_single_for_device(NULL, dma_addr, PAGE_SIZE, dir);   // Flush
    return 0;
}

static const struct dma_buf_ops exp_dmabuf_ops = {
    /* ... */
    .begin_cpu_access = exporter_begin_cpu_access,
    .end_cpu_access   = exporter_end_cpu_access,
};
```

### importer（importer-sync.c）
把原本的 kmap／vmap 操作包進 begin／end 之間：

```c
dma_buf_begin_cpu_access(dmabuf, DMA_FROM_DEVICE);

vaddr = dma_buf_kmap(dmabuf, 0);
pr_info("read from dmabuf kmap: %s\n", (char *)vaddr);
dma_buf_kunmap(dmabuf, 0, vaddr);

vaddr = dma_buf_vmap(dmabuf);
pr_info("read from dmabuf vmap: %s\n", (char *)vaddr);
dma_buf_vunmap(dmabuf, vaddr);

dma_buf_end_cpu_access(dmabuf, DMA_FROM_DEVICE);
```

### userspace（dmabuf_sync.c）
把 `mmap()` 的讀取放在 `SYNC_START` 與 `SYNC_END` 之間：

```c
sync.flags = DMA_BUF_SYNC_READ | DMA_BUF_SYNC_START;
ioctl(dmabuf_fd, DMA_BUF_IOCTL_SYNC, &sync);

char *str = mmap(NULL, 4096, PROT_READ, MAP_SHARED, dmabuf_fd, 0);
printf("read from dmabuf mmap: %s\n", str);

sync.flags = DMA_BUF_SYNC_READ | DMA_BUF_SYNC_END;
ioctl(dmabuf_fd, DMA_BUF_IOCTL_SYNC, &sync);
```

### 執行

```bash
insmod /lib/modules/4.14.143/kernel/drivers/dma-buf/exporter-sync.ko
insmod /lib/modules/4.14.143/kernel/drivers/dma-buf/importer-sync.ko
./dmabuf_sync
```

輸出與之前沒有差別（`hello world!`），因為本例沒有真實的 DMA 硬體，只示範呼叫方式。環境：核心 4.14.143，範例原始碼 sample-code/dma-buf/07。

## 六、重點總結
- 只有在 **DMA map／unmap 期間 CPU 又要存取記憶體**時，才需要 begin／end。
- `{begin,end}_cpu_access` 實際上是 `dma_sync_*()` 介面的封裝，目的是 invalidate 或 flush Cache。
- Userspace 以 `DMA_BUF_IOCTL_SYNC` 觸發 begin／end。
- 使用 uncached heap（見 [[dma-heap]]）可省略同步，但 CPU 存取會變慢。

## 參考資料
- wowotech：Dynamic DMA mapping Guide
- user space：`linux-5.0/tools/testing/selftests/android/ion/ionmap_test.c`
- kernel space：`linux-4.14/drivers/gpu/drm/tinydrm/mipi-dbi.c`
