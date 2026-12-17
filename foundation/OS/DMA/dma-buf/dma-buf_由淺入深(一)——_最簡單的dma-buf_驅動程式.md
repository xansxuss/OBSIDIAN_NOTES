---
title: dma-buf 由淺入深(一)—— 最簡單的 dma-buf 驅動程式
source: https://blog.csdn.net/hexiaolong2009/article/details/102596744
author: hexiaolong2009
published:
created: 2026-11-04
description: 介紹 dma-buf 的歷史與 exporter／importer 概念，並以最小的 dummy 驅動示範撰寫 dma-buf 的三個步驟與必須實作的回呼。
categorization: foundation/OS/DMA
tags:
  - dma-buf
  - Linux-kernel
  - exporter
  - dma_buf_ops
  - kernel-module
---

# dma-buf 由淺入深(一)—— 最簡單的 dma-buf 驅動程式

> 系列導覽：下一篇 [[dma-buf_由淺入深(二)——_kmap___vmap_kmap()_vmap()_連續大記憶體]]｜整合版 [[dma-buf-系列整理]]

## 一、歷史
- 原型為 **shrbuf**：Samsung 的 Marek Szyprowski 於 2011 年 8 月首次提出，在三星平台的 V4L2 驅動中驗證 camera 與 display 的 buffer 共享。
- 當時各廠商的 buffer 共享實作五花八門，核心缺乏統一框架。Linaro 的 Sumit Semwal 以該 patch 為基礎重構，於 **2012 年 2 月**併入 **Linux 3.3**，是 dma-buf 的第一個正式版本。
- 之後廣泛用於多媒體驅動，尤其是 V4L2 與 DRM 子系統（第一個使用 dma-buf 的 DRM 分支為 drm-prime-dmabuf，參見 [[DRM_PRIME]]）。

## 二、概念
- dma-buf 為了解決**驅動之間 buffer 共享**而生，本質是 **buffer + file**：它既是一塊實體 buffer，也是一個 Linux file。buffer 是內容，file 是媒介，buffer 要靠 file 才能在不同驅動間流轉。
- 角色：
  - **exporter**：配置 buffer 的模組。
  - **importer**：使用 buffer 的 **kernel 空間**模組。
  - **user**：使用 buffer 的 **userspace** 程式。
- 不宜把 exporter 說成生產者、importer 說成消費者。Android 例子：graphic buffer 由 ION 配置，GPU 填充、DPU 顯示。ION 是 exporter，GPU 與 DPU 都是 importer；但就資料流而言，GPU 是生產者、DPU 是消費者。

## 三、最簡單的 dummy 驅動
一行都不能再少，實際上什麼事也不做，只是讓 `dma_buf_export()` 成功。

```c
#include <linux/dma-buf.h>
#include <linux/module.h>

// 回呼的內容全部留空或回傳預設值
static struct sg_table *exporter_map_dma_buf(struct dma_buf_attachment *attachment,
                                             enum dma_data_direction dir)
{ return NULL; }

static void exporter_unmap_dma_buf(struct dma_buf_attachment *attachment,
                                   struct sg_table *table, enum dma_data_direction dir)
{ }

static void exporter_release(struct dma_buf *dmabuf) { }

static void *exporter_kmap_atomic(struct dma_buf *dmabuf, unsigned long page_num)
{ return NULL; }

static void *exporter_kmap(struct dma_buf *dmabuf, unsigned long page_num)
{ return NULL; }

static int exporter_mmap(struct dma_buf *dmabuf, struct vm_area_struct *vma)
{ return -ENODEV; }                     // 表示不支援 mmap

static const struct dma_buf_ops exp_dmabuf_ops = {
    .map_dma_buf   = exporter_map_dma_buf,
    .unmap_dma_buf = exporter_unmap_dma_buf,
    .release       = exporter_release,
    .map_atomic    = exporter_kmap_atomic,
    .map           = exporter_kmap,
    .mmap          = exporter_mmap,
};

static int __init exporter_init(void)
{
    DEFINE_DMA_BUF_EXPORT_INFO(exp_info);   // 宣告並初始化 export 資訊
    struct dma_buf *dmabuf;

    exp_info.ops   = &exp_dmabuf_ops;       // 回呼表
    exp_info.size  = PAGE_SIZE;             // buffer 大小
    exp_info.flags = O_CLOEXEC;             // 之後產生 fd 的旗標
    exp_info.priv  = "null";                // 私有資料，之後可由 dmabuf->priv 取回

    dmabuf = dma_buf_export(&exp_info);     // 建立 dma-buf
    return 0;
}

module_init(exporter_init);
```

> 原文程式碼混入了 HTML 殘留標籤（`<span class="token ...">`），此處已清除。

## 四、撰寫 exporter 的三個步驟
1. 實作 `dma_buf_ops`
2. 填寫 `DEFINE_DMA_BUF_EXPORT_INFO`
3. 呼叫 `dma_buf_export()`

### 必須實作的回呼
缺少任何一個都會讓 `dma_buf_export()` 失敗：

| 回呼 | 4.14 | 4.19 起 |
|---|---|---|
| `map_dma_buf` / `unmap_dma_buf` | 必須 | 必須 |
| `release` | 必須 | 必須 |
| `map_atomic` | 必須 | **廢棄** |
| `map` | 必須 | 選用 |
| `mmap` | 必須 | 選用 |

對應的核心 patch 標題：*make map_atomic and map function pointers optional*、*remove kmap_atomic interface*、*Remove requirement for ops->map() from dma_buf_export*、*Make mmap callback actually optional*。

## 五、開發環境

| 項目 | 內容 |
|---|---|
| 核心原始碼 | 4.14.143 |
| 範例程式 | hexiaolong2008 / sample-code / dma-buf / 01 |
| 開發平台 | Ubuntu 14.04 / 16.04 |
| 執行平台 | my-qemu 模擬環境 |

## 六、編譯
- 核心由 `CONFIG_DMA_SHARED_BUFFER` 控制，該選項**不是顯式選單項**，在 menuconfig 找不到。
- 做法一：直接改 Kconfig，強制編譯 `dma-buf.c`：

```kconfig
# linux-4.14.43/drivers/base/Kconfig
config DMA_SHARED_BUFFER
    bool
    default y
```

- 做法二：在 menuconfig 選擇依賴 dma-buf 的裝置驅動，例如 DRM VGEM。

## 七、執行與檢視

```bash
insmod /lib/modules/4.14.143/kernel/drivers/dma-buf/exporter-dummy.ko
lsmod
cat /sys/kernel/debug/dma_buf/bufinfo     # 檢視 dma-buf 資訊（需 debugfs）
```

`bufinfo` 的輸出欄位：`size | flags | mode | count | exp_name`，範例為 `4096 | 0 | 5 | 1 | exporter_dummy`，且 `Total 0 devices attached`。

- 這個模組**只能 insmod，無法 rmmod**：因為沒有任何程式修改 dma-buf 的參考計數，永遠維持 1，不會觸發 release，也不會 module put。原因詳見 [[dma-buf_由淺入深(五)——_File_dma-buf_fd_傳輸]]。

## 八、重點總結
- dma-buf 本質是 **buffer + file**。
- 撰寫驅動三步驟：`dma_buf_ops` → `DEFINE_DMA_BUF_EXPORT_INFO` → `dma_buf_export()`。
- 這個 dummy 驅動什麼也做不了，之後各篇會逐步實作 `dma_buf_ops` 的回呼。

## 參考資料
- 敬葉：*Linux DMA-BUF*（lotleaf.com）
- LWN：*Buffer sharing proof-of-concept*、*Sharing buffers between devices*、*DMA buffer sharing in 3.3*
