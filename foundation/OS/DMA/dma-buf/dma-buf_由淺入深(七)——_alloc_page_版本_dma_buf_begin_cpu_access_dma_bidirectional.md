---
title: dma-buf 由淺入深(七)—— alloc_page 版本
source: https://blog.csdn.net/hexiaolong2009/article/details/102596845
author: hexiaolong2009
published: 2020-01-12
created: 2026-11-04
description: 把 exporter 的記憶體配置由 kzalloc 改為 alloc_page，對照各個 dma_buf_ops 回呼的實作差異，為簡化版 ION 做鋪墊。
categorization: foundation/OS/DMA
tags:
  - dma-buf
  - alloc_page
  - dma_map_page
  - sg_table
  - Linux-kernel
---

# dma-buf 由淺入深(七)—— alloc_page 版本

> 系列導覽：上一篇 [[dma-buf_由淺入深(六)_——_begin___end_cpu_access_dma_buf_begin]]｜下一篇 [[dma-buf 由浅入深(八)—— ION 简化版_dma ion]]｜整合版 [[dma-buf-系列整理]]

## 一、目的
前幾篇 exporter 的記憶體都以 `kzalloc()` 配置，本篇改用 **`alloc_page()`**，並把所有 `dma_buf_ops` 換成 page 版本。真實目的是為下一篇的簡化版 ION 鋪路，先對 page 相關操作建立印象。

## 二、kzalloc 與 alloc_page 的差異

| `dma_buf_ops` | kzalloc 版 | alloc_page 版 |
|---|---|---|
| `map_dma_buf` | `dma_map_single()` | `dma_map_page()` |
| `unmap_dma_buf` | `dma_unmap_single()` | `dma_unmap_page()` |
| `begin_cpu_access` | `dma_sync_single_for_cpu()` | `dma_sync_sg_for_cpu()` |
| `end_cpu_access` | `dma_sync_single_for_device()` | `dma_sync_sg_for_device()` |
| `kmap` | `return dmabuf->priv;` | `kmap()` |
| `kmap_atomic` | `return dmabuf->priv;` | `kmap_atomic()` |
| `vmap` | `return dmabuf->priv;` | `vmap()` |
| `release` | `kfree()` | `put_page()` |

原因：`kzalloc` 回傳的就是 kernel 虛擬位址，可直接使用；`alloc_page` 回傳 `struct page *`，要用到虛擬位址必須先映射（kmap／vmap），做 DMA 則走 `dma_map_page`。此處 `priv` 保存的是 `struct page *`。

## 三、exporter 重點（exporter-page.c）

### 配置與匯出

```c
static struct dma_buf *exporter_alloc_page(void)
{
    DEFINE_DMA_BUF_EXPORT_INFO(exp_info);
    struct dma_buf *dmabuf;
    struct page *page;

    page = alloc_page(GFP_KERNEL);                   // 配置一個 page

    exp_info.ops   = &exp_dmabuf_ops;
    exp_info.size  = PAGE_SIZE;
    exp_info.flags = O_CLOEXEC;
    exp_info.priv  = page;                           // priv 改存 struct page *

    dmabuf = dma_buf_export(&exp_info);
    sprintf(page_address(page), "hello world!");     // page_address 取得 kernel 虛擬位址寫入
    return dmabuf;
}
```

### DMA 映射：以 page 建立 sg_table

```c
static struct sg_table *exporter_map_dma_buf(struct dma_buf_attachment *attachment,
                                             enum dma_data_direction dir)
{
    struct page *page = attachment->dmabuf->priv;
    struct sg_table *table = kmalloc(sizeof(*table), GFP_KERNEL);

    sg_alloc_table(table, 1, GFP_KERNEL);
    sg_set_page(table->sgl, page, PAGE_SIZE, 0);                                   // 節點指向該 page
    sg_dma_address(table->sgl) = dma_map_page(NULL, page, 0, PAGE_SIZE, dir);      // 取得 dma 位址 + Cache 同步
    return table;
}
```

### CPU 存取與釋放

```c
static void *exporter_vmap(struct dma_buf *dma_buf)
{
    struct page *page = dma_buf->priv;
    return vmap(&page, 1, 0, PAGE_KERNEL);           // 映射 1 個 page 成連續虛擬位址
}

static void *exporter_kmap(struct dma_buf *dma_buf, unsigned long page_num)
{
    return kmap((struct page *)dma_buf->priv);
}

static int exporter_mmap(struct dma_buf *dma_buf, struct vm_area_struct *vma)
{
    struct page *page = dma_buf->priv;
    return remap_pfn_range(vma, vma->vm_start, page_to_pfn(page),   // 以 page frame number 映射
                           PAGE_SIZE, vma->vm_page_prot);
}

static void exporter_release(struct dma_buf *dma_buf)
{
    put_page((struct page *)dma_buf->priv);          // 歸還 page
}
```

### begin／end cpu_access
改為對 `sg_table` 做同步（取第一個 attachment 的 `priv`）：

```c
static int exporter_begin_cpu_access(struct dma_buf *dmabuf, enum dma_data_direction dir)
{
    struct dma_buf_attachment *attachment;
    struct sg_table *table;

    if (list_empty(&dmabuf->attachments))            // 尚無人 attach 時不需同步
        return 0;

    attachment = list_first_entry(&dmabuf->attachments, struct dma_buf_attachment, node);
    table = attachment->priv;
    dma_sync_sg_for_cpu(NULL, table->sgl, 1, dir);
    return 0;
}
```

> 注意：範例從未在 `map_dma_buf` 或 `attach` 中設定 `attachment->priv`，因此 attach 之後呼叫 begin／end 會取到無效的 `table`。正式驅動必須自行保存 `sg_table`。

## 四、importer 重點（importer-page.c）
把第二篇的 kmap／vmap 測試與第三篇的 attach／map 測試合併，並改用第五篇的 fd 傳遞：

```c
static long importer_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
    int fd;
    struct dma_buf *dmabuf;

    if (copy_from_user(&fd, (void __user *)arg, sizeof(int)))
        return -EFAULT;

    dmabuf = dma_buf_get(fd);
    importer_test1(dmabuf);     // kmap / vmap 讀取
    importer_test2(dmabuf);     // attach + map_attachment 取得 sg_table
    dma_buf_put(dmabuf);
    return 0;
}
```

## 五、執行

```bash
insmod /lib/modules/4.14.143/kernel/drivers/dma-buf/exporter-page.ko
insmod /lib/modules/4.14.143/kernel/drivers/dma-buf/importer-page.ko
```

```text
read from dmabuf kmap: hello world!
read from dmabuf vmap: hello world!
dmabuf attach device: importer
reg_addr = 0x7f6ee000, reg_size = 0x00001000
dmabuf detach device: importer
```

環境：核心 4.14.143，範例原始碼 sample-code/dma-buf/08。

## 六、重點
- page 版本的所有回呼都以 `struct page *` 為核心，是簡化版 ION 的基礎。
- 本驅動仍只能配置 **1 個 page**，下一篇以 page 陣列擴充成任意大小。
