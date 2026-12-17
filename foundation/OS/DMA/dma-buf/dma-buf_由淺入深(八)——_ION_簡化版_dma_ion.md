---
title: dma-buf 由淺入深(八)—— ION 簡化版
source: https://blog.csdn.net/hexiaolong2009/article/details/103795381
author: hexiaolong2009
published: 2020-01-12
created: 2026-11-04
description: 在 alloc_page 版本上以 page 陣列實作簡化版 ION 驅動，支援任意大小配置並以 ION_IOC_ALLOC 回傳 dma-buf fd，作為本系列的收尾。
categorization: foundation/OS/DMA
tags:
  - dma-buf
  - ION
  - alloc_page
  - ION_IOC_ALLOC
  - Linux-kernel
---

# dma-buf 由淺入深(八)—— ION 簡化版

> 系列導覽：上一篇 [[dma-buf_由淺入深(七)——_alloc_page_版本_dma_buf_begin_cpu_access_dma_bidirectional]]｜整合版 [[dma-buf-系列整理]]｜後繼的配置機制 [[dma-heap]]

## 一、目的
- 上一篇的 alloc_page 驅動只能配置 **1 個 `PAGE_SIZE`**。本篇在其基礎上實作一個**簡化版 ION**，可配置任意大小的記憶體。
- 建議先讀本系列 1～6 篇，對 dma-buf 有基本理解再看本篇。

## 二、準備：沿用核心 ION 的 uapi
為了與核心標準 ion 驅動相容，引用 `drivers/staging/android/uapi/ion.h`，讓 userspace 可以直接用 `struct ion_allocation_data` 與 `ION_IOC_ALLOC`：

```c
struct ion_allocation_data {
    __u64 len;            // 要配置的大小
    __u32 heap_id_mask;
    __u32 flags;
    __u32 fd;             // [輸出] dma-buf fd
    __u32 unused;
};

#define ION_IOC_MAGIC  'I'
#define ION_IOC_ALLOC  _IOWR(ION_IOC_MAGIC, 0, struct ion_allocation_data)
```

本驅動只使用 `len` 與 `fd` 兩個欄位，其餘不處理。

## 三、驅動設計（exporter-ion.c）

### 資料結構
`priv` 改存「頁數 + page 指標陣列」：

```c
struct ion_data {
    int npages;
    struct page *pages[];         // 彈性陣列成員，大小由 npages 決定
};
```

### 配置：`ion_alloc()`

```c
static struct dma_buf *ion_alloc(size_t size)
{
    DEFINE_DMA_BUF_EXPORT_INFO(exp_info);
    struct ion_data *data;
    int i, npages;

    npages = PAGE_ALIGN(size) / PAGE_SIZE;                       // 向上對齊到整數個 page
    data = kmalloc(sizeof(*data) + npages * sizeof(struct page *), GFP_KERNEL);

    data->npages = npages;
    for (i = 0; i < npages; i++)
        data->pages[i] = alloc_page(GFP_KERNEL);                 // 每頁各自配置

    exp_info.ops   = &exp_dmabuf_ops;
    exp_info.size  = npages * PAGE_SIZE;
    exp_info.flags = O_CLOEXEC;
    exp_info.priv  = data;
    return dma_buf_export(&exp_info);
}
```

### 與單頁版本的差異

| 回呼 | 作法 |
|---|---|
| `map_dma_buf` | `sg_alloc_table(table, npages, ...)`，迴圈對每頁 `sg_set_page`，再 `dma_map_sg()` |
| `unmap_dma_buf` | `dma_unmap_sg()`、`sg_free_table()`、`kfree()` |
| `vmap` / `vunmap` | `vm_map_ram(pages, npages, 0, PAGE_KERNEL)` / `vm_unmap_ram()` |
| `kmap` / `kmap_atomic` | 以 `page_num` 當索引取 `pages[page_num]` |
| `mmap` | 迴圈對每頁 `remap_pfn_range()`，`vm_start` 每次加 `PAGE_SIZE` |
| `begin/end_cpu_access` | 對整個 `sg_table` 做 `dma_sync_sg_for_cpu/device()`（`nents` = 頁數） |
| `release` | 迴圈 `put_page()`，最後 `kfree(data)` |

```c
// map_dma_buf：逐頁建立 scatterlist 節點
sg_alloc_table(table, data->npages, GFP_KERNEL);
sg = table->sgl;
for (i = 0; i < data->npages; i++) {
    sg_set_page(sg, data->pages[i], PAGE_SIZE, 0);
    sg = sg_next(sg);
}
dma_map_sg(NULL, table->sgl, table->nents, dir);       // 映射並同步 Cache

// mmap：每頁分別映射到連續的使用者位址
for (i = 0; i < data->npages; i++) {
    remap_pfn_range(vma, vm_start, page_to_pfn(data->pages[i]),
                    PAGE_SIZE, vma->vm_page_prot);
    vm_start += PAGE_SIZE;
}
```

### ioctl：只支援 `ION_IOC_ALLOC`

```c
static long ion_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
    struct dma_buf *dmabuf;
    struct ion_allocation_data alloc_data;

    if (cmd != ION_IOC_ALLOC)                              // 目前只支援配置
        return -EINVAL;

    copy_from_user(&alloc_data, (void __user *)arg, sizeof(alloc_data));
    dmabuf = ion_alloc(alloc_data.len);                    // 依 len 配置
    alloc_data.fd = dma_buf_fd(dmabuf, O_CLOEXEC);         // 建立 dma-buf fd
    copy_to_user((void __user *)arg, &alloc_data, sizeof(alloc_data));
    return 0;
}
```

- 本驅動約 **80% 照搬自 i915 selftests 的 `mock_dmabuf.c`**。
- 原範例未檢查 `alloc_page`、`copy_*_user` 的回傳值，`ion_begin_cpu_access` 也沒有檢查 `attachments` 是否為空，正式驅動需補上。

## 四、應用程式（ion_test.c）

```c
int main(void)
{
    int fd;
    struct ion_allocation_data alloc_data;

    fd = open("/dev/ion", O_RDWR);

    alloc_data.len = 3 * PAGE_SIZE;                        // 要求 3 個 page
    ioctl(fd, ION_IOC_ALLOC, &alloc_data);

    printf("ion alloc success: size = %llu, dmabuf_fd = %u\n",
           alloc_data.len, alloc_data.fd);
    close(fd);
    return 0;
}
```

- 成功時會回傳 dma-buf fd，之後可 `mmap` 或傳給其他模組。
- 這 3 個 pages 是 **3 次 `alloc_page()`** 配置的，彼此**可能不連續**，約等同 `ION_HEAP_TYPE_SYSTEM`。要配置實體連續的 pages，須改用 `alloc_pages()`。

## 五、執行

```bash
insmod /lib/modules/4.14.143/kernel/drivers/dma-buf/exporter-ion.ko
./ion_test
# ion alloc success: size = 12288, dmabuf_fd = 3
```

環境：核心 4.14.143，範例原始碼 sample-code/dma-buf/09。

## 六、重點總結
- 以「page 指標陣列」取代單一 page，即可配置任意大小。
- 一次配置的流程：`ioctl(ION_IOC_ALLOC)` → `ion_alloc()` → `dma_buf_export()` → `dma_buf_fd()` → 回傳 fd 給 user。
- ION 後來被淘汰，現行的配置入口是 [[dma-heap]]（`DMA_HEAP_IOCTL_ALLOC`），之後的 fd 傳遞、`mmap` 與 Cache 同步仍沿用本系列的觀念。
- 本系列到此結束。
