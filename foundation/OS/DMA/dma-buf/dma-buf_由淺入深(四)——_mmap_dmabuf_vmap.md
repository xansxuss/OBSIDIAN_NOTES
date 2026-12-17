---
title: dma-buf 由淺入深(四)—— mmap
source: https://blog.csdn.net/hexiaolong2009/article/details/102596791
author: hexiaolong2009
published: 2019-11-26
created: 2026-11-04
description: 示範 userspace 如何以 mmap 存取 dma-buf 的實體記憶體，包含直接 mmap dma-buf fd 與透過 exporter 裝置 fd 兩種作法。
categorization: foundation/OS/DMA
tags:
  - dma-buf
  - mmap
  - remap_pfn_range
  - userspace
  - Linux-kernel
---

# dma-buf 由淺入深(四)—— mmap

> 系列導覽：上一篇 [[dma-buf_由淺入深(三)——_map_attachment_dma-buf__api]]｜下一篇 [[dma-buf_由淺入深(五)——_File_dma-buf_fd_傳輸]]｜整合版 [[dma-buf-系列整理]]

## 一、概念
- 第二、三篇都在 kernel 空間存取 dma-buf，本篇改在 **user space** 存取，這同樣屬於 CPU Access。
- `dma_buf_ops.mmap` 回呼可把 dma-buf 的實體記憶體直接映射到使用者空間，應用程式就能像存取一般檔案一樣讀寫（*dma-buf: mmap support*）。
- 多數 Linux 驅動的 mmap 都以 `remap_pfn_range()` 實作，dma-buf 也不例外。
- 另有核心 API **`dma_buf_mmap()`**：其他裝置驅動可直接引用 dma-buf 的 mmap 實作，間接實現自己的 mmap 檔案操作。
- 虛擬位址空間背景可參考 [[Linux行程虛擬位址空間佈局]]。

## 二、兩個示例

| 示例 | 作法 | 使用的 fd |
|---|---|---|
| 一 | 直接對 **dma-buf fd** 做 `mmap()` | 透過 exporter 的 misc device `ioctl` 取得 |
| 二 | 對 **exporter 的 misc device fd** 做 `mmap()` | 直接 `open("/dev/exporter")` |

## 三、示例一：直接對 dma-buf fd mmap

### exporter 驅動（exporter-fd.c）
基於第一篇 dummy 驅動，實作 `mmap` 回呼，並加入 misc driver 以便用 `ioctl` 把 fd 傳給應用程式。

```c
static int exporter_mmap(struct dma_buf *dmabuf, struct vm_area_struct *vma)
{
    void *vaddr = dmabuf->priv;                       // kzalloc 配置的 kernel 虛擬位址

    // 把這一頁實體記憶體映射到使用者的 vma
    return remap_pfn_range(vma, vma->vm_start, virt_to_pfn(vaddr),
                           PAGE_SIZE, vma->vm_page_prot);
}

static long exporter_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
    int fd = dma_buf_fd(dmabuf_exported, O_CLOEXEC);  // 為 dma-buf 建立新 fd
    copy_to_user((int __user *)arg, &fd, sizeof(fd)); // 回傳給上層
    return 0;
}

static struct file_operations exporter_fops = {
    .owner          = THIS_MODULE,
    .unlocked_ioctl = exporter_ioctl,
};

static struct miscdevice mdev = {
    .minor = MISC_DYNAMIC_MINOR,
    .name  = "exporter",                              // 產生 /dev/exporter
    .fops  = &exporter_fops,
};
```

- 為什麼非要用 `ioctl` 傳 fd？`dma_buf_fd()` 的細節與原因在第五篇說明（[[dma-buf_由淺入深(五)——_File_dma-buf_fd_傳輸]]）。

### userspace 程式（mmap_dmabuf.c）

```c
int main(int argc, char *argv[])
{
    int fd;
    int dmabuf_fd = 0;

    fd = open("/dev/exporter", O_RDONLY);
    ioctl(fd, 0, &dmabuf_fd);                         // 取得 dma-buf fd（cmd 在此無意義）
    close(fd);

    char *str = mmap(NULL, 4096, PROT_READ, MAP_SHARED, dmabuf_fd, 0);   // 直接用 dma-buf fd mmap
    printf("read from dmabuf mmap: %s\n", str);
    return 0;
}
```

```bash
insmod /lib/modules/4.14.143/kernel/drivers/dma-buf/exporter-fd.ko
./mmap_dmabuf
# read from dmabuf mmap: hello world!
```

### 實務案例
Google ADF 的 `simple_buffer_alloc` 把「直接用 dma-buf fd 做 mmap」用到極致：
- `kernel-3.18/drivers/video/adf/adf_fops.c`
- `android9_r3/bootable/recovery/minui/graphics_adf.cpp`

minui 取得的 `surf->fd` 其實就是 dma-buf fd。Recovery 模式下的繪圖，本質就是 CPU 透過 `mmap()` 操作 dma-buf 的實體記憶體。

## 四、示例二：使用 `dma_buf_mmap()`

### exporter 驅動（exporter-mmap.c）
基於示例一，刪除 `exporter_ioctl()`，新增 `exporter_misc_mmap()`，把 misc device 的 mmap 嫁接到 dma-buf 的 mmap：

```c
static int exporter_misc_mmap(struct file *file, struct vm_area_struct *vma)
{
    return dma_buf_mmap(dmabuf_exported, vma, 0);    // 0 = 從 buffer 起點開始映射
}

static struct file_operations exporter_fops = {
    .owner = THIS_MODULE,
    .mmap  = exporter_misc_mmap,
};
```

不再需要把 dma-buf fd 傳給上層；對 misc device 做 `mmap()` 時，實際映射的就是 dma-buf 的實體記憶體。

### userspace 程式（mmap_exporter.c）

```c
int fd = open("/dev/exporter", O_RDONLY);
char *str = mmap(NULL, 4096, PROT_READ, MAP_SHARED, fd, 0);   // 對 exporter 的 fd 做 mmap
printf("read from /dev/exporter mmap: %s\n", str);
close(fd);
```

```bash
insmod /lib/modules/4.14.143/kernel/drivers/dma-buf/exporter-mmap.ko
./mmap_exporter
# read from /dev/exporter mmap: hello world!
```

## 五、環境
核心 4.14.143；範例原始碼 sample-code/dma-buf/04 與 05；開發平台 Ubuntu 14.04／16.04；執行平台 my-qemu 模擬環境。

## 六、重點總結
- 以 `dma_buf_ops.mmap`（通常用 `remap_pfn_range`）讓 userspace 直接存取 dma-buf。
- 兩種取得 mapping 的方式：對 dma-buf fd 直接 `mmap()`，或對 exporter 裝置 fd `mmap()` 並在驅動內呼叫 `dma_buf_mmap()`。
- 本篇 `mmap` 沒有做 Cache 同步，同步操作在第六篇說明。

## 參考資料
- 認真分析 mmap：是什麼 為什麼 怎麼用
- 內存映射函數 remap_pfn_range 學習——示例分析（1）（彭東林）
