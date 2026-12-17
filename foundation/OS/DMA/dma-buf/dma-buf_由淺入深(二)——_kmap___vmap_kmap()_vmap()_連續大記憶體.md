---
title: dma-buf 由淺入深(二)—— kmap / vmap
source: https://blog.csdn.net/hexiaolong2009/article/details/102596761
author: hexiaolong2009
published: 
created: 2026-11-04
description: 示範如何在 kernel 空間用 dma_buf_kmap／dma_buf_vmap 讓 CPU 存取 dma-buf，並比較 kmap、kmap_atomic、vmap 的差異。
categorization: foundation/OS/DMA
tags:
  - dma-buf
  - kmap
  - vmap
  - CPU-access
  - Linux-kernel
---

# dma-buf 由淺入深(二)—— kmap / vmap

> 系列導覽：上一篇 [[dma-buf_由淺入深(一)——_最簡單的dma-buf_驅動程式]]｜下一篇 [[dma-buf_由淺入深(三)——_map_attachment_dma-buf__api]]｜整合版 [[dma-buf-系列整理]]

## 一、兩個常見誤解
- **dma-buf 只能給 DMA 硬體用？** 不是。dma-buf 本質是 buffer + file，仍然是一塊 buffer，CPU 軟體同樣可以存取，這也是它在核心中大受歡迎的原因。
- **dma-buf 只能是離散 buffer？** 不是。與核心的 dma-mapping 介面一樣，可以是實體連續或離散，取決於 exporter 如何配置。本篇用最簡單的 `kzalloc()`，所以是**實體連續**。

## 二、CPU 在 kernel 空間存取 dma-buf
- 自 **Linux 3.4** 起加入 CPU 存取介面（*dma-buf: add support for kernel cpu access*）。
- 相關 API（各有對應的 unmap）：`dma_buf_kmap()`、`dma_buf_kmap_atomic()`、`dma_buf_vmap()`。
- 作用：把實體記憶體映射到 kernel 空間，轉成 CPU 可存取的**連續虛擬位址**。不論實體是否連續，映射後的虛擬位址都一定連續。

### 三個介面與 MM 函式一一對應

| 函式 | 一次映射 | 睡眠 | 呼叫情境 |
|---|---|---|---|
| `kmap()` | 1 個 page | 可能睡眠 | 僅行程（process）上下文 |
| `kmap_atomic()` | 1 個 page | 不睡眠 | 可於中斷（interrupt）上下文 |
| `vmap()` | 多個 pages，實體可不連續 | 可能睡眠 | 僅行程上下文 |

補充：
1. 自 **Linux 4.19** 起，`dma_buf_kmap_atomic()` 不再支援。
2. `dma_buf_ops` 的 `map` / `map_atomic` 原本就叫 `kmap` / `kmap_atomic`，後來因為與 `highmem.h` 的巨集同名（驅動引用該標頭會命名衝突），而去掉了前面的「k」。

## 三、範例：exporter
以 `kzalloc` 配置一頁 buffer，並寫入 `"hello world!"`。`kmap`／`kmap_atomic`／`vmap` 都直接回傳 `dmabuf->priv`（因為已經是 kernel 虛擬位址）。

```c
struct dma_buf *dmabuf_exported;
EXPORT_SYMBOL(dmabuf_exported);        // 讓 importer 模組能用 extern 引用

static void exporter_release(struct dma_buf *dmabuf)
{
    kfree(dmabuf->priv);               // 釋放 kzalloc 配置的 buffer
}

static void *exporter_vmap(struct dma_buf *dmabuf)
{
    return dmabuf->priv;               // 已是 kernel 虛擬位址，直接回傳
}

static const struct dma_buf_ops exp_dmabuf_ops = {
    .map_dma_buf   = exporter_map_dma_buf,     // 本篇不處理 DMA，回 NULL
    .unmap_dma_buf = exporter_unmap_dma_buf,
    .release       = exporter_release,
    .map           = exporter_kmap,
    .map_atomic    = exporter_kmap_atomic,
    .vmap          = exporter_vmap,
    .mmap          = exporter_mmap,            // 回 -ENODEV
};

static struct dma_buf *exporter_alloc_page(void)
{
    DEFINE_DMA_BUF_EXPORT_INFO(exp_info);
    struct dma_buf *dmabuf;
    void *vaddr = kzalloc(PAGE_SIZE, GFP_KERNEL);   // 實體連續的一頁

    exp_info.ops   = &exp_dmabuf_ops;
    exp_info.size  = PAGE_SIZE;
    exp_info.flags = O_CLOEXEC;
    exp_info.priv  = vaddr;

    dmabuf = dma_buf_export(&exp_info);
    sprintf(vaddr, "hello world!");                 // 寫入測試字串
    return dmabuf;
}
```

## 四、範例：importer
透過 `extern` 取得 exporter 匯出的 dma-buf，分別用 kmap 與 vmap 讀出內容。

```c
extern struct dma_buf *dmabuf_exported;

static int importer_test(struct dma_buf *dmabuf)
{
    void *vaddr;

    vaddr = dma_buf_kmap(dmabuf, 0);                 // 映射第 0 個 page
    pr_info("read from dmabuf kmap: %s\n", (char *)vaddr);
    dma_buf_kunmap(dmabuf, 0, vaddr);                // 必須成對 unmap

    vaddr = dma_buf_vmap(dmabuf);                    // 映射整塊 buffer
    pr_info("read from dmabuf vmap: %s\n", (char *)vaddr);
    dma_buf_vunmap(dmabuf, vaddr);
    return 0;
}
```

## 五、環境與執行

| 項目 | 內容 |
|---|---|
| 核心原始碼 | 4.14.143 |
| 範例程式 | hexiaolong2008 / sample-code / dma-buf / 02 |
| 執行平台 | my-qemu 模擬環境 |

```bash
insmod /lib/modules/4.14.143/kernel/drivers/dma-buf/exporter-kmap.ko
insmod /lib/modules/4.14.143/kernel/drivers/dma-buf/importer-kmap.ko
```

輸出：

```text
read from dmabuf kmap: hello world!
read from dmabuf vmap: hello world!
```

- 必須先載入 exporter，再載入 importer，否則出現符號相依錯誤；也可用 `modprobe importer_kmap` 自動解決相依。
- 原文第二行指令路徑寫成 `4.14143`，應為 `4.14.143`（筆誤）。

## 六、重點
- dma-buf 不只給 DMA 使用，kernel 空間的 CPU 可透過 `kmap` / `vmap` 存取。
- 差異：`kmap` 一次一頁、可能睡眠；`kmap_atomic` 一次一頁、不睡眠；`vmap` 多頁、可處理實體不連續。
- 下一篇改為由 **DMA 硬體**存取 dma-buf（attach + map_attachment）。

## 參考資料
- Linux 內核記憶體管理架構（cnblogs / wahaha02）
- i915 drm selftests：`mock_dmabuf.c`
