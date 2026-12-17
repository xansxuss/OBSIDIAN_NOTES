---
title: dma-buf 由淺入深(三)—— map attachment
source: https://blog.csdn.net/hexiaolong2009/article/details/102596772
author: hexiaolong2009
published: 
created: 2026-11-04
description: 說明 DMA 硬體如何透過 dma_buf_attach 與 dma_buf_map_attachment 取得 sg_table 來存取 dma-buf，以及實體記憶體的配置時機。
categorization: foundation/OS/DMA
tags:
  - dma-buf
  - sg_table
  - IOMMU
  - dma_buf_attach
  - map_attachment
  - Linux-kernel
---

# dma-buf 由淺入深(三)—— map attachment

> 系列導覽：上一篇 [[dma-buf_由淺入深(二)——_kmap___vmap_kmap()_vmap()_連續大記憶體]]｜下一篇 [[dma-buf_由淺入深(四)——_mmap_dmabuf_vmap]]｜整合版 [[dma-buf-系列整理]]

## 一、背景
- dma-buf 設計之初是為了滿足 **GPU／DPU 等大記憶體存取硬體**；若這類硬體改由 CPU 存取，效能會大幅下降。
- 所以核心中出現頻率最高的是 `dma_buf_attach()` 與 `dma_buf_map_attachment()`。
- 兩者有**嚴格先後順序**：先 attach，再 map attachment（後者的參數由前者提供）。反向為 `dma_buf_detach()` 與 `dma_buf_unmap_attachment()`。

## 二、sg_table
`sg_table` 是 dma-buf 提供給 DMA 硬體的最終目標，也是 DMA 硬體存取**離散記憶體**的唯一途徑。

- 本質：由多個「單一實體連續 buffer」組成的鏈結串列。整體離散，因此能描述從高端記憶體配置的離散 buffer；也能描述低端記憶體的實體連續 buffer。
- `sg_table` 代表整個串列，每個節點是一個 `scatterlist`，對應一塊實體連續的 buffer。
- 取得每一塊的位址與長度：`sg_dma_address(sgl)`、`sg_dma_len(sgl)`，再填進 DMA 硬體暫存器。

### 沒有 IOMMU 與有 IOMMU 的差別

| | 沒有 IOMMU | 有 IOMMU |
|---|---|---|
| 做法 | for 迴圈逐段解析 scatterlist、設定暫存器 | IOMMU 解析 `sg_table`，把離散小區塊映射到**裝置位址空間**，呈現為連續 |
| 缺點／優點 | 每段都要等傳輸完成才能下一段，效率差 | 只需設定「裝置位址 + 總大小」一次 |

- 注意：裝置位址（IOMMU 映射後）與 CPU 虛擬位址（MMU 映射後）**不是同一個概念**。

## 三、兩個 API

### `dma_buf_attach()`
- 全名 dma-buf attach device，建立 dma-buf 與 device 的連結，結果存放在新建的 `dma_buf_attachment`，供後續 map 使用。
- 對應 `dma_buf_ops.attach`；若 device 對 map 沒有特殊需求，可不實作。

### `dma_buf_map_attachment()`
主要完成兩件事：
1. **產生 `sg_table`**：回傳 `sg_table` 而非實體位址，是為了相容所有 DMA 硬體（有無 IOMMU 皆可，連續與否皆可）。
2. **同步 Cache**：避免該 buffer 先前被 CPU 寫過，資料還留在 Cache 而不在 DDR，使 DMA 讀到舊資料。回寫到 DDR；DMA 存取完成後再把 Cache 設為無效，讓 CPU 之後改從 DDR 讀取。

- 通常以串流 DMA 映射介面完成：`dma_map_single / dma_unmap_single`、`dma_map_page / dma_unmap_page`、`dma_map_sg / dma_unmap_sg`。
- 對應 `dma_buf_ops.map_dma_buf`；該回呼與 `unmap_dma_buf` **強制要求實作**，否則 `dma_buf_export()` 失敗。

## 四、為什麼需要 attach？（木桶理論）
同一個 dma-buf 可能被多個 DMA 硬體存取，各自能力不同。例：硬體 A 只能定址 `0x0~0x10000000`，硬體 B 可定址 `0x0~0x80000000`，配置實體記憶體時就必須以 A 的能力為準，否則 A 無法存取超過範圍的位址。

attach 讓 exporter 依各裝置的能力選擇最合適的配置方式；透過設定 `device->dma_params` 告知 exporter 該 DMA 硬體的限制。

## 五、何時配置實體記憶體？
export 階段與 map attachment 階段都可以，甚至兩個階段都配置，取決於 DMA 硬體能力。先統計有哪些 DMA 硬體會存取，再決定。以 A、B 兩個硬體為例：

| 條件 | 策略 |
|---|---|
| A、B 定址空間有交集 | export 階段配置，以交集為準 |
| 沒有交集 | map attachment 階段各自配置，再由 CPU 或通用 DMA 把 A 的 buffer 複製到 B，間接「共享」 |
| 另一種通用做法 | export 階段先配置；第一次 map 時走訪 `dma_buf->attachments`，逐一比對所有 device 能力，符合就直接回傳 `sg_table`，不符合就重配並回傳新的 `sg_table` |

延伸閱讀：ELCE-DMABUF.pdf。

## 六、範例：exporter（exporter-sg.c）
基於第一篇 dummy 驅動，實作 `attach` 與 `map_dma_buf`，並在 `exporter_alloc_page()` 預先配置實體記憶體。

```c
static int exporter_attach(struct dma_buf *dmabuf, struct device *dev,
                           struct dma_buf_attachment *attachment)
{
    pr_info("dmabuf attach device: %s\n", dev_name(dev));   // 只輸出 log
    return 0;
}

static struct sg_table *exporter_map_dma_buf(struct dma_buf_attachment *attachment,
                                             enum dma_data_direction dir)
{
    void *vaddr = attachment->dmabuf->priv;
    struct sg_table *table;
    int err;

    table = kmalloc(sizeof(*table), GFP_KERNEL);
    if (!table)
        return ERR_PTR(-ENOMEM);

    err = sg_alloc_table(table, 1, GFP_KERNEL);          // 只有 1 個 scatterlist 節點
    if (err) {
        kfree(table);
        return ERR_PTR(err);
    }

    sg_dma_len(table->sgl) = PAGE_SIZE;
    // dma_map_single 同時取得 dma 位址，並完成 Cache 同步
    sg_dma_address(table->sgl) = dma_map_single(NULL, vaddr, PAGE_SIZE, dir);
    return table;
}

static void exporter_unmap_dma_buf(struct dma_buf_attachment *attachment,
                                   struct sg_table *table, enum dma_data_direction dir)
{
    dma_unmap_single(NULL, sg_dma_address(table->sgl), PAGE_SIZE, dir);
    sg_free_table(table);
    kfree(table);
}
```

## 七、範例：importer（importer-sg.c）

```c
static int importer_test(struct dma_buf *dmabuf)
{
    struct dma_buf_attachment *attachment;
    struct sg_table *table;
    struct device *dev;
    unsigned int reg_addr, reg_size;

    dev = kzalloc(sizeof(*dev), GFP_KERNEL);             // 模擬一個 DMA 裝置
    dev_set_name(dev, "importer");

    attachment = dma_buf_attach(dmabuf, dev);            // 1. attach
    table = dma_buf_map_attachment(attachment, DMA_BIDIRECTIONAL);   // 2. map

    reg_addr = sg_dma_address(table->sgl);               // 3. 取出位址與長度，
    reg_size = sg_dma_len(table->sgl);                   //    模擬填入 DMA 暫存器
    pr_info("reg_addr = 0x%08x, reg_size = 0x%08x\n", reg_addr, reg_size);

    dma_buf_unmap_attachment(attachment, table, DMA_BIDIRECTIONAL);  // 4. 反向操作
    dma_buf_detach(dmabuf, attachment);
    return 0;
}
```

- 範例中 `dma_map_single(NULL, ...)` 傳入 `NULL` device，僅為示範，正式驅動必須傳真實 `struct device *`；`unsigned int` 存 `dma_addr_t` 在 64 位元系統也會截斷。

## 八、執行

```bash
insmod /lib/modules/4.14.143/kernel/drivers/dma-buf/exporter-sg.ko
insmod /lib/modules/4.14.143/kernel/drivers/dma-buf/importer-sg.ko
```

```text
dmabuf attach device: importer
reg_addr = 0x7f6ee000, reg_size = 0x00001000
dmabuf detach device: importer
```

- 一樣必須先載入 exporter，再載入 importer。
- 環境：核心 4.14.143，my-qemu 模擬環境（範例原始碼 sample-code/dma-buf）。

## 九、重點總結
- `sg_table` 是 DMA 硬體操作的關鍵。
- attach 的目的是讓後續 map attachment 更具彈性。
- map attachment 做兩件事：產生 `sg_table`、同步 Cache。
- DMA 硬體的能力決定實體記憶體的配置時機。
- 下一篇學習在 userspace 存取 dma-buf。

## 參考資料
- ELCE-DMABUF.pdf
- DMA Buffer Sharing – An Introduction
- Linux kernel scatterlist API 介紹
- Linux 記憶體管理 —— DMA 與一致性快取
