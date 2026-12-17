---
title: dma-buf 系列整理（由淺入深一～八 + 使用者空間觀點）
source: https://blog.csdn.net/hexiaolong2009/article/details/102596772 ；https://eh5.me/zh-tw/blog/dmabuf-in-instance/
author: hexiaolong2009（Leon He）、EHfive
published: 
created: 2026-11-04
description: 把 dma-buf 的概念、核心 API、kernel／DMA／userspace 三種存取方式、fd 生命週期、Cache 同步與簡化版 ION 範例整合成一份依功能分類的筆記。
categorization: foundation/OS/DMA
tags:
  - dma-buf
  - Linux-kernel
  - zero-copy
  - exporter-importer
  - sg_table
  - cache-coherency
  - ION
  - DMA
---

# dma-buf 系列整理

> 本篇把原本 9 篇各自獨立的筆記，依「功能」而非「文章順序」重新歸納。範例程式以 **Linux 4.14.143** 為基準，各篇原文見文末索引。

## 一、概念與定位

### 1. 是什麼
- dma-buf 是 **buffer + file** 的結合：buffer 是內容，**file（fd）是媒介**，buffer 才能在不同驅動、不同行程之間流轉而**不必複製**。
- 起源：Samsung 的 Marek Szyprowski 於 2011 年提出 shrbuf 概念驗證（V4L2 camera ↔ display 共享 buffer）；Linaro 的 Sumit Semwal 重構後，於 2012 年 2 月併入 **Linux 3.3**。最早的使用者是 V4L2 與 DRM（[[DRM_PRIME]]）。
- 名字帶 DMA，但**不只給 DMA 硬體用**：CPU（kernel／user）同樣可以存取。

### 2. 角色名詞

| 名詞 | 意義 |
|---|---|
| **exporter** | 配置 buffer 並匯出 dma-buf 的模組（例：ION、DRM GEM、V4L2） |
| **importer** | kernel 空間的使用者（例：GPU、DPU 驅動） |
| **user** | userspace 的使用者（應用程式） |

- exporter ≠ 生產者，importer ≠ 消費者。Android 例子：ION 是 exporter；GPU 與 DPU 都是 importer，但從資料流看 GPU 是生產者、DPU 是消費者。

### 3. 整體關係

```mermaid
flowchart LR
    EXP["exporter 驅動<br/>(ION / DRM / V4L2)"] -- "dma_buf_export()" --> DB(("dma-buf<br/>buffer + file"))
    DB -- "dma_buf_fd()" --> FD["fd"]
    FD -- "ioctl / socket / Binder" --> USER["userspace"]
    USER -- "fd 傳給" --> IMP["importer 驅動<br/>dma_buf_get(fd)"]
    IMP -- "attach + map_attachment" --> DMA["DMA 硬體 (sg_table)"]
    IMP -- "kmap / vmap" --> CPUK["CPU (kernel)"]
    USER -- "mmap(fd)" --> CPUU["CPU (user)"]
```

## 二、撰寫 exporter 的基本骨架

### 1. 三個步驟
1. 實作 `dma_buf_ops`
2. 填 `DEFINE_DMA_BUF_EXPORT_INFO(exp_info)`（`ops / size / flags / priv`）
3. 呼叫 `dma_buf_export(&exp_info)`

### 2. 最小可載入的 dummy 驅動

```c
static const struct dma_buf_ops exp_dmabuf_ops = {
    .map_dma_buf   = exporter_map_dma_buf,    // 回傳 sg_table（dummy 回 NULL）
    .unmap_dma_buf = exporter_unmap_dma_buf,  // 釋放 sg_table
    .release       = exporter_release,        // 引用計數歸零時呼叫
    .map_atomic    = exporter_kmap_atomic,    // 4.14 強制要求
    .map           = exporter_kmap,           // 4.14 強制要求
    .mmap          = exporter_mmap,           // 4.14 強制要求，不支援就回 -ENODEV
};

static int __init exporter_init(void)
{
    DEFINE_DMA_BUF_EXPORT_INFO(exp_info);
    exp_info.ops   = &exp_dmabuf_ops;
    exp_info.size  = PAGE_SIZE;      // buffer 大小
    exp_info.flags = O_CLOEXEC;      // 之後 fd 的旗標
    exp_info.priv  = "null";         // 私有資料，之後從 dmabuf->priv 取回
    dma_buf_export(&exp_info);
    return 0;
}
```

### 3. 哪些 ops 必須實作

| 回呼 | 4.14 | 4.19 起 |
|---|---|---|
| `map_dma_buf` / `unmap_dma_buf` | 必須 | 必須 |
| `release` | 必須 | 必須 |
| `map` / `map_atomic` | 必須 | `map_atomic` 廢棄，`map` 變選用 |
| `mmap` | 必須 | 選用 |

缺少任何必須項，`dma_buf_export()` 會失敗。

### 4. 編譯與檢視
- 核心由 `CONFIG_DMA_SHARED_BUFFER` 控制，它不是顯式選單項。範例直接改 `drivers/base/Kconfig` 設 `default y`，或選到依賴它的驅動（如 DRM VGEM）。
- 查看目前的 dma-buf：

```bash
cat /sys/kernel/debug/dma_buf/bufinfo   # size / flags / mode / count / exp_name / Attached Devices
```

## 三、三種存取方式

### 1. kernel 空間的 CPU 存取：kmap / vmap

| API（對應 MM 函式） | 一次映射 | 是否睡眠 | 呼叫情境 |
|---|---|---|---|
| `dma_buf_kmap()` ← `kmap()` | 1 個 page | 可能睡眠 | 僅行程（process）上下文 |
| `dma_buf_kmap_atomic()` ← `kmap_atomic()` | 1 個 page | 不睡眠 | 可在中斷上下文 |
| `dma_buf_vmap()` ← `vmap()` | 多個 pages（實體可不連續） | 可能睡眠 | 僅行程上下文 |

- 不論實體是否連續，映射後的**虛擬位址一定連續**。
- 自 Linux 3.4 加入 CPU 存取介面；`kmap_atomic` 自 4.19 不再支援。
- `dma_buf_ops` 中原名 `kmap` 的成員改名為 `map`，是為了避免與 `highmem.h` 的巨集同名。
- 若 exporter 用 `kzalloc` 配置，`kmap/vmap` 直接 `return dmabuf->priv;` 即可。

```c
vaddr = dma_buf_kmap(dmabuf, 0);          // 取得 CPU 可讀寫的虛擬位址
pr_info("%s\n", (char *)vaddr);
dma_buf_kunmap(dmabuf, 0, vaddr);         // 一定要成對 unmap
```

### 2. DMA 硬體存取：attach + map_attachment

dma-buf 在核心中最常見的用法。**必須先 attach、再 map**（後者的參數由前者提供），反向為 `unmap_attachment`、`detach`。

#### sg_table 與 IOMMU
- `sg_table` 是由多個「實體連續區塊」（`scatterlist`）組成的鏈結串列，整體可以離散，也能描述單一連續區塊，所以**相容所有 DMA 硬體**。
- 取得每一段：`sg_dma_address(sgl)`、`sg_dma_len(sgl)`。
- 沒有 IOMMU：只能 for 迴圈逐段設定暫存器並等待傳輸完成，效率差。
- 有 IOMMU（參見 [[IOMMU]]）：把離散區塊映射成**裝置位址空間中的連續區間**，只需設一次「裝置位址 + 總大小」。注意裝置位址與 MMU 的 CPU 虛擬位址是不同概念。

#### 兩個 API 各做什麼

| API | 作用 | 對應 ops |
|---|---|---|
| `dma_buf_attach(dmabuf, dev)` | 建立 dma-buf 與 device 的連結，存入 `dma_buf_attachment`；若無特殊需求可不實作 | `attach` |
| `dma_buf_map_attachment(att, dir)` | ① 產生 `sg_table`　② 同步 Cache | `map_dma_buf`（強制實作） |

- Cache 同步通常藉由串流 DMA 映射：`dma_map_single / page / sg`。map 時 flush（回寫到 DDR），unmap 時 invalidate。

#### 為什麼需要 attach？（木桶理論）
同一 dma-buf 可能被多個裝置存取，各裝置定址能力不同。例：A 只能定址 `0x0~0x10000000`，B 可定址 `0x0~0x80000000`，配置時必須以 A 為準。attach 讓 exporter 能**依各裝置能力**挑選配置方式（用 `device->dma_params` 告知限制）。

#### 何時配置實體記憶體？

| 情況 | 策略 |
|---|---|
| 各裝置定址空間**有交集** | 在 export 階段配置，以交集為準 |
| **沒有交集** | 在 map attachment 階段各自配置，再用 CPU／通用 DMA 複製內容 |
| 不確定 | export 先配置；第一次 map 時走訪 `dma_buf->attachments` 比對所有裝置能力，不符再重配 |

#### 範例核心（精簡）

```c
static struct sg_table *exporter_map_dma_buf(struct dma_buf_attachment *att,
                                             enum dma_data_direction dir)
{
    void *vaddr = att->dmabuf->priv;
    struct sg_table *table = kmalloc(sizeof(*table), GFP_KERNEL);

    sg_alloc_table(table, 1, GFP_KERNEL);              // 只有 1 個 scatterlist 節點
    sg_dma_len(table->sgl)     = PAGE_SIZE;
    sg_dma_address(table->sgl) = dma_map_single(NULL, vaddr, PAGE_SIZE, dir); // 取得 dma 位址並同步 Cache
    return table;
}
```

importer 端流程：`dma_buf_attach → dma_buf_map_attachment → 讀 sg_dma_address/len → unmap_attachment → detach`。

### 3. userspace 存取：mmap

（fd 的取得常透過 `ioctl`，參見 [[ioctl]]。）

`dma_buf_ops.mmap` 通常以 `remap_pfn_range()` 實作，讓 user 像讀檔一樣存取實體記憶體。

| 示例 | 作法 | userspace 取得 fd 的方式 |
|---|---|---|
| 一 | 對 **dma-buf fd** 直接 `mmap()` | exporter 的 misc device `ioctl` → `dma_buf_fd()` |
| 二 | 對 **exporter 的 misc device fd** `mmap()` | 不需傳 fd；misc 的 `.mmap` 內呼叫 `dma_buf_mmap(dmabuf, vma, 0)` 嫁接 |

```c
// exporter：把 dma-buf 的物理頁映射到使用者的 vma
static int exporter_mmap(struct dma_buf *dmabuf, struct vm_area_struct *vma)
{
    void *vaddr = dmabuf->priv;
    return remap_pfn_range(vma, vma->vm_start, virt_to_pfn(vaddr),
                           PAGE_SIZE, vma->vm_page_prot);
}
```

```c
// userspace
int fd = open("/dev/exporter", O_RDONLY);
int dmabuf_fd;
ioctl(fd, 0, &dmabuf_fd);                                   // 取回 dma-buf fd
char *p = mmap(NULL, 4096, PROT_READ, MAP_SHARED, dmabuf_fd, 0);
```

- 真實案例：Google ADF 的 `simple_buffer_alloc`；Recovery 模式的 minui 畫圖，本質就是 CPU 對 dma-buf `mmap` 後直接寫入。
- 虛擬位址空間與缺頁背景可參考 [[Linux行程虛擬位址空間佈局]]、[[page_fault]]。

## 四、fd 與生命週期

### 1. dma-buf 的 file 特性
- 呼叫 `dma_buf_export()` 時就已建立一個**已 open 的匿名檔案**，user 無法用 `open("name")` 取得，只能透過 exporter 提供的 `ioctl` 等介面，由 `dma_buf_fd()` 產生新 fd。

### 2. 函式差異

| 函式 | 引用計數 | 說明 |
|---|---|---|
| `dma_buf_export()` | 初始為 1 | 建立 dma-buf |
| `get_dma_buf()` | +1 | 只加計數 |
| `dma_buf_get(fd)` | +1 | fd → dma_buf 指標 |
| `dma_buf_put()` | −1 | 只減計數 |
| `dma_buf_fd()` | 不變 | dma_buf → 新 fd |

### 3. release 規則
- 計數歸零才會觸發 `release`，在此釋放實體 buffer 與相關私有資料。
- 不想 buffer 被突然釋放 → 先 `get`；在 kernel 釋放 → `put`；在 user 釋放 → `close(fd)`。
- **`get` 與 `put` 不成對會造成記憶體洩漏**（release 永不呼叫）。
- 這也是 dummy 驅動「只能 insmod、無法 rmmod」的原因：沒有任何人修改計數，永遠是 1，所以不會 release，也不會 module put。

### 4. 用 fd 解除 exporter／importer 耦合
前面範例以 `extern struct dma_buf *dmabuf_exported` 共享，造成編譯與載入順序的強耦合。改成 **`static` + ioctl 傳 fd** 後，載入順序無關：

```c
// exporter
static long exporter_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
    int fd = dma_buf_fd(dmabuf_exported, O_CLOEXEC);   // 建立 fd，計數不變
    return copy_to_user((int __user *)arg, &fd, sizeof(fd));
}

// importer
static long importer_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
    int fd;
    copy_from_user(&fd, (void __user *)arg, sizeof(int));
    struct dma_buf *dmabuf = dma_buf_get(fd);          // 計數 +1
    importer_test(dmabuf);
    dma_buf_put(dmabuf);                               // 一定要還回去
    return 0;
}
```

### 5. 跨行程傳遞
- fd 屬於**行程資源**，同一個數字在不同行程指向不同檔案，所以 `dma_buf_fd/get` 本來只能在同一行程使用。
- 要跨行程需特殊管道：Linux 用 **socket（`SCM_RIGHTS`）**，Android 用 **Binder**，也可用 `pidfd_getfd` 或 D-Bus。傳遞後 fd 數值可能不同，但指向同一個檔案。

### 6. 為什麼需要 fd？
1. user 可透過 `mmap` 直接存取。
2. buffer 能在驅動之間流轉而不複製。
3. 降低驅動之間的耦合。

## 五、Cache 一致性：begin / end cpu_access

### 1. 問題
- CPU 經過 Cache 存取，DMA 直接存取 DDR，因此只要**有 CPU 參與**就可能不一致。
- 例外：buffer 本身是 uncached（coherent）記憶體，或自始至終只由單一硬體存取，就沒有問題。

### 2. 為什麼 map/unmap 還不夠
`dma_map_*` 屬於**串流 DMA 映射**，只在 map 時 flush、unmap 時 invalidate 各一次，中間不保證一致。若 CPU 在 **map 與 unmap 之間**又碰了這塊記憶體，就會讀到舊資料。常見情境：

| 情境 | 時機 |
|---|---|
| 網卡驅動：中斷內以 CPU 讀封包頭檢查有效性，之後才 unmap | DMA 傳輸**後** |
| SPI 屏（RGB565 要求先送高 8 bit）：送出前 CPU 先交換位元組順序 | DMA 傳輸**前** |

### 2. API

| 層級 | API | 底層實作 |
|---|---|---|
| kernel | `dma_buf_begin_cpu_access()` / `dma_buf_end_cpu_access()` | `dma_sync_{single,sg}_for_cpu()` / `..._for_device()` |
| user | `ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync)` | 同上 |

- begin：invalidate，確保 CPU 從 DDR 載入最新資料。
- end：flush，確保 DMA 之後看到 CPU 寫入的資料。

```c
struct dma_buf_sync sync = { 0 };

sync.flags = DMA_BUF_SYNC_RW | DMA_BUF_SYNC_START;   // 開始存取
ioctl(dmabuf_fd, DMA_BUF_IOCTL_SYNC, &sync);

/* CPU 存取，例如 memset() */

sync.flags = DMA_BUF_SYNC_RW | DMA_BUF_SYNC_END;     // 結束存取
ioctl(dmabuf_fd, DMA_BUF_IOCTL_SYNC, &sync);
```

- 只有「DMA map/unmap 期間 CPU 又要存取」才需要；使用 uncached heap 則可省略（見 [[dma-heap]]）。

## 六、記憶體後端：從 kzalloc 到簡化版 ION

### 1. kzalloc 與 alloc_page 對照

| `dma_buf_ops` | kzalloc 版 | alloc_page 版 |
|---|---|---|
| `map_dma_buf` | `dma_map_single()` | `sg_set_page()` + `dma_map_page()` |
| `unmap_dma_buf` | `dma_unmap_single()` | `dma_unmap_page()` |
| `begin_cpu_access` | `dma_sync_single_for_cpu()` | `dma_sync_sg_for_cpu()` |
| `end_cpu_access` | `dma_sync_single_for_device()` | `dma_sync_sg_for_device()` |
| `kmap` / `kmap_atomic` | `return dmabuf->priv` | `kmap()` / `kmap_atomic()` |
| `vmap` | `return dmabuf->priv` | `vmap()` |
| `mmap` | `remap_pfn_range(virt_to_pfn)` | `remap_pfn_range(page_to_pfn)` |
| `release` | `kfree()` | `put_page()` |

### 2. 簡化版 ION（任意大小）
- 對上一版的改良：只能配置 1 個 page → **任意 size**。
- 沿用 `drivers/staging/android/uapi/ion.h` 的 `struct ion_allocation_data` 與 `ION_IOC_ALLOC`，只使用 `len`、`fd` 兩個欄位。
- 資料結構：以 `priv` 保存「頁數 + `struct page *` 陣列」。

```c
struct ion_data {
    int npages;
    struct page *pages[];        // 彈性陣列成員
};

static struct dma_buf *ion_alloc(size_t size)
{
    npages = PAGE_ALIGN(size) / PAGE_SIZE;                      // 向上對齊到 page
    data = kmalloc(sizeof(*data) + npages * sizeof(struct page *), GFP_KERNEL);
    for (i = 0; i < npages; i++)
        data->pages[i] = alloc_page(GFP_KERNEL);                // 每頁各自配置，實體可不連續
    exp_info.size = npages * PAGE_SIZE;
    exp_info.priv = data;
    return dma_buf_export(&exp_info);
}
```

與單頁版本的差異：

| 項目 | 作法 |
|---|---|
| `map_dma_buf` | 逐頁 `sg_set_page` 建立 `npages` 個節點，再 `dma_map_sg()` |
| `vmap` | `vm_map_ram(pages, npages, ...)`（對應 `vm_unmap_ram`） |
| `mmap` | 迴圈對每個 page 做 `remap_pfn_range()` |
| `release` | 逐頁 `put_page()` 後 `kfree(data)` |

userspace 呼叫：

```c
struct ion_allocation_data alloc_data = { .len = 3 * 4096 };
int fd = open("/dev/ion", O_RDWR);
ioctl(fd, ION_IOC_ALLOC, &alloc_data);   // alloc_data.fd 即 dma-buf fd，可 mmap 或傳給其他模組
```

- 3 次 `alloc_page()` 各頁可能不連續，等同 `ION_HEAP_TYPE_SYSTEM`；要實體連續須改用 `alloc_pages()`（概念同 [[dma-heap]] 的 cma）。
- 此驅動約 80% 取自 i915 selftests 的 `mock_dmabuf.c`。
- 完整原文：[[dma-buf 由浅入深(八)—— ION 简化版_dma ion]]。

## 七、userspace 觀點（零複製與圖形 API）

### 1. 為什麼要零複製
1920×1080 RGBA 60Hz 未壓縮影像約 **475 MB/s**，4K 還要再乘 4。以 CPU `memcpy` 在 A、B 之間複製，是巨大的資源負擔。

### 2. memfd 與 DMA-BUF FD

| | memfd | DMA-BUF FD |
|---|---|---|
| 建立者 | userspace（`memfd_create`） | **只有核心模組**能建立，user 只能經 `ioctl`／檔案介面匯出、匯入 |
| 後端 | RAM | 不一定在 RAM（顯存、裝置專屬記憶體皆可） |
| `mmap` | 可 | 視實作而定 |
| 傳遞 | `SCM_RIGHTS`、`pidfd_getfd`、D-Bus、`/proc/[PID]/fd/[FD]` | 同左 |

- user 在過程中只是「路由」：把模組 A 匯出的 FD 匯入模組 B。
- 後端儲存與資料傳遞對 user 不透明，傳遞不一定經過 DMA，也可能用 CPU。

### 3. DRM format modifier
- 描述像素排列的 **64-bit 整數**。`DRM_FORMAT_MOD_LINEAR`（`0x0`）為線性排列，定址 `x + y * 列寬`；廠商（Intel、AMD）的私有排列各有自己的值；無須區分的私有排列用 `DRM_FORMAT_MOD_INVALID`。
- 通常只有 LINEAR 能被 user 直接解析，其他格式只能中轉匯出匯入。

### 4. 圖形 API 與應用

| 項目 | 說明 |
|---|---|
| Vulkan | `VK_EXT_external_memory_dma_buf` 匯入匯出；`VK_EXT_image_drm_format_modifier` 查詢支援的 modifier |
| OpenGL／EGL | `EGL_EXT_image_dma_buf_import` / `_export`，詳見 [[EGLImage]] |
| 桌面 | Wayland 螢幕分享：XDG Desktop Portal `ScreenCast`（KDE、GNOME） |
| PipeWire | 影音交換中心，影像支援依賴 modifier 的 DMA-BUF 共享 |
| VA-API | 可用 DMA-BUF 當編碼輸入，螢幕錄製免多餘複製 |
| GStreamer | `video/x-raw(memory:DMABuf)`；例：`pipewiresrc` + `glimagesink` 零複製顯示 |

- 延伸閱讀：[[使用者空間中的DMA-BUF]]。

## 八、與 dma-heap 的關係
- ION 已被淘汰，現行標準是 [[dma-heap]]：由 `/dev/dma_heap/*` 配置，回傳 dma-buf fd。
- 本系列的 `ion_alloc`＋`ION_IOC_ALLOC`，概念上對應 dma-heap 的 `DMA_HEAP_IOCTL_ALLOC`。
- 配置之後的 fd 傳遞、`mmap`、`DMA_BUF_IOCTL_SYNC` 與本篇完全相同。

## 九、版本差異與範例注意事項

### 1. 核心版本（需對照自己的核心原始碼確認）
- 4.19：`map_atomic` 廢棄，`map`、`mmap` 變成選用（原文有列出對應 patch）。
- 依我所知，更新的核心還有：`kmap` 類回呼被移除、`vmap` 的簽章改為 `struct dma_buf_map`（後再改名為 `iosys_map`）、ION 自 staging 移除並由 dma-heap 取代。實際以所用版本為準。

### 2. 原範例的簡化／瑕疵（學習時留意，勿直接用於正式驅動）
- `dma_map_single(NULL, ...)`、`dma_sync_*(NULL, ...)`：傳 `NULL` device 只是示範，正式驅動必須傳真實 `struct device *`。
- `importer-sg` 以 `unsigned int` 存 `dma_addr_t`，在 64 位元系統會截斷。
- `exporter-page` 的 `begin/end_cpu_access` 取 `attachment->priv`，但 `map_dma_buf` 從未設定它；正式驅動必須在 attach／map 時自行保存 `sg_table`，並處理 `attachments` 為空的情況（簡化版 ION 的 `ion_begin_cpu_access` 就沒有檢查）。
- 多處 `alloc_page`、`kmalloc`、`copy_to_user`／`copy_from_user` 未檢查回傳值。
- 第二篇的執行指令路徑有筆誤：`4.14143` 應為 `4.14.143`。
- 載入順序：使用 `extern` 共享時，必須先 `insmod` exporter，再 `insmod` importer；或用 `modprobe` 自動解相依。改用 fd 傳遞後則無此限制。
- 第一篇原文的程式碼混入殘留的 HTML 標籤（`<span class="token ...">`），本整理已移除。

## 十、重點總結
1. dma-buf = buffer + file；exporter 配置、importer／user 使用。
2. 寫驅動三步驟：`dma_buf_ops` → `exp_info` → `dma_buf_export()`。
3. 三種存取：kernel CPU（kmap/vmap）、DMA 硬體（attach + map_attachment → `sg_table`）、userspace（mmap）。
4. `sg_table` 是 DMA 存取的關鍵；IOMMU 讓離散 buffer 在裝置端變連續。
5. attach 讓 exporter 依各裝置能力決定配置方式與時機。
6. fd 是行程資源；跨行程需 socket／Binder；`get/put` 不成對會洩漏。
7. 只有在 DMA map/unmap 期間 CPU 還要存取時，才需要 begin/end（或 `DMA_BUF_IOCTL_SYNC`）。
8. 現行配置入口是 [[dma-heap]]；ION 已成歷史。

## 十一、英日用語（學習用）
- **exporter / importer**：匯出者／匯入者（日：エクスポーター／インポーター）。
- **scatter-gather list**：分散收集串列（日：スキャッターギャザー）。
- **cache coherency**：快取一致性（日：キャッシュコヒーレンシ）。
- **flush / invalidate**：回寫／失效（日：フラッシュ／無効化）。
- **reference count**：參考計數（日：参照カウント）。
- 常見句型：*"The buffer is released when its reference count drops to zero."*（當參考計數降到零時，buffer 才會被釋放。）

## 十二、原文索引
- [[dma-buf_由淺入深(一)——_最簡單的dma-buf_驅動程式]]
- [[dma-buf_由淺入深(二)——_kmap___vmap_kmap()_vmap()_連續大記憶體]]
- [[dma-buf_由淺入深(三)——_map_attachment_dma-buf__api]]
- [[dma-buf_由淺入深(四)——_mmap_dmabuf_vmap]]
- [[dma-buf_由淺入深(五)——_File_dma-buf_fd_傳輸]]
- [[dma-buf_由淺入深(六)_——_begin___end_cpu_access_dma_buf_begin]]
- [[dma-buf_由淺入深(七)——_alloc_page_版本_dma_buf_begin_cpu_access_dma_bidirectional]]
- [[dma-buf 由浅入深(八)—— ION 简化版_dma ion]]
- [[使用者空間中的DMA-BUF]]
