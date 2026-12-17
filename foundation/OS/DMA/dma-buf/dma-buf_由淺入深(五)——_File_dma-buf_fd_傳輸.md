---
title: dma-buf 由淺入深(五)—— File
source: https://blog.csdn.net/hexiaolong2009/article/details/102596802
author: hexiaolong2009
published: 2019-11-26
created: 2026-11-04
description: 說明 dma-buf 的 file 特性、fd 與 dma_buf 的轉換、get／put 參考計數與 release 規則，並以 fd 傳遞解除 exporter 與 importer 的耦合。
categorization: foundation/OS/DMA
tags:
  - dma-buf
  - file-descriptor
  - reference-count
  - Binder
  - Linux-kernel
---

# dma-buf 由淺入深(五)—— File

> 系列導覽：上一篇 [[dma-buf_由淺入深(四)——_mmap_dmabuf_vmap]]｜下一篇 [[dma-buf_由淺入深(六)_——_begin___end_cpu_access_dma_buf_begin]]｜整合版 [[dma-buf-系列整理]]

## 一、file 與 fd

### file
- 第一篇提過 dma-buf 是 buffer 與 file 的結合，而且這個 file 是**已被 open 過**的：從呼叫 `dma_buf_export()` 開始就已經 open。
- 它是**匿名檔案**，應用程式無法用 `open("name")` 取得 fd，只能依賴 exporter 驅動的 `ioctl`，經由 `dma_buf_fd()` 取得（如第四篇示例一）。

### fd 與 dma-buf 互相轉換

| API | 方向 |
|---|---|
| `dma_buf_fd()` | dma-buf → **新 fd** |
| `dma_buf_get()` | fd → dma-buf |

```c
fd     = dma_buf_fd(dmabuf, O_CLOEXEC);
dmabuf = dma_buf_get(fd);
```

## 二、get／put 與參考計數
- 檔案內部都有參考計數 `f_count`。`dma_buf_export()` 建立時初始化為 **1**；歸零時自動觸發 `dma_buf_ops.release` 並釋放 dma-buf。
- 核心中操作檔案計數用 `fget()`／`fput()`，dma-buf 再封裝如下：

| 函式 | 計數變化 | 說明 |
|---|---|---|
| `get_dma_buf()` | +1 | 只加計數 |
| `dma_buf_get()` | +1 | 加計數，並把 fd 轉成 dma_buf 指標 |
| `dma_buf_put()` | −1 | 只減計數 |
| `dma_buf_fd()` | 不變 | 只建立 fd |

## 三、release
- 通常用來釋放 dma-buf 對應的實體 buffer，以及所有相關私有資料。
- 只有計數遞減到 0 才會呼叫，因此：
  - 不想正在用的 buffer 被突然釋放 → 先 `get`。
  - 想在 kernel space 釋放 → `put`。
  - 想在 user space 釋放 → `close(fd)`。
- 這也解釋了第一篇的 `exporter-dummy.ko` 為何無法 `rmmod`：沒有任何程式改動計數，永遠為 1，所以不會 release，也不會 module put。

## 四、示例：用 fd 解除驅動耦合

### 問題
前幾篇的 exporter 都用全域變數 `dmabuf_exported`，importer 以 `extern` 引用，造成強耦合：編譯時 importer 依賴 exporter 的檔案，執行時 exporter 要先載入。

### 作法
- 把 `dmabuf_exported` 改為 **`static`**。
- 兩個驅動各加上 misc driver，用 `ioctl` 傳遞 fd；user 程式負責在兩者之間傳遞。

```text
user: open("/dev/exporter") → ioctl 取得 fd → open("/dev/importer") → ioctl 傳入 fd
```

### exporter（exporter-fd.c）

```c
static struct dma_buf *dmabuf_exported;               // 改為 static

static long exporter_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
    int fd = dma_buf_fd(dmabuf_exported, O_CLOEXEC);  // 建立 fd，計數不變
    copy_to_user((int __user *)arg, &fd, sizeof(fd)); // 把 fd 值傳給上層
    return 0;
}
```

### importer（importer-fd.c）

```c
static long importer_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
    int fd;
    struct dma_buf *dmabuf;

    copy_from_user(&fd, (void __user *)arg, sizeof(int));  // 收到 user 傳來的 fd

    dmabuf = dma_buf_get(fd);       // fd → dma_buf，計數 +1
    importer_test(dmabuf);          // 以 kmap／vmap 存取（見第二篇）
    dma_buf_put(dmabuf);            // 一定要還回計數
    return 0;
}
```

- `dma_buf_get()` 會增加計數，用完**必須 `dma_buf_put()`**，否則計數不平衡，`release` 永遠不會被呼叫，buffer 無法釋放而造成記憶體洩漏。

### userspace（share_fd.c）

```c
int main(void)
{
    int fd, dmabuf_fd = 0;

    fd = open("/dev/exporter", O_RDONLY);
    ioctl(fd, 0, &dmabuf_fd);          // 從 exporter 取得 dma-buf fd
    close(fd);

    fd = open("/dev/importer", O_RDONLY);
    ioctl(fd, 0, &dmabuf_fd);          // 把同一個 fd 交給 importer
    close(fd);
    return 0;
}
```

### 執行

```bash
insmod /lib/modules/4.14.143/kernel/drivers/dma-buf/importer-fd.ko
insmod /lib/modules/4.14.143/kernel/drivers/dma-buf/exporter-fd.ko
./share_fd
# read from dmabuf kmap: hello world!
# read from dmabuf vmap: hello world!
```

即使 importer 先載入也不影響結果，兩個驅動真正解耦。環境：核心 4.14.143，範例原始碼 sample-code/dma-buf/06。

## 五、跨行程傳遞 fd
- fd 屬於**行程資源**，作用範圍只在單一行程內：同樣的 fd 數值在行程 A 與行程 B 指向不同檔案。因此 `dma_buf_fd()` 與 `dma_buf_get()` 原則上只能在同一行程呼叫。
- 但 Android 的 ION 配置 buffer 後，會把 fd 傳給 SurfaceFlinger、CameraService 等其他行程，這是因為 fd 可以用**特殊方式**傳遞：
  - Linux：用 **socket**（`sendmsg` / `recvmsg`）。
  - Android：用 **Binder**。
- 傳遞後 fd 的數值可能改變，但仍指向同一個檔案。有了這些機制，`dma_buf_fd()` 與 `dma_buf_get()` 才不必限制在同一行程。

## 六、重點總結
- **為什麼需要 fd？**
  1. 方便應用程式透過 `mmap` 在 user space 直接存取。
  2. 讓 buffer 在各驅動模組之間流轉而無需複製。
  3. 降低各驅動之間的耦合度。
- **如何跨行程共享 fd？** socket；Android 則用 Binder。
- `get` / `put` 的配對會影響 dma-buf 何時釋放。

## 參考資料
- Android Binder 傳遞檔案描述符原理分析
- 行程間傳遞檔案描述符：`sendmsg`、`recvmsg`
