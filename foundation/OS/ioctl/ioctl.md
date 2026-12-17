---
title: ioctl 詳細說明
source: 
author: 
published: 
created: 2026-11-04
description: ioctl 是 Linux 對「裝置專屬操作」的系統呼叫介面，本篇整理命令編碼、核心與使用者空間寫法、錯誤處理，以及 dma-heap／dma-buf 實例。
categorization: foundation/OS｜Linux 系統呼叫／驅動程式介面
tags:
  - ioctl
  - Linux-kernel
  - system-call
  - device-driver
  - dma-heap
  - dma-buf
  - V4L2
---

# ioctl 詳細說明

## 一句話重點

`ioctl`（Input/Output Control）是對**已開啟的檔案描述子（fd）**下達「裝置專屬命令」的系統呼叫。
`read/write` 只能搬資料，無法表達「設定解析度」「配置緩衝區」「同步快取」這類控制操作，所以才需要 ioctl。

相關筆記：[[ioctl]]（本篇）、[[IOMMU]]、[[dma-heap]]、[[使用者空間中的DMA-BUF]]、[[V4L2M2M]]、[[fcntl-linux]]、[[APUE]]

---

## 1. 函式原型與流程

```c
#include <sys/ioctl.h>
int ioctl(int fd, unsigned long request, ...);   /* 第三個參數通常是指向結構的指標 */
```

```
使用者空間                         核心空間
ioctl(fd, CMD, &arg)
   │  syscall
   ▼
 VFS：由 fd 找到 struct file
   │
   ▼
 file->f_op->unlocked_ioctl(filp, cmd, arg)   ← 驅動實作
   │        （32 位元程式跑在 64 位元核心 → compat_ioctl）
   ▼
 copy_from_user / 處理 / copy_to_user
   │
   ▼
 回傳 0 或負的 errno → libc 轉成 -1 並設定 errno
```

- 名稱中的 **unlocked**：早期 ioctl 會被 Big Kernel Lock（BKL）保護，現在已移除 BKL，名稱保留下來。
- `arg` 在核心是 `unsigned long`，傳指標時要轉成 `void __user *`。
- `request` 的型別各 libc 略有差異（glibc 為 `unsigned long`），不要自行假設正負號。

---

## 2. 命令編碼（最重要的部分）

命令值是一個 32 bit 整數，用巨集組出來：

```
 31 30 | 29 ........ 16 | 15 ...... 8 | 7 ...... 0
  dir  |      size      |    type     |    nr
 (2bit)|    (14bit)     |   (8bit)    |  (8bit)
```

（x86、ARM 為此配置；PowerPC、MIPS、SPARC 的 dir／size 位數不同，**請使用巨集，不要手算**。）

| 欄位 | 意義 |
| --- | --- |
| `dir` | 資料方向：無／讀／寫／讀寫 |
| `size` | 參數結構大小（byte） |
| `type`（magic） | 代表某個驅動或子系統的字元，例如 V4L2 是 `'V'`，dma-heap 是 `'H'`，dma-buf 是 `'b'` |
| `nr` | 該子系統內的命令序號 |

| 巨集 | 方向（**站在使用者空間看**） |
| --- | --- |
| `_IO(type, nr)` | 不傳資料 |
| `_IOR(type, nr, T)` | 使用者**讀**：核心把資料寫給使用者（`copy_to_user`） |
| `_IOW(type, nr, T)` | 使用者**寫**：核心從使用者讀資料（`copy_from_user`） |
| `_IOWR(type, nr, T)` | 雙向 |

核心端拆解巨集：`_IOC_DIR(cmd)`、`_IOC_TYPE(cmd)`、`_IOC_NR(cmd)`、`_IOC_SIZE(cmd)`。

> 易錯：`_IOR`／`_IOW` 的「R／W」是**使用者視角**，初學者常和核心視角搞反。
> magic 不能隨便選，請對照核心的 `Documentation/userspace-api/ioctl/ioctl-number.rst` 避免撞號。

---

## 3. 自訂 ioctl：共用標頭

使用者空間與核心**共用同一份標頭**，是避免介面不一致的基本做法。

```c
/* demo_ioctl.h — 核心與使用者空間共用 */
#ifndef DEMO_IOCTL_H
#define DEMO_IOCTL_H

#include <linux/ioctl.h>
#include <linux/types.h>

/* 參數結構設計規則：
 *  1. 只用固定寬度型別（__u32、__u64），避免 long／指標寬度在 32／64 位元不同
 *  2. 手動補 padding，讓 32／64 位元佈局一致
 *  3. 使用者指標一律用 __u64 傳，不要直接放 void*
 *  4. 預留 flags／reserved 欄位，方便日後擴充
 */
struct demo_info {
    __u32 version;
    __u32 flags;
    __u64 value;
};

#define DEMO_IOC_MAGIC     'D'

#define DEMO_IOC_RESET     _IO (DEMO_IOC_MAGIC, 0)                   /* 無資料 */
#define DEMO_IOC_GET_INFO  _IOR(DEMO_IOC_MAGIC, 1, struct demo_info) /* 核心 → 使用者 */
#define DEMO_IOC_SET_VALUE _IOW(DEMO_IOC_MAGIC, 2, __u64)            /* 使用者 → 核心 */
#define DEMO_IOC_XFER      _IOWR(DEMO_IOC_MAGIC, 3, struct demo_info)/* 雙向 */

#endif
```

---

## 4. 核心端實作（misc device）

```c
/* demo_drv.c — 最小可行的 ioctl 驅動
 * 邏輯分區：[1]狀態  [2]ioctl 處理  [3]file_operations  [4]註冊
 */
#include <linux/module.h>
#include <linux/miscdevice.h>
#include <linux/fs.h>
#include <linux/uaccess.h>
#include <linux/string.h>
#include "demo_ioctl.h"

/* [1] 驅動內部狀態（示範用，實務上應放在每個 open 的 private_data，並加鎖） */
static __u64 g_value;

/* [2] ioctl 處理函式 */
static long demo_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
    void __user *uarg = (void __user *)arg;
    struct demo_info info;
    __u64 val;

    /* 先檢查 magic：不是我們的命令，回 -ENOTTY（POSIX 規定的「不支援此 ioctl」） */
    if (_IOC_TYPE(cmd) != DEMO_IOC_MAGIC)
        return -ENOTTY;

    switch (cmd) {
    case DEMO_IOC_RESET:
        g_value = 0;
        return 0;

    case DEMO_IOC_GET_INFO:
        memset(&info, 0, sizeof(info));     /* 清零，避免洩漏核心堆疊資料給使用者 */
        info.version = 1;
        info.value   = g_value;
        if (copy_to_user(uarg, &info, sizeof(info)))
            return -EFAULT;                 /* 使用者指標無效 */
        return 0;

    case DEMO_IOC_SET_VALUE:
        if (copy_from_user(&val, uarg, sizeof(val)))
            return -EFAULT;
        g_value = val;
        return 0;

    case DEMO_IOC_XFER:
        if (copy_from_user(&info, uarg, sizeof(info)))
            return -EFAULT;
        if (info.flags & ~0x1U)             /* 檢查未知旗標：保留給未來，現在必須為 0 */
            return -EINVAL;
        info.value = g_value;
        if (copy_to_user(uarg, &info, sizeof(info)))
            return -EFAULT;
        return 0;

    default:
        return -ENOTTY;
    }
}

/* [3] 檔案操作表 */
static const struct file_operations demo_fops = {
    .owner          = THIS_MODULE,
    .unlocked_ioctl = demo_ioctl,
    .compat_ioctl   = compat_ptr_ioctl,     /* 參數是指標且結構佈局相同時可直接用 */
};

/* [4] 註冊成 /dev/demo */
static struct miscdevice demo_misc = {
    .minor = MISC_DYNAMIC_MINOR,
    .name  = "demo",
    .fops  = &demo_fops,
};
module_misc_device(demo_misc);              /* 自動產生 init／exit */

MODULE_LICENSE("GPL");
```

核心端要點：
- **一律** `copy_from_user`／`copy_to_user`，不可直接解參考使用者指標。
- 回傳**負的 errno**，libc 會轉成 `-1` 並設定 `errno`。
- 未知命令回 `-ENOTTY`；參數內容不合法回 `-EINVAL`；使用者指標壞掉回 `-EFAULT`。
- 若有鎖：ioctl 可能被多個行程同時呼叫，共享狀態要自行保護。

---

## 5. 使用者空間呼叫

```c
/* demo_user.c — 使用者空間範例
 * 編譯：gcc demo_user.c -o demo_user
 */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include "demo_ioctl.h"

/* 封裝：被訊號中斷（EINTR）時自動重試，V4L2 範例程式也是這種寫法 */
static int xioctl(int fd, unsigned long req, void *arg)
{
    int r;
    do {
        r = ioctl(fd, req, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

int main(void)
{
    int fd = open("/dev/demo", O_RDWR | O_CLOEXEC);
    if (fd < 0) { perror("open"); return 1; }

    __u64 v = 1234;
    if (xioctl(fd, DEMO_IOC_SET_VALUE, &v) < 0) {
        perror("DEMO_IOC_SET_VALUE");           /* 失敗時 errno 已被設定 */
        return 1;
    }

    struct demo_info info;
    memset(&info, 0, sizeof(info));             /* 習慣：先清零，避免傳未初始化資料 */
    if (xioctl(fd, DEMO_IOC_GET_INFO, &info) < 0) {
        perror("DEMO_IOC_GET_INFO");
        return 1;
    }
    printf("version=%u value=%llu\n", info.version, (unsigned long long)info.value);

    close(fd);
    return 0;
}
```

---

## 6. 實戰：dma-heap 與 dma-buf 的 ioctl

現代 Linux 做零拷貝（[[zero_copy]]）配置 buffer 的標準方式，全部走 ioctl：

| 命令 | 作用 | 裝置／fd |
| --- | --- | --- |
| `DMA_HEAP_IOCTL_ALLOC` | 從 heap 配置記憶體，回傳 **dma-buf fd** | `/dev/dma_heap/<heap>` |
| `DMA_BUF_IOCTL_SYNC` | 通知核心 CPU 即將／結束存取，做快取同步 | dma-buf fd |

```c
/* dmaheap_demo.c — 配置 dma-buf、mmap、CPU 存取時做快取同步
 * 邏輯分區：[A]開 heap  [B]配置  [C]mmap  [D]SYNC 包住 CPU 存取  [E]清理
 * heap 名稱視系統而定，請先 ls /dev/dma_heap/（常見：system、cma，部分平台為 linux,cma）
 */
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <linux/dma-heap.h>
#include <linux/dma-buf.h>

static int xioctl(int fd, unsigned long req, void *arg)
{
    int r;
    do { r = ioctl(fd, req, arg); } while (r == -1 && errno == EINTR);
    return r;
}

int main(void)
{
    const size_t size = 4 * 1024 * 1024;

    /* [A] */
    int heap = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
    if (heap < 0) { perror("open heap"); return 1; }

    /* [B] 輸入 len／fd_flags，輸出 fd（_IOWR：雙向） */
    struct dma_heap_allocation_data alloc;
    memset(&alloc, 0, sizeof(alloc));
    alloc.len      = size;
    alloc.fd_flags = O_RDWR | O_CLOEXEC;       /* 新 dma-buf fd 的旗標 */
    if (xioctl(heap, DMA_HEAP_IOCTL_ALLOC, &alloc) < 0) {
        perror("DMA_HEAP_IOCTL_ALLOC"); return 1;
    }
    int buf_fd = (int)alloc.fd;

    /* [C] 把 dma-buf 映射進 CPU 位址空間 */
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, buf_fd, 0);
    if (p == MAP_FAILED) { perror("mmap"); return 1; }

    /* [D] CPU 存取前後必須成對呼叫 SYNC，核心才會 flush／invalidate 快取 */
    struct dma_buf_sync sync = { .flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW };
    xioctl(buf_fd, DMA_BUF_IOCTL_SYNC, &sync);

    memset(p, 0xAB, size);                     /* CPU 寫入 */

    sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW;
    xioctl(buf_fd, DMA_BUF_IOCTL_SYNC, &sync); /* 結束後，裝置（VPU／RGA…）才能安全讀 */

    /* buf_fd 可以用 Unix socket 傳給別的行程，或交給 V4L2／DRM／RGA 匯入 */

    /* [E] */
    munmap(p, size);
    close(buf_fd);
    close(heap);
    return 0;
}
```

Python 版本（不想寫 C 時快速驗證用，需自行組命令值）：

```python
# dmaheap_py.py — 用 fcntl.ioctl 呼叫 DMA_HEAP_IOCTL_ALLOC
import fcntl, os, struct

# 手動組 _IOWR('H', 0, struct dma_heap_allocation_data)
# 結構： u64 len; u32 fd; u32 fd_flags; u64 heap_flags  → 24 bytes，格式 "<QIIQ"
_IOC_WRITE, _IOC_READ = 1, 2
def IOC(d, t, nr, size):          # dir<<30 | size<<16 | type<<8 | nr（x86／ARM 配置）
    return (d << 30) | (size << 16) | (ord(t) << 8) | nr

FMT = "<QIIQ"
DMA_HEAP_IOCTL_ALLOC = IOC(_IOC_READ | _IOC_WRITE, 'H', 0, struct.calcsize(FMT))

heap = os.open("/dev/dma_heap/system", os.O_RDWR | os.O_CLOEXEC)
buf = bytearray(struct.pack(FMT, 4 * 1024 * 1024, 0, os.O_RDWR | os.O_CLOEXEC, 0))
fcntl.ioctl(heap, DMA_HEAP_IOCTL_ALLOC, buf, True)   # True：允許核心寫回 buf
length, dmabuf_fd, _, _ = struct.unpack(FMT, buf)
print("dma-buf fd =", dmabuf_fd)
```

> 上面的位元配置僅適用 x86／ARM。正式專案請用 C 標頭的巨集，或確認平台後再手算。

---

## 7. 其他常見 ioctl 例子

| 子系統 | 命令 | 用途 | 筆記 |
| --- | --- | --- | --- |
| V4L2 | `VIDIOC_QUERYCAP`／`VIDIOC_REQBUFS`／`VIDIOC_QBUF`／`VIDIOC_DQBUF` | 查詢能力、配置緩衝、排入／取出 | [[V4L2M2M]]、[[v4l2_format]] |
| DRM | `DRM_IOCTL_MODE_*`、`DRM_IOCTL_PRIME_*` | 顯示控制、buffer 匯出匯入 | [[DRM_PRIME]]、[[drm_h標頭檔解析]] |
| VFIO | `VFIO_IOMMU_MAP_DMA` 等 | 使用者空間 IOMMU 映射 | [[IOMMU]] |
| 終端機 | `TIOCGWINSZ`、`TCGETS` | 取得視窗大小、終端屬性 | — |
| 檔案／網路 | `FIONREAD`、`SIOCGIFADDR` | 可讀位元組數、網卡位址 | — |

用 `strace` 可直接看到 ioctl 呼叫，且會解碼命令名稱：

```bash
strace -e trace=ioctl ./dmaheap_demo
```

---

## 8. 錯誤碼速查

| errno | 常見原因 |
| --- | --- |
| `ENOTTY` | 命令不被該 fd 支援（fd 不是對應的裝置，或命令號錯） |
| `EINVAL` | 參數內容不合法、旗標未知、`size` 不符 |
| `EFAULT` | 使用者傳來的指標位址無效 |
| `EBADF` | fd 無效 |
| `EINTR` | 被訊號中斷，需重試 |
| `ENOMEM` | 核心記憶體不足 |
| `EBUSY` | 裝置忙碌 |
| `EPERM`／`EACCES` | 沒有權限（權限不足或缺 capability） |

---

## 9. 設計 ioctl 介面的注意事項

1. **結構要可擴充**：放 `flags`、`reserved`；新核心遇到未知旗標應回 `-EINVAL`，讓舊程式不會被默默忽略。
2. **固定寬度型別 + 明確 padding**，避免 32／64 位元佈局不一致（見 [[Application_binary_interface]]）。
3. **指標用 `__u64`**，核心端用 `u64_to_user_ptr()` 轉換。
4. 版本管理：新增命令而不是改舊命令的結構；舊命令的 `size` 一變，命令值就變了。
5. **避免 ioctl 過度膨脹**：資料搬運走 `read/write/mmap`，狀態資訊走 sysfs，事件通知走 `poll/eventfd`。
6. 安全：每個命令都要驗證參數、檢查權限，所有使用者資料視為不可信。

替代方案比較：

| 方式 | 優點 | 缺點 |
| --- | --- | --- |
| ioctl | 簡單、延遲低、可同步回傳結果 | 介面鬆散、命令號需管理、難擴充 |
| sysfs | 文字化、易查看 | 不適合大量或結構化資料 |
| netlink | 非同步、有多播 | 較複雜 |
| `io_uring` 的 `uring_cmd` | 非同步批次 | 新機制、驅動支援尚在擴展 |

---

## 10. 日文／英文用語（學習用）

| 中文 | English | 日本語 |
| --- | --- | --- |
| 系統呼叫 | system call | システムコール |
| 檔案描述子 | file descriptor | ファイルディスクリプタ |
| 裝置檔 | device file | デバイスファイル |
| 錯誤碼 | error code | エラーコード |
| 參數結構 | argument structure | 引数構造体（ひきすうこうぞうたい） |

> 例句（英）：Return -ENOTTY for any ioctl command the driver does not recognize.
> 例句（日）：ドライバが認識しないioctlコマンドには -ENOTTY を返します。

---

## 延伸閱讀

- [[IOMMU]]：dma-buf 匯入時如何建立 IOVA 映射
- [[dma-heap]]、[[使用者空間中的DMA-BUF]]、[[zero_copy]]
- [[fcntl-linux]]、[[APUE]]、[[Linux_核心揭密]]
- 核心文件：`Documentation/userspace-api/ioctl/ioctl-number.rst`、`Documentation/driver-api/ioctl.rst`
