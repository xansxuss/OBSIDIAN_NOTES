---
title: drm.h 標頭檔解析
source: https://raw.githubusercontent.com/torvalds/linux/master/include/uapi/drm/drm.h
author: Rickard E. (Rik) Faith 等（Linux kernel DRM 子系統）
published: 
created: 2026-10-30
description: Linux uapi 的 drm/drm.h 依功能分類解析，重點說明 drm_prime_handle、ioctl 編碼、GEM、capability、syncobj 與事件機制。
categorization: foundation／OS／DMA（Linux DRM uapi 標頭檔、ioctl ABI）
tags:
  - DRM
  - drm-h
  - ioctl
  - PRIME
  - GEM
  - syncobj
  - uapi
  - Linux-kernel
---

# drm.h 標頭檔解析

> 檔案：`include/uapi/drm/drm.h`（約 1480 行，行號以抓取時的 master 版本為準）。
> 這是 **uapi header**（user-kernel 共用 ABI），結構大小與欄位一旦公開就不能改。
> PRIME 整體概念見 [[DRM_PRIME]]；dma-buf 背景見 [[使用者空間中的DMA-BUF]]；讀 SDK 標頭檔的方法見 [[SDK標頭檔閱讀教學]]。

## 1. 檔頭與平台相容（約 20～46 行）

| 項目 | 說明 |
|---|---|
| `__KERNEL__` / `__linux__` 分支 | 都引入 `<linux/types.h>` 取得 `__u32`、`__s32`、`__u64` 等固定寬度型別 |
| `<asm/ioctl.h>` | 提供 `_IO`、`_IOR`、`_IOW`、`_IOWR` |
| BSD 分支 | 沒有 `<linux/types.h>`，改用 `<stdint.h>` 自行定義 `__u32` 等別名 |
| `drm_handle_t` | Linux 為 `unsigned int`，BSD 為 `unsigned long`，僅用於舊式 map |
| `extern "C"` | 讓 C++ 引入時不做名稱修飾 |

## 2. 基本常數與型別（約 48～67 行）

| 項目 | 說明 |
|---|---|
| `DRM_NAME "drm"` | 核心、`/dev`、`/proc` 中的名稱 |
| `DRM_MIN_ORDER 5`／`DRM_MAX_ORDER 22` | 舊 DMA buffer 大小範圍，32 B～4 MB |
| `_DRM_LOCK_HELD`／`_DRM_LOCK_CONT` | 硬體鎖旗標（最高兩個 bit） |
| `drm_context_t`、`drm_drawable_t`、`drm_magic_t` | 皆為 `unsigned int` 別名 |

## 3. 舊式 DRI1 結構（約 69～585 行）

現代驅動與應用幾乎不用，但 ABI 必須永久保留。

| 結構 | 用途 |
|---|---|
| `drm_clip_rect` | 裁剪矩形，因相容性不可修改 |
| `drm_hw_lock` | 硬體鎖，`padding[60]` 補滿 64 B cache line，避免 false sharing |
| `drm_version` | `DRM_IOCTL_VERSION` 參數；`name`／`date`／`desc` 為 `char __user *`，需先自備緩衝區（常呼叫兩次：先取長度再取內容） |
| `drm_map`、`drm_buf_*`、`drm_dma` | 舊記憶體映射與 DMA buffer 管理 |
| `drm_ctx*`、`drm_draw`、`drm_lock` | 舊 context／drawable／鎖 |
| `drm_auth` | `magic` 認證，讓非 master client 取得權限 |
| `drm_wait_vblank`（union） | 等待 vblank，union 同時含 request 與 reply |
| `drm_agp_*`、`drm_scatter_gather` | AGP 與 SG，已淘汰 |

## 4. GEM 相關（約 587～645 行）

| 結構 | 說明 |
|---|---|
| `drm_gem_close { handle; pad; }` | `DRM_IOCTL_GEM_CLOSE`，釋放 handle；`pad` 補齊 8 bytes |
| `drm_gem_flink { handle; name; }` | 建立**全域數字名稱**；名稱不持有參照；任何程序可猜名稱，**有安全問題**，已被 PRIME 取代 |
| `drm_gem_open { name; handle; size; }` | 用全域名稱開啟物件，handle 持有參照 |
| `drm_gem_change_handle { handle; new_handle; }` | 把 handle 換成指定的未使用值，舊 handle 被關閉；之後 `PRIME_FD_TO_HANDLE` 回傳新 handle |

## 5. Capability 查詢（約 647～810 行）

```c
struct drm_get_cap {
    __u64 capability;   // 輸入：要查哪一項
    __u64 value;        // 輸出：結果
};
```

| 巨集 | 值 | 意義 |
|---|---|---|
| `DRM_CAP_DUMB_BUFFER` | 0x1 | 支援 dumb buffer |
| `DRM_CAP_PRIME` | 0x5 | PRIME 能力位元欄 |
| `DRM_PRIME_CAP_IMPORT` | 0x1 | 支援 `PRIME_FD_TO_HANDLE` |
| `DRM_PRIME_CAP_EXPORT` | 0x2 | 支援 `PRIME_HANDLE_TO_FD` |
| `DRM_CAP_TIMESTAMP_MONOTONIC` | 0x6 | vblank 時間戳用 `CLOCK_MONOTONIC`（核心 4.15 起恆為 1） |
| `DRM_CAP_ADDFB2_MODIFIERS` | 0x10 | `ADDFB2` 支援 modifier |
| `DRM_CAP_SYNCOBJ`／`SYNCOBJ_TIMELINE` | 0x13／0x14 | 支援 syncobj／timeline |

- **核心 6.6 起 `DRM_PRIME_CAP_IMPORT`、`DRM_PRIME_CAP_EXPORT` 恆為設定**；6.6 之前要先查 `DRM_CAP_PRIME`。
- cap 有設不代表所有 handle 都能匯出／匯入，仍可能因驅動限制失敗。
- `DRM_IOCTL_SET_CLIENT_CAP`（`drm_set_client_cap`）是 **client 主動宣告**自己支援的功能，如 `DRM_CLIENT_CAP_UNIVERSAL_PLANES`、`DRM_CLIENT_CAP_ATOMIC`。

## 6. PRIME 結構（約 912～922 行）

```c
#define DRM_RDWR O_RDWR
#define DRM_CLOEXEC O_CLOEXEC
struct drm_prime_handle {
	__u32 handle;

	/** Flags.. only applicable for handle->fd */
	__u32 flags;

	/** Returned dmabuf file descriptor */
	__s32 fd;
};
```

| 行 | 說明 |
|---|---|
| `DRM_RDWR` | 借用 `open()` 旗標，匯出的 dma-buf 可讀寫（才能 `mmap` 寫入） |
| `DRM_CLOEXEC` | `exec()` 時自動關閉，避免 fd 洩漏給子程序 |
| `handle` | 匯出時為**輸入**；匯入時為**輸出** |
| `flags` | **只在 handle → fd 方向有意義**，匯入時不使用 |
| `fd` | **有號**（`__s32`）；匯出時為輸出，匯入時為輸入 |

結構共 **12 bytes**，無 padding。

### 兩個 ioctl 的核心語意（約 1143～1175 行註解）

```c
#define DRM_IOCTL_PRIME_HANDLE_TO_FD    DRM_IOWR(0x2d, struct drm_prime_handle)
#define DRM_IOCTL_PRIME_FD_TO_HANDLE    DRM_IOWR(0x2e, struct drm_prime_handle)
```

- 匯出可能因驅動因素失敗（例如該 handle 不支援匯出，但其他 handle 可以）。
- **`FD_TO_HANDLE`：若已有 handle 指向同一塊記憶體物件，直接回傳既有 handle。**
- 因此處理任意 dma-buf 的 userspace 必須**自己維護 handle 查詢表並做參照計數**；否則重複匯入後呼叫 `GEM_CLOSE`，會把別處仍在使用的 handle 關掉。
- 匯入失敗的例子：驅動只支援匯入「在本 DRM 裝置配置」的 dma-buf。

## 7. ioctl 號碼編碼（約 1076～1082 行）

```c
#define DRM_IOCTL_BASE   'd'
#define DRM_IO(nr)           _IO(DRM_IOCTL_BASE,nr)
#define DRM_IOR(nr,type)     _IOR(DRM_IOCTL_BASE,nr,type)
#define DRM_IOW(nr,type)     _IOW(DRM_IOCTL_BASE,nr,type)
#define DRM_IOWR(nr,type)    _IOWR(DRM_IOCTL_BASE,nr,type)
```

| bit 範圍 | 欄位   | 說明                             |
| ------ | ---- | ------------------------------ |
| 31–30  | 方向   | `_IOW` 寫入、`_IOR` 讀回、`_IOWR` 雙向 |
| 29–16  | 大小   | 參數結構 `sizeof`                  |
| 15–8   | type | 固定 `'d'`（0x64）                 |
| 7–0    | nr   | 編號                             |

| ioctl                          | nr   | 方向  | 大小  | 完整值          |
| ------------------------------ | ---- | --- | --- | ------------ |
| `DRM_IOCTL_PRIME_HANDLE_TO_FD` | 0x2d | 讀寫  | 12  | `0xC00C642D` |
| `DRM_IOCTL_PRIME_FD_TO_HANDLE` | 0x2e | 讀寫  | 12  | `0xC00C642E` |

> 結構大小進入 ioctl 號碼，所以**結構大小不能改**，否則舊程式會呼叫失敗。

## 8. ioctl 編號分區（約 1082～1360 行）

| nr 範圍           | 類別                    | 例子                                             |
| --------------- | --------------------- | ---------------------------------------------- |
| `0x00～0x0d`     | 通用核心                  | VERSION、GEM_CLOSE、GET_CAP、SET_CLIENT_CAP       |
| `0x10～0x2c`     | 舊 DRI1                | LOCK、ADD_CTX、SET_MASTER、DROP_MASTER            |
| **`0x2d～0x2e`** | **PRIME**             | HANDLE_TO_FD、FD_TO_HANDLE                      |
| `0x30～0x39`     | AGP、SG                | AGP_ACQUIRE、SG_ALLOC                           |
| `0x3a～0x3c`     | vblank、sequence       | WAIT_VBLANK、CRTC_GET_SEQUENCE                  |
| `0x40～0x9f`     | **驅動專屬**              | `DRM_COMMAND_BASE`～`DRM_COMMAND_END`           |
| `0xA0～0xBE`     | **KMS（`drm_mode.h`）** | MODE_GETRESOURCES、MODE_CREATE_DUMB、MODE_ATOMIC |
| `0xBF～0xD2`     | syncobj、lease 與新增項目   | SYNCOBJ_*、MODE_CREATE_LEASE、GEM_CHANGE_HANDLE  |

```c
#define DRM_COMMAND_BASE  0x40
#define DRM_COMMAND_END   0xA0
```

- 各驅動以 `DRM_COMMAND_BASE + 驅動內編號` 放自己的 ioctl，不同驅動可重複使用編號而不衝突。
- 檔案中段 `#include "drm_mode.h"`：**`DRM_IOCTL_MODE_CREATE_DUMB`、`struct drm_mode_create_dumb` 在 `drm_mode.h`，不在 `drm.h`**。

## 9. Sync Object（約 924～1036 行）

syncobj 是 DRM 的**明確同步（explicit sync）**原語，與 dma-buf 的隱式同步（`dma_resv`）不同，Vulkan 與新版 Wayland 協定皆依賴它。

| 結構                          | 用途                                                               |
| --------------------------- | ---------------------------------------------------------------- |
| `drm_syncobj_create`        | 建立；`DRM_SYNCOBJ_CREATE_SIGNALED` 可一開始即為已觸發                       |
| `drm_syncobj_destroy`       | 釋放                                                               |
| `drm_syncobj_handle`        | handle ⇄ fd；旗標可指定 sync_file 或 timeline                           |
| `drm_syncobj_transfer`      | 在 syncobj 間搬移 timeline point                                     |
| `drm_syncobj_wait`          | 等待；`WAIT_ALL`、`WAIT_FOR_SUBMIT`、`WAIT_AVAILABLE`、`WAIT_DEADLINE` |
| `drm_syncobj_timeline_wait` | 等待 timeline 上特定 point                                            |
| `drm_syncobj_eventfd`       | fence 完成時通知 eventfd，可接 `epoll`                                   |
| `drm_syncobj_array`         | RESET、SIGNAL 批次參數                                                |

## 10. 事件機制（約 1362～1432 行）

```c
struct drm_event {
    __u32 type;     // 事件類型
    __u32 length;   // 整個事件長度（含標頭）
};
```

- 事件透過對 DRM fd 做 `read()` 取得，**只回傳完整事件**。
- `type`：`0～0x7fffffff` 為通用事件，`0x80000000` 以上為晶片專屬。

| 事件                        | 值    | 觸發時機                                |
| ------------------------- | ---- | ----------------------------------- |
| `DRM_EVENT_VBLANK`        | 0x01 | `WAIT_VBLANK` 帶 `_DRM_VBLANK_EVENT` |
| `DRM_EVENT_FLIP_COMPLETE` | 0x02 | page flip 或 atomic commit 完成        |
| `DRM_EVENT_CRTC_SEQUENCE` | 0x03 | `CRTC_QUEUE_SEQUENCE`               |

`drm_event_vblank`：`base`、`user_data`（提交時帶入、原樣返回）、`tv_sec`／`tv_usec`、`sequence`、`crtc_id`（舊核心為 0）。

## 11. 檔尾 typedef 區

`#ifndef __KERNEL__` 之下提供 `drm_xxx_t` 舊風格別名，新程式碼建議直接用 `struct drm_xxx`。

## 12. 與 DRM_PRIME 範例的對照

| 範例用到的項目 | 所在位置 |
|---|---|
| `struct drm_prime_handle`、`DRM_CLOEXEC`、`DRM_RDWR` | `drm.h` |
| `DRM_IOCTL_PRIME_HANDLE_TO_FD`／`FD_TO_HANDLE` | `drm.h` |
| `DRM_IOCTL_MODE_CREATE_DUMB`、`struct drm_mode_create_dumb` | `drm_mode.h` |
| `DMA_BUF_IOCTL_SYNC` | `<linux/dma-buf.h>`（不屬於 DRM） |

## 13. 語言學習

- uapi：user-space API（ユーザー空間API）
- ABI：application binary interface，見 [[Application_binary_interface]]
- reference counting：參照計數（参照カウント）
- 英文：「Please explain it line by line in detail.」／日文：「一行ずつ詳しく説明してください」
