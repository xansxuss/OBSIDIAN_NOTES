---
title: cuFile 詳細介紹
source: https://docs.nvidia.com/gpudirect-storage/best-practices-guide
author:
published:
created: 2026-10-27
description: 整理 NVIDIA cuFile（GPUDirect Storage）的架構、API 分類、呼叫順序、IO 模式選擇、設定檔與非同步範例。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage
tags:
  - cuFile
  - GPUDirect-Storage
  - GDS
  - CUDA
  - API
  - 非同步IO
  - NVMe
  - compat-mode
---

# cuFile 詳細介紹

> 本筆記的實機驗證（RTX 4070 SUPER、compat mode）見 [[cuFile_GDS環境驗證與compat_mode]]。
> 標示「依官方文件為準」的項目，是我沒有在本機實測的內容，使用前請對照你安裝版本的文件。

## 1. 定位與組成

**cuFile** 是 NVIDIA **GPUDirect Storage（GDS）** 提供給應用程式使用的 C API，讓資料由儲存裝置透過 DMA 直接進入（或離開）GPU 記憶體，不必先繞經系統記憶體。DMA 的基本概念可參考 [[使用者空間中的DMA-BUF]]。

| 元件 | 說明 | 你機器上的狀態 |
|---|---|---|
| `libcufile`、`libcufile-dev` | 使用者空間函式庫與 `cufile.h` 標頭檔 | 已安裝（1.11.0.15） |
| `nvidia-fs` 核心模組 | 負責 GPU 記憶體與儲存裝置之間的 P2P DMA | **未安裝** |
| `/etc/cufile.json` | cuFile 的設定檔 | 依 `gdscheck` 輸出為預設值 |
| `gds-tools` | `gdscheck`、`gdsio`、`gds_stats` 等工具 | 已安裝 |
| `cufile.log` | 執行時的紀錄檔（預設在程式執行目錄） | 可看到 `running in compatible mode` |

官方文件說明的 API 性質：

- 所有 API 都是 **thread-safe**。
- 所有 API 都從 **CPU 端呼叫**，不能在 GPU kernel 內呼叫。
- 命名沿用 CUDA Driver API 的風格：`cuFile` 開頭加駝峰式（camel case）。

## 2. 資料路徑與三種運作模式

```
傳統路徑：   NVMe ──DMA──▶ 系統記憶體(page cache) ──cudaMemcpy──▶ GPU 記憶體
GDS 直通：   NVMe ──────────────DMA（P2P）─────────────────────▶ GPU 記憶體
compat mode：NVMe ─▶ 系統記憶體（cuFile 內部的 POSIX 緩衝池）─▶ GPU 記憶體
```

| 模式 | 條件 | 效果 |
|---|---|---|
| GDS 直通 | 有 `nvidia_fs`、支援的檔案系統與硬體、檔案用 `O_DIRECT` 開啟 | 低 CPU 負擔、較高吞吐 |
| compat mode | 不滿足直通條件，且設定檔允許退回 | API 行為相同，資料經 CPU，沒有加速 |
| 強制 compat mode | 設定 `force_compat_mode` 為 true | 不論硬體是否支援，都走 CPU 路徑 |

compat mode 的價值：同一份程式碼在沒有 GDS 的開發機與有 GDS 的正式機都能跑，不需要修改。

## 3. 支援的儲存類型

`gdscheck.py -p` 的 `DRIVER CONFIGURATION` 會列出下列項目，各自顯示 Supported／Unsupported：

| 類別 | 項目 |
|---|---|
| 本機儲存 | NVMe、SCSI、ScaleFlux CSD |
| 網路／分散式 | NVMeOF、NFS、NVMesh、DDN EXAScaler（Lustre）、IBM Spectrum Scale、BeeGFS、WekaFS |
| 其他 | Userspace RDMA（含 Mellanox PeerDirect） |

本機 ext4 + NVMe 在有 `nvidia_fs` 且條件符合時才會顯示 `NVMe : Supported`。你的機器沒有 `nvidia_fs`，所以全部為 Unsupported。

## 4. API 分類

### 4.1 驅動管理

| 函式 | 功能 |
|---|---|
| `cuFileDriverOpen` | 初始化驅動，**每個行程只呼叫一次**，且必須在其他 cuFile API 之前 |
| `cuFileDriverClose` | 釋放驅動資源（未呼叫時，行程結束會隱含釋放） |
| `cuFileDriverGetProperties` | 取得驅動屬性（含 `nvidia-fs` 版本，`CUfileDrvProps_t`） |
| `cuFileDriverSetPollMode`、`cuFileDriverSetMaxDirectIOSize`、`cuFileDriverSetMaxCacheSize`、`cuFileDriverSetMaxPinnedMemSize` | 於執行時調整輪詢模式與各項大小上限（依官方文件為準） |
| `cuFileGetVersion` | 取得 cuFile 函式庫版本 |
| `cuFileGetParameter*`／`cuFileSetParameter*` | 讀寫設定參數（依官方文件為準） |

### 4.2 檔案控制碼（handle）

| 函式 | 功能 |
|---|---|
| `cuFileHandleRegister(&fh, &descr)` | 把檔案描述子轉成 `CUfileHandle_t`，同時檢查該檔案所在掛載點能否走 GDS。**每個 fd 只建立一個 handle** |
| `cuFileHandleDeregister(fh)` | 取消註冊 |

`CUfileDescr_t` 描述檔案來源：`type` 填 `CU_FILE_HANDLE_TYPE_OPAQUE_FD` 時，用 `handle.fd` 傳入 POSIX 檔案描述子。`CUfileHandle_t` 是不透明型別（概念見 [[C++_Opaque_Handle_不透明控制程式碼）]]）。

### 4.3 緩衝區註冊

| 函式 | 功能 |
|---|---|
| `cuFileBufRegister(ptr, size, flags)` | 註冊 GPU 緩衝區，讓第三方裝置（這裡是儲存裝置）能對它做 DMA |
| `cuFileBufDeregister(ptr)` | 取消註冊 |

- 官方文件指出**明確註冊是選用的**：未註冊的緩衝區會在第一次使用（例如 `cuFileRead`）時才註冊，或使用內部預先註冊的中介 GPU 緩衝區。
- 預先註冊可省下每次 IO 的註冊開銷，適合反覆使用同一塊緩衝區的情境（如固定大小的環形緩衝，參考 [[zerocopy_pipeline_in_cuda]]）。

### 4.4 同步 IO

| 函式 | 功能 |
|---|---|
| `cuFileRead(fh, devPtr, size, file_offset, devPtr_offset)` | 從檔案讀到 GPU，**阻塞到完成** |
| `cuFileWrite(fh, devPtr, size, file_offset, devPtr_offset)` | 從 GPU 寫入檔案 |

回傳值是實際傳輸的位元組數；**負值代表錯誤**（細節依官方文件為準）。

### 4.5 串流（stream）非同步 IO

| 函式 | 功能 |
|---|---|
| `cuFileStreamRegister(stream, flags)` | 向 cuFile 註冊一個 CUDA stream |
| `cuFileReadAsync` / `cuFileWriteAsync` | 把讀／寫排入 stream，**提交與完成都是非同步** |
| `cuFileStreamDeregister(stream)` | 取消註冊 |

- 參數 `size`、`file_offset`、`bufPtr_offset`、`bytes_read` 都是**指標**，指向的變數在操作完成前必須保持有效。
- 排在同一個 stream 上的 kernel 會等讀取完成才執行，可把「讀檔 → 運算」串成一條流程（stream 概念見 [[cudaStream_t]]、[[cudaStreamCreateWithFlags]]）。
- `StreamRegister` 的 `flags` 可宣告某些參數固定不變以利最佳化（依官方文件為準），`0` 為最保守的選擇。

### 4.6 批次（batch）IO

| 函式 | 功能 |
|---|---|
| `cuFileBatchIOSetUp(&batch, nr)` | 建立可容納 `nr` 個 IO 的批次 |
| `cuFileBatchIOSubmit` | 一次提交多個 IO |
| `cuFileBatchIOGetStatus` | 輪詢完成狀態 |
| `cuFileBatchIOCancel` | 取消尚未完成的 IO |
| `cuFileBatchIODestroy` | 釋放批次 |

官方文件另有一章列出批次 API 的已知限制，使用前請先閱讀。

## 5. 呼叫順序與生命週期

```mermaid
flowchart TD
    A[cuFileDriverOpen] --> B["open(O_DIRECT)"]
    B --> C[cuFileHandleRegister]
    C --> D["cudaMalloc + cuFileBufRegister（選用）"]
    D --> E{IO 模式}
    E -->|同步| F[cuFileRead / cuFileWrite]
    E -->|串流| G["cuFileStreamRegister → cuFileReadAsync / WriteAsync"]
    E -->|批次| H["cuFileBatchIOSetUp → Submit → GetStatus"]
    F --> I[清理：反向釋放]
    G --> I
    H --> I
    I --> J[cuFileDriverClose]
```

官方文件的規則整理：

| 規則 | 說明 |
|---|---|
| 驅動只開一次 | `cuFileDriverOpen` 每個行程呼叫一次，且在其他 API 之前 |
| 不可重複註冊 | 對已註冊的驅動、檔案或緩衝區再註冊，會回傳錯誤 |
| 不可釋放未註冊的資源 | 對從未註冊的對象做 Deregister，也會回傳錯誤 |
| 錯誤時輸出參數未定義 | 出錯時輸出參數處於未定義狀態，沒有其他副作用，所以**一定要檢查回傳值** |
| 一個 fd 一個 handle | 不要對同一個 fd 重複建立 handle |
| 清理順序 | 與建立順序相反：buffer → handle → fd → driver |

## 6. IO 模式如何選擇

依官方 Best Practices Guide 的整理：

| 模式 | API | 適合 | 缺點 |
|---|---|---|---|
| 同步 | `cuFileRead` / `cuFileWrite` | 中等大小（約 64 KB 以上）的 IO | 擴充性受 CPU 執行緒數限制；4 KB～64 KB 的小 IO 每位元組的 CPU 成本較高 |
| 批次 | `cuFileBatchIO*` | 大量小 IO 一次提交 | 程式較複雜：要提交後輪詢完成狀態 |
| 串流 | `cuFileStreamRegister`、`cuFileReadAsync`、`cuFileWriteAsync` | 與 CUDA stream 整合，提交與完成皆非同步 | 需管理參數指標的生命週期 |

## 7. 對齊與 `O_DIRECT` 要求

- 要走直通路徑，檔案必須用 `O_DIRECT` 開啟，繞過 page cache。
- `O_DIRECT` 要求 **檔案偏移、讀取長度、CPU 緩衝區位址** 都對齊（一般為 512 或 4096 位元組）。學習時用 4 KiB 的倍數最安全，對齊概念見 [[CPP&CUDA資料對齊]]。
- 檔案系統為 ext4 時，NVIDIA 文件要求 `data=ordered`。這是 ext4 的預設值，不會顯示在 `findmnt` 的選項，所以 `cufile.log` 可能出現 `mount option not found in mount table`，詳見 [[cuFile_GDS環境驗證與compat_mode]]。

## 8. 設定檔（`/etc/cufile.json`）重要參數

下表參數名稱取自本機 `gdscheck.py -p` 的輸出（顯示的是 `gdscheck` 的格式，`cufile.json` 內的鍵名與階層依版本可能不同，**請以 `/etc/cufile.json` 實際內容為準**）。

| 參數（gdscheck 顯示名稱） | 本機值 | 意義 |
|---|---|---|
| `properties.use_compat_mode` | true | 不支援直通時是否退回 compat mode |
| `properties.force_compat_mode` | false | 是否強制走 compat mode |
| `properties.max_direct_io_size_kb` | 16384 | 單次直通 IO 的最大大小（KB），較大的請求會被拆分 |
| `properties.max_device_cache_size_kb` | 131072 | 每個 GPU 的內部快取大小上限（KB） |
| `properties.max_device_pinned_mem_size_kb` | 33554432 | 每個 GPU 可 pin 的記憶體上限（KB） |
| `properties.use_poll_mode` / `poll_mode_max_size_kb` | false / 4 | 小 IO 是否改用輪詢完成，以及套用的大小門檻 |
| `properties.max_batch_io_size` / `max_batch_io_timeout_msecs` | 128 / 5 | 批次 API 的上限與逾時 |
| `properties.posix_pool_slab_size_kb`、`slab_count` | `4 1024 16384`、`128 64 32` | compat mode 使用的 POSIX 緩衝池，三種大小各配置的數量 |
| `execution.max_io_threads` | 4 | cuFile 內部 IO 執行緒數 |
| `execution.max_io_queue_depth` | 128 | IO 佇列深度 |
| `execution.parallel_io` | true | 是否把大請求拆成平行的子請求 |
| `execution.min_io_threshold_size_kb` | 8192 | 超過此大小的請求才拆成平行 IO |
| `execution.max_request_parallelism` | 4 | 單一請求最多拆成幾個平行子請求 |
| `profile.cufile_stats` / `profile.nvtx` | 0 / false | 是否收集統計、輸出 NVTX 標記 |
| `properties.force_odirect_mode`、`prefer_iouring` | false、false | 是否強制 `O_DIRECT`、是否優先使用 io_uring（compat 路徑） |

## 9. 工具

| 工具 | 位置 | 用途 |
|---|---|---|
| `gdscheck.py -p` | `/usr/local/cuda/gds/tools/` | 檢查平台、驅動、檔案系統支援與設定 |
| `gdsio` | 同上 | 吞吐量與延遲基準測試，可比較 GPU Direct 與 CPU 路徑 |
| `gds_stats` | 同上 | 檢視 GDS 傳輸統計 |
| `gds_log_collection.py` | 同上 | 蒐集 log 與環境資訊，回報問題用 |
| `gds_perf.sh`、`run_gdsio.cfg`、`*.gdsio` | 同上 | 範例設定與批次測試腳本 |
| `/proc/driver/nvidia-fs/stats` | 核心模組提供 | 有 `nvidia_fs` 時，用傳輸計數確認是否真的走 GDS |

## 10. 範例：串流 API 非同步讀檔

> 這份程式**我沒有在本機編譯實測**（沙箱沒有 `cufile.h`）。請在你的機器編譯，並以 `cufile.log` 與回傳值確認。

### 10.1 前置

```bash
dd if=/dev/urandom of=data.bin bs=1M count=64
gcc cufile_async.c -o cufile_async \
    -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcufile -lcudart
./cufile_async
```

### 10.2 完整程式碼

```c
/* 檔案：cufile_async.c
 * 功能：用 cuFile 串流 API 在 CUDA stream 上非同步讀檔到 GPU
 * 編譯：gcc cufile_async.c -o cufile_async \
 *        -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcufile -lcudart
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <unistd.h>
#include <stdio.h>
#include <sys/types.h>
#include <cuda_runtime.h>
#include <cufile.h>

int main(void)
{
    const size_t size = 1 << 20;
    void *dev_buf = 0;
    cudaStream_t stream;
    CUfileDescr_t descr = {0};
    CUfileHandle_t fh;

    size_t  io_size    = size;
    off_t   file_off   = 0;
    off_t   buf_off    = 0;
    ssize_t bytes_read = 0;

    if (cuFileDriverOpen().err != CU_FILE_SUCCESS) return 1;

    int fd = open("data.bin", O_RDONLY | O_DIRECT);
    if (fd < 0) return 2;
    descr.handle.fd = fd;
    descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
    if (cuFileHandleRegister(&fh, &descr).err != CU_FILE_SUCCESS) return 3;

    if (cudaMalloc(&dev_buf, size) != cudaSuccess) return 4;
    if (cuFileBufRegister(dev_buf, size, 0).err != CU_FILE_SUCCESS) return 5;
    if (cudaStreamCreate(&stream) != cudaSuccess) return 6;
    if (cuFileStreamRegister(stream, 0).err != CU_FILE_SUCCESS) return 7;

    if (cuFileReadAsync(fh, dev_buf, &io_size, &file_off, &buf_off,
                        &bytes_read, stream).err != CU_FILE_SUCCESS) return 8;

    cudaStreamSynchronize(stream);
    printf("非同步讀取完成: %zd 位元組 (預期 %zu)\n", bytes_read, size);

    cuFileStreamDeregister(stream);
    cudaStreamDestroy(stream);
    cuFileBufDeregister(dev_buf);
    cudaFree(dev_buf);
    cuFileHandleDeregister(fh);
    close(fd);
    cuFileDriverClose();
    return 0;
}
```

### 10.3 程式碼功能分類

| 分類 | 行號 | 使用的 API |
|---|---|---|
| 前置（標頭、變數） | 6～25 | `_GNU_SOURCE`、各項 IO 參數變數 |
| 初始化 | 27 | `cuFileDriverOpen` |
| 檔案處理 | 29～33 | `open(O_DIRECT)`、`cuFileHandleRegister` |
| 記憶體與 stream 準備 | 35～38 | `cudaMalloc`、`cuFileBufRegister`、`cudaStreamCreate`、`cuFileStreamRegister` |
| 傳輸（非同步） | 40～41 | `cuFileReadAsync` |
| 等待與輸出 | 43～44 | `cudaStreamSynchronize` |
| 清理 | 46～53 | 反向釋放 |

### 10.4 逐行說明

**前置（第 1～25 行）**

| 行 | 說明 |
|---|---|
| 6 | `_GNU_SOURCE` 必須在所有 `#include` 之前，`O_DIRECT` 才會被定義 |
| 7～8 | `fcntl.h` 提供 `open`、`O_DIRECT`；`unistd.h` 提供 `close` |
| 9 | `stdio.h` 僅為了 `printf` 輸出結果 |
| 10 | `sys/types.h`：提供 `off_t`、`ssize_t` 型別，非同步 API 的參數用到它們 |
| 11～13 | `cuda_runtime.h`（CUDA Runtime）與 `cufile.h`（cuFile API） |
| 16 | `size` 為 1 MiB，是 4 KiB 的倍數，符合 `O_DIRECT` 對齊 |
| 17 | `dev_buf`：指向 GPU 記憶體的指標 |
| 18 | `cudaStream_t stream`：CUDA stream 控制碼（見 [[cudaStream_t]]） |
| 19 | `descr` 以 `{0}` 清零，避免未使用欄位有垃圾值 |
| 20 | `fh`：cuFile 檔案控制碼 |
| 22～25 | 非同步 API 的四個參數都是**指標**，所以先宣告成區域變數再傳位址。`io_size` 要讀的位元組數、`file_off` 檔案內偏移、`buf_off` GPU 緩衝區內偏移、`bytes_read` 用來接收實際讀到的位元組數（操作完成後才有值）。這些變數必須在操作完成前一直存在，因此放在 `main` 的區域變數即可，不能放在已返回的函式裡 |

**[初始化]（第 27 行）**

| 行 | 說明 |
|---|---|
| 27 | `cuFileDriverOpen()` 回傳 `CUfileError_t`，直接取 `.err` 與 `CU_FILE_SUCCESS` 比較，失敗回傳 1 |

**[檔案處理]（第 29～33 行）**

| 行 | 說明 |
|---|---|
| 29 | 以 `O_RDONLY \| O_DIRECT` 開檔，繞過 page cache |
| 30 | `fd < 0` 表示開檔失敗，回傳 2 |
| 31～32 | 把 `fd` 與類型 `CU_FILE_HANDLE_TYPE_OPAQUE_FD`（一般 POSIX fd）填入 `descr` |
| 33 | `cuFileHandleRegister` 註冊成 `fh`，失敗回傳 3 |

**[記憶體與 stream 準備]（第 35～38 行）**

| 行 | 說明 |
|---|---|
| 35 | `cudaMalloc` 配置 1 MiB 的 GPU 記憶體，失敗回傳 4 |
| 36 | `cuFileBufRegister(dev_buf, size, 0)` 預先註冊 GPU 緩衝區，失敗回傳 5 |
| 37 | `cudaStreamCreate(&stream)` 建立 stream，失敗回傳 6 |
| 38 | `cuFileStreamRegister(stream, 0)` 向 cuFile 註冊此 stream；`0` 表示不宣告任何固定參數（最保守），失敗回傳 7 |

**[傳輸]（第 40～41 行）**

| 行 | 說明 |
|---|---|
| 40～41 | `cuFileReadAsync(fh, dev_buf, &io_size, &file_off, &buf_off, &bytes_read, stream)`：參數依序為控制碼、GPU 緩衝區、讀取大小的指標、檔案偏移的指標、緩衝區偏移的指標、接收實際位元組數的指標、stream。**此呼叫只是把讀取排進 stream 就返回**，不代表資料已到達；`.err` 只代表提交是否成功，失敗回傳 8 |

**[等待與輸出]（第 43～44 行）**

| 行 | 說明 |
|---|---|
| 43 | `cudaStreamSynchronize(stream)` 等 stream 上所有工作完成，此時讀取才真的結束，`bytes_read` 才有有效值。若要重疊運算，可在此之前在同一個 stream 排入 kernel，它會等讀取完成後才執行 |
| 44 | 印出實際位元組數與預期值。`%zd` 對應 `ssize_t`，`%zu` 對應 `size_t` |

**[清理]（第 46～53 行）**

| 行 | 說明 |
|---|---|
| 46 | `cuFileStreamDeregister` 取消 stream 註冊 |
| 47 | `cudaStreamDestroy` 銷毀 stream |
| 48 | `cuFileBufDeregister` 取消緩衝區註冊（要在 `cudaFree` 之前） |
| 49 | `cudaFree` 釋放 GPU 記憶體 |
| 50 | `cuFileHandleDeregister` 取消檔案控制碼 |
| 51 | `close(fd)` 關閉檔案 |
| 52 | `cuFileDriverClose` 最後關閉驅動，與第 27 行成對 |
| 53 | `return 0` 全部成功 |

**結束碼對照**：1 驅動開啟失敗、2 開檔失敗、3 handle 註冊失敗、4 `cudaMalloc` 失敗、5 緩衝區註冊失敗、6 建 stream 失敗、7 stream 註冊失敗、8 提交非同步讀取失敗。

> 限制：此範例遇到錯誤直接 `return`，不會執行後面的清理；正式程式建議改用 `goto cleanup`。完成後也沒有再用 `memcmp` 驗證資料正確性，驗證方式可沿用 [[cuFile_GDS環境驗證與compat_mode]] 的 `pread` 比對。

## 11. 與其他資料載入方式比較

| 方式 | 資料路徑 | 特點 |
|---|---|---|
| `read` + `cudaMemcpy` | 磁碟 → 系統記憶體 → GPU | 最通用，需要兩次搬移 |
| `read` 進 pinned memory + `cudaMemcpyAsync` | 磁碟 → pinned → GPU | 可與運算重疊，仍經過 CPU 記憶體 |
| `mmap` + `cudaHostRegister` | page cache 映射 | 避免一次拷貝，但受 page cache 行為影響 |
| Unified Memory | 由驅動分頁遷移 | 程式簡單，見 [[Unified_Memory_by_cuda]] |
| **cuFile** | 磁碟 ↔ GPU（直通或 compat） | 有硬體支援時最省 CPU；沒有時行為相容 |
| KvikIO | cuFile 的 C++／Python 封裝 | RAPIDS 專案提供，底層呼叫 cuFile，並有無 cuFile 時的退回機制（依官方文件為準） |

## 12. 與硬體解碼 pipeline 的關聯

- NVDEC 的輸入是壓縮位元串流，資料量小，I/O 通常不是瓶頸，cuFile 的收益有限。架構背景見 [[NVIDIA硬體解編碼器架構]]、[[x86_NVIDIA_dGPU_硬體解編碼研究筆記]]、[[NvDecoder類別解析]]。
- 較適合的情境：讀取**未壓縮的原始影格**、大型張量資料、模型檢查點（checkpoint）。
- 在沒有 `nvidia_fs` 的 RTX 4070 SUPER 上，這些情境不會有加速，但 API 流程可先開發完成。

## 13. 參考資料

- NVIDIA GPUDirect Storage Best Practices Guide：https://docs.nvidia.com/gpudirect-storage/best-practices-guide
- NVIDIA cuFile API Reference（PDF，隨 CUDA 版本發佈，如 11.8 版）：https://docs.nvidia.com/cuda/archive/11.8.0/pdf/cuFile_API.pdf
- GPUDirect Storage Installation and Troubleshooting Guide（同站台）

## 14. 相關筆記

- [[cuFile_GDS環境驗證與compat_mode]]
- [[zerocopy_pipeline_in_cuda]]
- [[GPU記憶體讀取路徑]]
- [[GPU記憶體寫入路徑]]
- [[Unified_Memory_by_cuda]]
- [[CPP&CUDA資料對齊]]
- [[使用者空間中的DMA-BUF]]
