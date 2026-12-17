---
title: cuFile／GDS 環境驗證與 compat mode 實測
source:
author:
published:
created: 2026-10-27
description: 在 RTX 4070 SUPER 上驗證 NVIDIA cuFile（GPUDirect Storage）環境，確認僅能走 compat mode，並逐行說明 cuFile 讀檔到 GPU 的 C 程式。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage
tags:
  - cuFile
  - GPUDirect-Storage
  - GDS
  - CUDA
  - compat-mode
  - nvidia-fs
  - NVMe
  - DMA
  - C語言
---

# cuFile／GDS 環境驗證與 compat mode 實測

## 1. 概念摘要

- **cuFile** 是 NVIDIA **GPUDirect Storage（GDS）** 的 API 函式庫（`libcufile`）。
- 傳統讀檔路徑：`儲存裝置 → 系統記憶體（page cache）→ cudaMemcpy → GPU 記憶體`。
- GDS 路徑：由 DMA 引擎直接在 `儲存裝置 ↔ GPU 記憶體` 傳輸，省掉 CPU 的 bounce buffer。DMA 概念可參考 [[使用者空間中的DMA-BUF]]。
- 若環境不支援直通，cuFile 會自動退回 **compat mode**：API 仍可呼叫、結果正確，但資料經過 CPU，**沒有加速效果**。
- GPU 端的記憶體讀寫路徑可對照 [[GPU記憶體讀取路徑]]、[[GPU記憶體寫入路徑]]；零拷貝的整體設計見 [[zerocopy_pipeline_in_cuda]]。

| 項目 | 傳統路徑 | cuFile（GDS 直通） | cuFile（compat mode） |
|---|---|---|---|
| 資料路徑 | 磁碟 → 系統記憶體 → GPU | 磁碟 → GPU | 磁碟 → 系統記憶體 → GPU |
| CPU 負擔 | 高 | 低 | 高 |
| 是否加速 | 否 | 是 | 否 |
| 需要 `nvidia_fs` 核心模組 | 否 | **是** | 否 |

## 2. 實測環境

| 項目 | 內容 |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 SUPER（12 GB） |
| 驅動 | 565.77（`nvidia-smi` 顯示 CUDA 12.7） |
| Toolkit | CUDA 12.6（`nvcc` 12.6.20） |
| 核心 | `6.8.0-40-generic`（Ubuntu） |
| cuFile 套件 | `libcufile-12-6`、`libcufile-dev-12-6`、`gds-tools-12-6`，版本 1.11.0.15 |
| 儲存 | `/dev/nvme0n1p2`，ext4，掛載選項 `rw,relatime` |
| `nvidia_fs` 核心模組 | **未安裝**（`modprobe` 回報 `Module nvidia_fs not found`） |

## 3. 環境驗證流程

由下往上逐層檢查，哪一層失敗就先修哪一層。

```bash
# 1. 基礎環境
nvidia-smi                       # 驅動版本、GPU 型號
nvcc --version                   # CUDA Toolkit 版本
lsmod | grep nvidia_fs           # GDS 核心模組是否已載入
sudo modprobe nvidia_fs          # 嘗試載入核心模組

# 2. 官方檢查工具（最重要）
/usr/local/cuda/gds/tools/gdscheck.py -p

# 3. 確認是否為 compat mode：看 cufile.log
grep -i -E "compat|nvidia-fs|error" cufile.log | head

# 4. 檢查檔案所在的檔案系統與掛載選項
findmnt -T data.bin -o TARGET,SOURCE,FSTYPE,OPTIONS
sudo tune2fs -l /dev/nvme0n1p2 | grep -i "mount options"

# 5. 效能基準（有 nvidia_fs 時才有意義）
/usr/local/cuda/gds/tools/gdsio -f /mnt/nvme/testfile -d 0 -w 4 -s 1G -i 1M -x 0 -I 0
```

`gdsio` 重點參數：`-x 0` = GPU Direct、`-x 1` = CPU only、`-x 2` = CPU + GPU（bounce buffer）；`-I 0` = 讀、`-I 1` = 寫。測試檔請放在實際的 NVMe 掛載點，不要放 `/tmp`（可能是 tmpfs，結果會失真）。

## 4. 實測結果判讀

### 4.1 `gdscheck.py -p`

| 欄位 | 值 | 判讀 |
|---|---|---|
| `NVMe`、`SCSI`、`NFS` 等 | Unsupported | 沒有 `nvidia_fs`，所有直通路徑都不可用 |
| `properties.use_compat_mode` | `true` | 不支援時退回 compat mode，程式可正常執行 |
| `properties.force_compat_mode` | `false` | 沒有強制 compat mode |
| `GPU index 0 ... supports GDS` | RTX 4070 SUPER | GPU 本身被偵測為支援，瓶頸在缺少 `nvidia_fs` |
| `bar size (MiB)` | 256 | BAR 偏小，可能限制 P2P DMA；可到 BIOS 檢查 Above 4G Decoding 與 Resizable BAR（效果未驗證） |
| `IOMMU` | disabled | 對 P2P DMA 有利 |
| `Nvidia Driver Info Status` | `nvidia-fs version <= 2.17.4` | 驅動 565 搭配的 `nvidia-fs` 版本上限 |
| `Platform verification succeeded` | | 平台驗證通過 |

### 4.2 `cufile.log` 的訊息

```
NOTICE  cufio-drv:727 running in compatible mode
ERROR   cufio-fs:79 mount option not found in mount table data device: /dev/nvme0n1p2
```

- 第一行確認資料走 CPU 路徑（compat mode）。
- 第二行 ERROR 的原因：cuFile 想在 mount table 找 ext4 的 `data=ordered` 字串，但 `findmnt` 只顯示 `rw,relatime`。
- `tune2fs` 顯示 `Default mount options: user_xattr acl`，沒有 `journal_data` 系列選項，所以使用 ext4 預設的 `data=ordered`。這個 ERROR 只是字串比對不到，**不影響讀取結果，也不需要修改 `/etc/fstab`**。

### 4.3 `nvidia-fs-dkms` 的安裝風險（已中止）

- Ubuntu noble/multiverse 提供 `nvidia-fs-dkms 2.14.14`，版本低於 2.17.4。
- 但 `apt install` 的計畫會**移除** `nvidia-driver-565`、`nvidia-dkms-565` 等，改裝 `nvidia-dkms-580`、`nvidia-dkms-535`，會動到正在使用的驅動（影響桌面顯示與 CUDA 環境）。
- 結論：在提示 `[Y/n]` 時輸入 `n`（Abort），不安裝。若要嘗試真正的 GDS，應改走 NVIDIA 官方來源或自行編譯 `nvidia-fs`，且需自行評估風險。
- `linux-modules-nvidia-fs-*-nvidia` 是給 `-nvidia` 核心 flavour 的預編譯模組，與 `6.8.0-40-generic` 不符，不適用。

### 4.4 結論

- cuFile API 在本機完整可用（compat mode），讀取結果經 `pread` 逐位元組比對一致。
- 本機**沒有 GDS 加速**，因為缺 `nvidia_fs`；BAR 256 MiB 與消費級 GPU 的限制是否影響，尚未實測。
- 程式碼日後搬到支援 GDS 的平台，不需修改。
- 與硬體解碼 pipeline 的關聯：NVDEC 的輸入是壓縮位元串流，量小，I/O 通常不是瓶頸，見 [[NVIDIA硬體解編碼器架構]]、[[x86_NVIDIA_dGPU_硬體解編碼研究筆記]]、[[NvDecoder類別解析]]。cuFile 較適合讀取原始影格或大型張量資料。

## 5. 程式一：`cufile_check.c`（驅動可用性檢查）

### 5.1 完整程式碼

```c
/* 檔案：cufile_check.c
 * 功能：檢查 cuFile 驅動能否開啟，並印出 nvidia-fs 版本資訊
 * 編譯：gcc cufile_check.c -o cufile_check -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcufile
 */
#include <stdio.h>
#include <cufile.h>

int main(void)
{
    CUfileError_t st;
    CUfileDrvProps_t props;

    st = cuFileDriverOpen();
    if (st.err != CU_FILE_SUCCESS) {
        printf("cuFileDriverOpen 失敗: err=%d, cu_err=%d\n", st.err, st.cu_err);
        return 1;
    }

    st = cuFileDriverGetProperties(&props);
    if (st.err == CU_FILE_SUCCESS) {
        printf("nvidia-fs 版本: %u.%u\n",
               props.nvfs.major_version, props.nvfs.minor_version);
    }

    cuFileDriverClose();
    return 0;
}
```

### 5.2 逐行說明

**標頭與宣告（第 1～11 行）**

| 行 | 說明 |
|---|---|
| 1～4 | 檔頭註解：檔名、功能、編譯指令。`-I` 指定 `cufile.h` 的搜尋路徑，`-L` 指定函式庫路徑，`-lcufile` 連結 `libcufile.so`。這支程式只用 cuFile，不需要 `-lcudart` |
| 5 | `stdio.h`：只為了 `printf` 輸出診斷訊息。若要完全不用標準函式庫，可改用 `write(1, buf, len)`（POSIX 系統呼叫） |
| 6 | `cufile.h`：cuFile 的 API 宣告、`CUfileError_t`、`CUfileDrvProps_t` 等型別都在這裡 |
| 8～9 | `main(void)` 程式進入點，`void` 明確表示不接受參數（C 語言習慣） |
| 10 | `CUfileError_t st`：cuFile 的回傳型別。內含 `err`（cuFile 自己的錯誤碼）與 `cu_err`（底層 CUDA 錯誤碼）兩個欄位 |
| 11 | `CUfileDrvProps_t props`：用來接收驅動屬性的結構體，由 `cuFileDriverGetProperties` 填入 |

**[初始化] 開啟驅動（第 13～17 行）**

| 行 | 說明 |
|---|---|
| 13 | `cuFileDriverOpen()`：載入 cuFile 驅動所需資源。沒有呼叫它，後續的 cuFile API 都不能用。compat mode 下也會成功 |
| 14 | 檢查 `st.err` 是否為 `CU_FILE_SUCCESS`（成功代碼）。注意要看 `.err`，不是看整個結構體 |
| 15 | 失敗時印出兩種錯誤碼：`err` 判斷是 cuFile 層的問題，`cu_err` 判斷是否來自 CUDA 層 |
| 16 | `return 1`：以非 0 的結束碼告知 shell 程式失敗（可用 `echo $?` 查看） |

**[查詢] 讀取驅動屬性（第 19～23 行）**

| 行 | 說明 |
|---|---|
| 19 | `cuFileDriverGetProperties(&props)`：傳入結構體位址，讓函式把驅動資訊寫進 `props` |
| 20 | 取得成功才使用 `props` 的內容，避免讀到未初始化的資料 |
| 21～22 | 印出 `nvidia-fs` 的主、次版本，`%u` 對應 `unsigned int`。**在沒有 `nvidia_fs` 的機器上會是 `0.0`，這是預期結果，不是錯誤，也不能當作 GDS 已啟用的證據** |

**[清理] 關閉驅動（第 25～27 行）**

| 行 | 說明 |
|---|---|
| 25 | `cuFileDriverClose()`：釋放 `cuFileDriverOpen` 取得的資源，與 Open 成對使用 |
| 26 | `return 0`：正常結束 |

## 6. 程式二：`cufile_read_verify.c`（讀入 GPU 並驗證資料）

這是先前簡化版 `cufile_read.c` 的完整版：補上每一步的錯誤檢查，並用 `pread` 的結果比對，確認 `cuFileRead` 讀進 GPU 的資料正確。

### 6.1 前置：建立測試檔

```bash
dd if=/dev/urandom of=data.bin bs=1M count=64        # 64 MiB 隨機資料
gcc cufile_read_verify.c -o cufile_read_verify \
    -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcufile -lcudart
./cufile_read_verify
```

### 6.2 完整程式碼

```c
/* 檔案：cufile_read_verify.c
 * 功能：用 cuFile 讀檔到 GPU，再拷回 CPU 與 pread 的結果比對，驗證正確性
 * 編譯：gcc cufile_read_verify.c -o cufile_read_verify \
 *        -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcufile -lcudart
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include <cufile.h>

#define CHECK_CF(call) do { \
    CUfileError_t e = (call); \
    if (e.err != CU_FILE_SUCCESS) { \
        printf("cuFile 錯誤 %s:%d err=%d cu_err=%d\n", __FILE__, __LINE__, e.err, e.cu_err); \
        return 1; } } while (0)

#define CHECK_CU(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        printf("CUDA 錯誤 %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        return 1; } } while (0)

int main(void)
{
    const size_t size = 1 << 20;
    void *dev_buf = 0, *host_gds = 0, *host_ref = 0;
    CUfileDescr_t descr = {0};
    CUfileHandle_t fh;

    CHECK_CF(cuFileDriverOpen());

    int fd = open("data.bin", O_RDONLY | O_DIRECT);
    if (fd < 0) { printf("open 失敗\n"); return 2; }
    descr.handle.fd = fd;
    descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
    CHECK_CF(cuFileHandleRegister(&fh, &descr));

    CHECK_CU(cudaMalloc(&dev_buf, size));
    CHECK_CF(cuFileBufRegister(dev_buf, size, 0));
    posix_memalign(&host_gds, 4096, size);
    posix_memalign(&host_ref, 4096, size);

    ssize_t n = cuFileRead(fh, dev_buf, size, 0, 0);
    printf("cuFileRead 回傳: %zd (預期 %zu)\n", n, size);
    if (n != (ssize_t)size) return 3;

    CHECK_CU(cudaMemcpy(host_gds, dev_buf, size, cudaMemcpyDeviceToHost));
    if (pread(fd, host_ref, size, 0) != (ssize_t)size) return 4;
    printf("資料比對: %s\n", memcmp(host_gds, host_ref, size) == 0 ? "一致" : "不一致");

    free(host_gds); free(host_ref);
    cuFileBufDeregister(dev_buf);
    cudaFree(dev_buf);
    cuFileHandleDeregister(fh);
    close(fd);
    cuFileDriverClose();
    return 0;
}
```

### 6.3 程式碼功能分類

| 分類 | 行號 | 使用的 API |
|---|---|---|
| 前置（巨集與標頭） | 6～25 | `_GNU_SOURCE`、`CHECK_CF`、`CHECK_CU` |
| 初始化 | 34 | `cuFileDriverOpen` |
| 檔案處理 | 36～40 | `open(O_DIRECT)`、`cuFileHandleRegister` |
| 記憶體處理 | 42～45 | `cudaMalloc`、`cuFileBufRegister`、`posix_memalign` |
| 傳輸 | 47～49 | `cuFileRead` |
| 驗證 | 51～53 | `cudaMemcpy`、`pread`、`memcmp` |
| 清理 | 55～61 | 依相反順序釋放 |

### 6.4 逐行說明

**前置：標頭檔與巨集（第 6～25 行）**

| 行 | 說明 |
|---|---|
| 6 | `#define _GNU_SOURCE`：**必須在所有 `#include` 之前**。`O_DIRECT` 是 Linux 擴充旗標，沒有這個巨集時 `fcntl.h` 不會定義它，編譯會失敗 |
| 7 | `fcntl.h`：提供 `open()` 與 `O_RDONLY`、`O_DIRECT` 旗標 |
| 8 | `unistd.h`：提供 `pread()`、`close()`（POSIX 系統呼叫） |
| 9 | `stdio.h`：`printf`，只用於輸出診斷訊息 |
| 10 | `stdlib.h`：`posix_memalign()`、`free()` |
| 11 | `string.h`：`memcmp()`，用來比對兩塊記憶體 |
| 12 | `cuda_runtime.h`：CUDA Runtime API（`cudaMalloc`、`cudaMemcpy`、`cudaFree`），連結時需 `-lcudart` |
| 13 | `cufile.h`：cuFile API |
| 15 | `#define CHECK_CF(call)`：檢查 cuFile 呼叫的巨集。`do { ... } while (0)` 是 C 巨集的慣用包裝，讓巨集在 `if/else` 中使用時不會因分號而出錯 |
| 16 | `CUfileError_t e = (call);`：執行傳入的呼叫並把結果存入區域變數 `e`。`call` 外加括號避免運算子優先順序問題 |
| 17 | 判斷 `e.err` 是否不等於 `CU_FILE_SUCCESS` |
| 18 | 印出錯誤位置：`__FILE__`（檔名）、`__LINE__`（行號）是前置處理器預定義巨集，可以直接定位出錯的那一行（可參考 [[C++_預定義巨集_FILE_LINE_func]]）；再印出 `err` 與 `cu_err` |
| 19 | `return 1` 結束 `main`。行尾 `\` 是續行符號，最後一行不能有 `\` |
| 21～25 | `CHECK_CU`：結構與 `CHECK_CF` 相同，但針對 CUDA Runtime。`cudaError_t` 成功值是 `cudaSuccess`，`cudaGetErrorString(e)` 把錯誤碼轉成可讀字串 |

> 注意：巨集中的 `return 1` 會**直接從 `main` 返回**，不會執行後面的清理程式碼，因此發生錯誤時會有資源洩漏（程式結束時由作業系統回收，學習用途可接受；正式程式應改用 `goto cleanup`）。

**變數宣告（第 27～32 行）**

| 行 | 說明 |
|---|---|
| 29 | `const size_t size = 1 << 20;`：讀取大小 1 MiB（2 的 20 次方 = 1048576 位元組）。必須是 4 KiB 的倍數，滿足 `O_DIRECT` 對齊要求（對齊概念見 [[CPP&CUDA資料對齊]]） |
| 30 | 三個 `void *` 指標：`dev_buf` 指向 **GPU 記憶體**；`host_gds` 存放「從 GPU 拷回 CPU」的資料；`host_ref` 存放 `pread` 直接讀到的參考資料。初始化為 0（空指標） |
| 31 | `CUfileDescr_t descr = {0};`：檔案描述結構，用 `{0}` 全部清零，避免未使用的欄位帶有垃圾值 |
| 32 | `CUfileHandle_t fh`：cuFile 的檔案控制碼，是不透明型別（概念見 [[C++_Opaque_Handle_不透明控制程式碼）]]），內部細節不公開，只能交給 cuFile API 使用 |

**[初始化]（第 34 行）**

| 行 | 說明 |
|---|---|
| 34 | `CHECK_CF(cuFileDriverOpen());`：開啟 cuFile 驅動。在你的機器上成功，log 會出現 `running in compatible mode` |

**[檔案處理]（第 36～40 行）**

| 行 | 說明 |
|---|---|
| 36 | `open("data.bin", O_RDONLY \| O_DIRECT)`：唯讀開檔。`O_DIRECT` 要求繞過 page cache，這是 GDS 直通的前提；它同時要求「緩衝區位址、檔案偏移、讀取長度」都對齊（一般為 512 或 4096 位元組） |
| 37 | `fd < 0` 代表開檔失敗（檔案不存在、檔案系統不支援 `O_DIRECT` 等），回傳 2 |
| 38 | 把檔案描述子 `fd` 填入 `descr.handle.fd` |
| 39 | `descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD`：告訴 cuFile 這是一個一般 POSIX 檔案描述子 |
| 40 | `cuFileHandleRegister(&fh, &descr)`：把 `fd` 註冊成 cuFile 控制碼 `fh`，之後讀寫都用 `fh` |

**[記憶體處理]（第 42～45 行）**

| 行 | 說明 |
|---|---|
| 42 | `cudaMalloc(&dev_buf, size)`：在 GPU 上配置 1 MiB。傳入 `&dev_buf`（指標的位址），函式才能把配置到的位址寫回 |
| 43 | `cuFileBufRegister(dev_buf, size, 0)`：向 cuFile 註冊這塊 GPU 緩衝區，讓它事先 pin／映射，降低每次傳輸的開銷。第三個參數是旗標，`0` 為預設 |
| 44～45 | `posix_memalign(&ptr, 4096, size)`：配置**對齊 4096 位元組**的 CPU 記憶體。`host_ref` 一定要對齊，因為 `pread` 讀的是 `O_DIRECT` 檔案；`host_gds` 沒有強制要求，但保持一致 |

> 注意：這兩行沒有檢查 `posix_memalign` 的回傳值（成功為 0）。學習版可接受，正式程式應檢查。

**[傳輸]（第 47～49 行）**

| 行 | 說明 |
|---|---|
| 47 | `cuFileRead(fh, dev_buf, size, 0, 0)`：參數依序是 控制碼、GPU 緩衝區位址、讀取位元組數、**檔案內偏移**、**GPU 緩衝區內偏移**。回傳值是實際讀到的位元組數，**負值代表錯誤** |
| 48 | `%zd` 對應 `ssize_t`（有號），`%zu` 對應 `size_t`（無號），兩者不能混用 |
| 49 | 回傳值必須檢查：不等於 `size` 就是短讀（short read）或錯誤。比較時把 `size` 轉成 `ssize_t`，避免有號與無號比較出錯（若 `n` 是負值，轉成無號會變成極大的數字） |

**[驗證]（第 51～53 行）**

| 行 | 說明 |
|---|---|
| 51 | `cudaMemcpy(host_gds, dev_buf, size, cudaMemcpyDeviceToHost)`：把 GPU 上的資料拷回 CPU，方向是 Device → Host。這是為了驗證才拷貝，真實使用時資料會留在 GPU 供 kernel 使用 |
| 52 | `pread(fd, host_ref, size, 0)`：用傳統路徑直接讀同一個檔案前 1 MiB 作為「標準答案」。`pread` 的偏移量由參數給定（不改變檔案位置），回傳讀到的位元組數 |
| 53 | `memcmp` 回傳 0 表示兩塊記憶體完全相同。三元運算子 `?:` 決定印出「一致」或「不一致」。在你的機器上結果為 **一致** |

**[清理]（第 55～61 行）**

| 行 | 說明 |
|---|---|
| 55 | `free` 釋放 `posix_memalign` 配置的 CPU 記憶體 |
| 56 | `cuFileBufDeregister(dev_buf)`：**先**取消 cuFile 對 GPU 緩衝區的註冊 |
| 57 | `cudaFree(dev_buf)`：再釋放 GPU 記憶體。順序不能反，否則 cuFile 會持有已釋放的位址 |
| 58 | `cuFileHandleDeregister(fh)`：取消檔案控制碼註冊 |
| 59 | `close(fd)`：關閉檔案描述子（要在 Deregister 之後） |
| 60 | `cuFileDriverClose()`：最後關閉驅動，與第 34 行成對 |
| 61 | `return 0`：全部成功 |

**結束碼對照**

| 結束碼 | 意義 |
|---|---|
| 0 | 全部成功（但仍要看畫面輸出是否「一致」） |
| 1 | `CHECK_CF`／`CHECK_CU` 偵測到錯誤 |
| 2 | `open` 失敗 |
| 3 | `cuFileRead` 回傳值不等於預期（錯誤或短讀） |
| 4 | `pread` 讀取不完整 |

### 6.5 實測輸出

```
cuFileRead 回傳: 1048576 (預期 1048576)
資料比對: 一致
```

## 7. 常見問題對照

| 現象 | 可能原因 |
|---|---|
| `nvidia_fs` 載入失敗（找不到模組） | 沒安裝 `nvidia-fs`；或核心版本與模組不符 |
| `cuFileDriverOpen` 回傳錯誤 | 沒安裝 `libcufile`，或 `LD_LIBRARY_PATH` 沒設好 |
| 程式能跑但沒加速 | 退回 compat mode（`nvidia_fs` 缺少、`O_DIRECT` 沒開、檔案系統或硬體不支援） |
| 讀取回傳負值 | 緩衝區未對齊，或 I/O 大小不是 4 KiB 的倍數 |
| `nvidia-fs version` 顯示 `0.0` | 沒有 `nvidia_fs`，欄位無實際資料，屬預期結果 |
| `mount option not found in mount table` | ext4 預設的 `data=ordered` 不會顯示在掛載選項，不是設定錯誤 |

## 8. 後續可做

- 用 `gdsio` 測 compat mode 的吞吐量作為基準（先 `-I 1` 寫入，再 `-I 0` 讀取）。
- 試 `cuFileReadAsync` 與 batch API，搭配 CUDA stream（與 [[Unified_Memory_by_cuda]] 的資料搬移策略對照）。
- 改用 NVIDIA 官方來源或自行編譯 `nvidia-fs`，在不替換驅動的前提下嘗試真正的 GDS；成功與否取決於 BAR 大小與 GPU 支援，尚未驗證。

## 9. 相關筆記

- [[NVIDIA硬體解編碼器架構]]
- [[x86_NVIDIA_dGPU_硬體解編碼研究筆記]]
- [[NvDecoder類別解析]]
- [[zerocopy_pipeline_in_cuda]]
- [[GPU記憶體讀取路徑]]
- [[GPU記憶體寫入路徑]]
- [[Unified_Memory_by_cuda]]
- [[CPP&CUDA資料對齊]]
- [[使用者空間中的DMA-BUF]]
