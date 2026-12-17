---
title: memfd_create 記憶體匿名檔案建立
author: ""
source: ""
created: 2026-12-07
updated: 2026-12-07
categorization: embedded
subcategory: RKNN
project: person_tracker
tags:
  - Linux
  - GNU_Linux
  - 系統呼叫
  - memfd
  - RK3588
  - 程式保護
---

# `memfd_create()` 筆記

## 一、定位

`memfd_create()` 是 Linux 核心提供的系統呼叫，用於建立以匿名記憶體為後端的檔案。它成功後回傳檔案描述符（`fd`），呼叫者可以像操作一般檔案一樣使用 `write()`、`read()`、`mmap()` 或傳給支援的執行介面。

函式宣告：

```c
#include <sys/mman.h>

int memfd_create(const char *name, unsigned int flags);
```

- 成功：回傳大於或等於零的檔案描述符。
- 失敗：回傳 `-1`，並設定 `errno`。
- `name`：供核心與除錯工具識別，不是可供一般開啟的檔案路徑。
- `flags`：控制關閉行為、封印支援或 HugeTLB 等性質。

## 二、核心功能

- 建立匿名檔案，不建立具名磁碟檔案。
- 可透過檔案描述符寫入程式內容。
- 可搭配 `fexecve()` 直接執行。
- 可透過檔案描述符或相關 IPC 機制跨行程分享。
- 可設定檔案大小、權限與封印限制。
- 執行後可能在 `/proc/<pid>/fd/` 出現符號連結名稱，但它仍不是一般檔案系統中的真實檔案。

典型觀察方式：

```text
/proc/<pid>/fd/3 -> /memfd:person_tracker (deleted)
```

括號中的 `(deleted)` 不代表檔案曾經存在於一般磁碟目錄，通常只是匿名 memfd 的核心呈現形式。

## 三、旗標

### `MFD_CLOEXEC`

設定後，執行一般的 `exec()` 或相關介面時會自動關閉描述符。

本專案刻意傳入 `0`，未設定 `MFD_CLOEXEC`，原因是下一步需要讓 `fexecve(fd, ...)` 使用相同描述符。

使用規則：

- 必須確認描述符是否正確傳入目的介面。
- 不應讓不受控的子行程繼承可執行 memfd。
- 若架構改為先產生子行程再執行，應明確設定關閉或繼承策略。

### `MFD_ALLOW_SEALING`

允許透過 `fcntl()` 對 memfd 加入封印。

常見封印：

| 封印 | 功能 |
|---|---|
| `F_SEAL_SEAL` | 禁止再新增封印 |
| `F_SEAL_SHRINK` | 禁止縮小檔案 |
| `F_SEAL_GROW` | 禁止放大檔案 |
| `F_SEAL_WRITE` | 禁止透過一般寫入介面修改內容 |

封印是不可逆的；執行前寫入完整內容，之後加上封印，可以降低執行期間意外或惡意覆寫的機率。

本專案目前未啟用封印，因此執行前後仍保留一般描述符權限；未來若加入封印，應先確定沒有其他元件需要繼續寫入或調整 memfd。

### `MFD_HUGETLB`

要求建立位於 HugeTLB 的 memfd。一般應用程式通常不需要，本專案未使用。

## 四、啟用 `_GNU_SOURCE`

Glibc 必須在包含相關標頭檔之前看到 `_GNU_SOURCE`，才會公開此 Linux/GNU API：

```cpp
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <sys/mman.h>
#include <unistd.h>
```

不定義 `_GNU_SOURCE` 時，編譯器可能回報找不到 `memfd_create()` 宣告，或連同 `fexecve()` 的宣告一起缺少。

## 五、基本使用教學

### 最小範例

```cpp
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>

int main() {
    int fd = memfd_create("demo", 0);
    if (fd < 0) {
        std::perror("memfd_create");
        return 1;
    }

    const char data[] = "這是要寫入 memfd 的資料";

    const size_t size = sizeof(data) - 1;
    size_t written = 0;

    while (written < size) {
        ssize_t n = write(fd, data + written, size - written);
        if (n > 0) {
            written += static_cast<size_t>(n);
        } else if (n == 0) {
            close(fd);
            return 1;
        } else if (errno == EINTR) {
            continue;
        } else {
            close(fd);
            return 1;
        }
    }

    close(fd);
    return 0;
}
```

教學重點：

1. 建立 memfd。
2. 檢查 `fd < 0`。
3. 將資料分批寫入。
4. 處理部分寫入與 `EINTR`。
5. 不再使用時關閉描述符。

必須注意：`write()` 不保證一次寫完要求的位元組數，因此不能假設回傳值等於輸入長度。

### 循環寫入完整資料

```cpp
bool write_full(int fd, const unsigned char *data, size_t size) {
    size_t offset = 0;

    while (offset < size) {
        ssize_t written = ::write(fd, data + offset, size - offset);

        if (written > 0) {
            offset += static_cast<size_t>(written);
            continue;
        }

        if (written < 0 && errno == EINTR) {
            continue;
        }

        return false;
    }

    return true;
}
```

若要執行程式，寫入後還要呼叫：

```cpp
::lseek(fd, 0, SEEK_SET);
::fchmod(fd, 0700);
```

雖然 `fexecve()` 會從檔案描述符讀取可執行內容，不一定需要先用 `lseek()` 重新定位，但呼叫 `lseek()` 能讓後續介面行為更明確。執行核心通常會重新解析完整檔案，不應依賴呼叫者目前的檔案偏移量。

## 六、本專案實作

`module/loader/src/main.cpp` 的流程：

```cpp
int fd = memfd_create("person_tracker", 0);
if (fd < 0) {
    fatal("memfd_create 失敗");
}

size_t off = 0;
while (off < plaintext.size()) {
    ssize_t n = ::write(fd,
                        plaintext.data() + off,
                        plaintext.size() - off);

    if (n <= 0) {
        fatal("寫入 memfd 失敗");
    }

    off += static_cast<size_t>(n);
}

::fchmod(fd, 0700);
```

流程語意：

1. 租約驗證完成後取得解密金鑰。
2. 讀取加密的主程式並解密成 `plaintext`。
3. 建立名為 `person_tracker` 的 memfd。
4. 將解密後的 ELF 位元組循環寫入 memfd。
5. 設定執行權限。
6. 呼叫 `fexecve()` 執行。

## 七、常見錯誤

| 錯誤 | 常見原因 |
|---|---|
| `EMFILE` | 行程檔案描述符數量已達上限 |
| `ENFILE` | 系統檔案描述符資源不足 |
| `ENOMEM` | 核心記憶體不足 |
| `EPERM` | 核心、seccomp 或安全模組不允許建立 memfd |
| `EINVAL` | 使用無效旗標組合或核心不支援相關旗標 |
| `ENOSYS` | 核心或執行環境未實作或未啟用該介面 |

除錯時可搭配：

```cpp
if (fd < 0) {
    perror("memfd_create");
}
```

生產環境若不適合輸出細節，可保留簡短錯誤訊息並記錄回傳的 `errno`。

## 八、安全性與限制

- memfd 仍占用記憶體，不能改變實體記憶體資源成本。
- 明文可能被 root、除錯器、`/proc/<pid>/mem`、行程傾印或記憶體轉存工具讀取。
- 匿名檔案不等於加密記憶體。
- 可執行 memfd 不會阻止資料複製、反組譯或動態分析。
- 若啟用封印，在不同核心版本或核心組態下需要實際驗證相容性。
- 本專案的目標是避免明文長期落在具名磁碟或 tmpfs，而不是宣稱完全無法逆向。

## 九、與本專案動態連結器的關係

memfd 沒有一般執行檔的 `$ORIGIN/../lib` 真實路徑，因此主程式內以 `$ORIGIN` 表示的 RUNPATH 無法正確解析共享函式庫。

本專案處理方式：

```cpp
if (!lib_dir.empty()) {
    ::setenv("LD_LIBRARY_PATH", lib_dir.c_str(), 1);
}
```

若未設定 `LIB_DIR`，loader 不會覆寫既有的 `LD_LIBRARY_PATH`。
