---
title: fexecve 從檔案描述符執行程式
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
  - fexecve
  - memfd
  - RK3588
---

# `fexecve()` 筆記

## 一、定位

`fexecve()` 是 Linux/Glibc 提供的執行介面，透過已開啟的檔案描述符載入並執行可執行檔，不需要先取得可從檔案系統開啟的路徑字串。

函式宣告：

```c
#include <unistd.h>

int fexecve(int fd, char *const argv[], char *const envp[]);
```

- `fd`：指向可執行檔內容的檔案描述符。
- `argv`：新程式的命令列參數陣列，以 `nullptr` 結束。
- `envp`：新程式的環境變數陣列，以 `nullptr` 結束。
- 成功時不會回傳，原行程會被新可執行映像取代。
- 失敗時傳回 `-1`，並設定 `errno`。

## 二、與 `execve()` 的差異

| 函式 | 指定執行檔的方式 | 常見用途 |
|---|---|---|
| `execve(path, argv, envp)` | 使用檔案系統路徑 | 一般由磁碟或具名檔案執行程式 |
| `execv(path, argv)` | 使用檔案路徑，繼承環境變數 | 一般應用程式 |
| `fexecve(fd, argv, envp)` | 使用已開啟的檔案描述符 | 從 memfd、具名管線或其他開啟檔案執行 |

`execve()` 與 `fexecve()` 都屬於執行映像替換，不是建立新行程。若程式需要同時保留 loader 又執行子程式，通常應先呼叫 `fork()`，再由子行程呼叫 `fexecve()`。

## 三、執行結果

成功時：

- 原行程使用的程式碼、堆疊、堆積與大部分行程映像會被新程式取代。
- 舊行程的描述符預設維持其原本的關閉狹定，除非標記為 `CLOEXEC`。
- 命令列參數與環境變數由本次呼叫提供。
- 不會回到呼叫 `fexecve()` 的下一行程式碼。
- 行程 ID 通常保持不變。

失敗時：

- 原程式繼續執行。
- 可檢查 `errno`。
- 本專案呼叫後直接執行 `fatal()`，因為呼叫失敗後沒有可恢復的合理主程式啟動流程。

## 四、啟用 `_GNU_SOURCE`

`fexecve()` 是 Glibc 的 GNU/Linux 擴充介面，建議在標頭檔前定義：

```cpp
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <unistd.h>
```

本專案也因此可以在相同原始檔中使用 `memfd_create()` 與 `fexecve()`。

## 五、參數教學

### 第一個參數：檔案描述符

```cpp
int fd = memfd_create("person_tracker", 0);
```

`fd` 必須：

- 指向有效且仍開啟的檔案描述符。
- 指向可讀取的內容。
- 指向有效的可執行格式，例如 ELF。
- 未設定不相容的封印或限制。
- 未因 `MFD_CLOEXEC` 在目前階段被關閉。

若描述符關閉或無效，`fexecve()` 會失敗。

### 第二個參數：命令列參數

本專案建立參數陣列：

```cpp
std::vector<char*> child_argv;
std::string name = "person_tracker";

child_argv.push_back(name.data());

for (int i = 1; i < argc; ++i) {
    child_argv.push_back(argv[i]);
}

child_argv.push_back(nullptr);
```

意義：

- `argv[0]` 為主程式名稱。本例刻意設為 `person_tracker`。
- `argv[1]...argv[n-1]` 原封不動保留 loader 收到的參數。
- 最後一個元素必須是 `nullptr`。
- `name` 所指字串必須在呼叫期間保持有效。

嚴格來說，這裏使用 STL `std::vector` 和 `std::string`。目前 loader 已使用既有的標準函式庫；若未來依據專案 no-STL 規範重構，應改用固定容量或手動分配的參數陣列，並處理總參數長度與空指標結尾。

### 第三個參數：環境變數

本專案使用：

```cpp
extern char** environ;
fexecve(fd, child_argv.data(), environ);
```

呼叫前會設定：

```cpp
setenv("PT_CONTENT_KEY", base64_key.c_str(), 1);

if (!lib_dir.empty()) {
    setenv("LD_LIBRARY_PATH", lib_dir.c_str(), 1);
}
```

環境陣列的每個元素應採用：

```text
KEY=VALUE
```

最後一個元素必須是 `nullptr`。

本專案傳遞 `environ`，會保留原環境並讓剛設定的變數覆蓋既有值。

## 六、本專案完整流程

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

std::vector<char*> child_argv;
std::string name = "person_tracker";
child_argv.push_back(name.data());

for (int i = 1; i < argc; ++i) {
    child_argv.push_back(argv[i]);
}

child_argv.push_back(nullptr);

fexecve(fd, child_argv.data(), environ);
fatal("fexecve 失敗，無法啟動解密後的主程式");
```

執行邏輯：

1. 建立 memfd。
2. 寫入解密後的 ELF 可執行檔。
3. 設定執行權限。
4. 組裝 `argv`。
5. 設定執行所需環境變數。
6. 呼叫 `fexecve()`。
7. 成功時 loader 不再存在，行程內容已是 `person_tracker`。
8. 失敗時輸出致命錯誤並結束 loader。

## 七、為何成功後不會回來

`fexecve()` 最終呼叫類似映像替換的核心行為。核心會：

1. 驗證檔案格式與權限。
2. 解析 ELF headers、program headers 與 interpreter。
3. 建立新記憶體映射。
4. 載入動態連結器與共享函式庫。
5. 把執行控制權交給新程式入口點。

原本的：

```cpp
fatal("fexecve 失敗");
```

只能在呼叫失敗時執行。不能假設成功後會繼續執行，也不能假設返回值為零代表成功。

## 八、基本使用範例

### 從磁碟開啟後執行

```cpp
int fd = open("/usr/bin/true", O_RDONLY | O_CLOEXEC);
if (fd < 0) {
    perror("open");
    return 1;
}

char *argv[] = {
    const_cast<char *>("true"),
    nullptr
};

char *envp[] = {
    const_cast<char *>("PATH=/usr/bin:/bin"),
    nullptr
};

if (fexecve(fd, argv, envp) < 0) {
    perror("fexecve");
}

close(fd);
return 1;
```

注意：成功時此範例的後續程式碼不會執行；失敗時可關閉描述符並處理錯誤。

### 搭配 memfd

```cpp
int fd = memfd_create("demo", 0);

// 寫入有效 ELF 並設定 0700
// ...

char *argv[] = {
    const_cast<char *>("demo"),
    nullptr
};

char *envp[] = {
    const_cast<char *>("LANG=C"),
    nullptr
};

fexecve(fd, argv, envp);
perror("fexecve");
close(fd);
```

## 九、常見失敗原因

| 錯誤 | 常見原因 |
|---|---|
| `ENOENT` | 描述符指向的內容或連結失效；動態連結器、共享函式庫找不到 |
| `EACCES` | 權限不足、不是可執行檔或核心安全策略拒絕 |
| `ENOEXEC` | 內容不是支援的可執行格式 |
| `EBADF` | `fd` 無效或已關閉 |
| `ENOMEM` | 記憶體不足、映像映射失敗 |
| `ETXTBSY` | 可執行檔仍被以不相容方式開啟寫入 |
| `EINVAL` | 引數陣列格式、描述符或執行格式無效 |
| `EPERM` | seccomp、Landlock、SELinux 或其他安全模組拒絕 |

本專案常見實際問題：

- memfd 尚未完整寫入或未設定執行權限。
- 解密後內容不是有效 ELF。
- 動態連結器找不到，尤其是主程式由 `$ORIGIN` 指定函式庫路徑。
- `LD_LIBRARY_PATH` 未包含實際 `.so` 路徑。
- `argv` 或 `environ` 結尾沒有 `nullptr`。
- memfd 被意外設定為 `MFD_CLOEXEC`。

## 十、動態連結器與 `LD_LIBRARY_PATH`

`fexecve()` 成功載入 memfd 後，動態連結器無法透過 memfd 推導出原始安裝目錄。因此：

```text
$ORIGIN/../lib
```

可能無法解析實際 `.so` 位置。

本專案處理方式：

```cpp
if (!lib_dir.empty()) {
    setenv("LD_LIBRARY_PATH", lib_dir.c_str(), 1);
}
```

此設定會透過 `environ` 傳給主程式，讓載入器優先或依據設定搜尋指定目錄中的共享函式庫。

驗證重點：

- 確認 `LIB_DIR` 指向實際 `.so` 目錄。
- 確認架構相容：板端應使用 arm64 的函式庫。
- 確認 `.so` 的相依函式庫也可找到。
- 可使用 `ldd` 在對應工具鏈環境檢查依賴。

## 十一、安全性考量

- 環境變數會保留至新主程式，因此敏感金鑰不應超出威脅模型需要。
- 本專案將 `PT_CONTENT_KEY` 傳給主程式，root 或相同權限行程可能透過 `/proc/<pid>/environ` 讀取。
- `fexecve()` 不會補強執行內容的驗證；如果 memfd 內容可被注入或替換，仍可能執行惡意 ELF。
- 建議與 memfd 寫入內容來源驗證、租約驗證、封印、權限與 seccomp 一起使用。
- 不應只把 memfd 視為 DRM 或金鑰保護機制，它主要用來避免明文長期落成具名檔案。

## 十二、與 `fork()` 的搭配

若 loader 仍需執行後續邏輯，應先建立子行程：

```cpp
pid_t pid = fork();

if (pid == 0) {
    fexecve(fd, argv, envp);
    _exit(127);
}

if (pid < 0) {
    // 處理 fork 失敗
}
```

本專案刻意不使用此方式，而是讓 loader 直接被主程式取代，省去父子行程之間的生命週期與通訊問題。

## 十三、快速檢查清單

- [ ] `_GNU_SOURCE` 已在標頭檔前定義。
- [ ] memfd 已完整寫入。
- [ ] memfd 已設定可執行權限。
- [ ] `argv` 最後一項是 `nullptr`。
- [ ] `envp` 最後一項是 `nullptr`。
- [ ] 內容是有效 ELF。
- [ ] 動態連結器與共享函式庫可被找到。
- [ ] 已設定 `PT_CONTENT_KEY` 與必要的 `LD_LIBRARY_PATH`。
- [ ] 呼叫失敗後有實際錯誤處理。
- [ ] 呼叫成功後不再假設原 loader 程式碼會繼續執行。
