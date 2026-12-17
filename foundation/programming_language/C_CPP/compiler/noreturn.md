---
title: C++ [[noreturn]] 不回傳屬性筆記
author: ""
source: ""
created: 2026-12-07
updated: 2026-12-07
categorization: foundation
subcategory: programming_language/C_CPP/compiler
tags:
  - CPP
  - attribute
  - noreturn
  - flow-control
  - compiler
aliases:
  - noreturn 屬性
  - 不回傳函式
  - C++ noreturn
---

## 一、定位

`[[noreturn]]` 是 C++11 標準屬性，用來宣告：函式**不會正常回到呼叫端**。

```cpp
[[noreturn]] void fatal(const char* message);
```

這個屬性是給編譯器與維護者的承諾：呼叫此函式後，後續控制流程不存在；若實際可正常回傳，屬性承諾被違反，會構成未定義行為。

> `[[noreturn]]` 不負責終止行程。函式仍要透過 `std::exit()`、`std::abort()`、無限迴圈、例外或取代行程映像等方式達成不回傳。

## 二、與一般函式的差異

```cpp
int readValue() {
    return 42;
}

int x = readValue(); // 呼叫後繼續執行下一行
```

```cpp
#include <cstdlib>

[[noreturn]] void stopProcess() {
    std::exit(1);
}

void work() {
    stopProcess();
    // 理論上不可到達
}
```

編譯器可利用此資訊判斷：呼叫後的分支不可到達、移除不可能執行的指令，並進行更精確的控制流程分析。

## 三、語法速查

宣告：

```cpp
[[noreturn]] void terminateNow();
[[noreturn]] void raiseFatalError(const char* message);
```

定義：

```cpp
[[noreturn]] void terminateNow() {
    std::abort();
}
```

一般格式：

```cpp
[[noreturn]] 傳回型別 函式名稱(參數列表);
```

宣告與定義分離時建議都保留屬性：

```cpp
// terminal.hpp
[[noreturn]] void terminateNow();

// terminal.cpp
[[noreturn]] void terminateNow() {
    std::abort();
}
```

傳回型別通常為 `void`，因為函式不會產生正常傳回值。

## 四、常見不回傳實作

### 結束行程：`std::exit()`

```cpp
#include <cstdlib>

[[noreturn]] void fatalExit() {
    std::exit(EXIT_FAILURE);
}
```

特性：

- 執行已註冊的 `std::atexit()` 函式。
- 不會展開呼叫堆疊上的所有區域變數解構流程。
- 適合確認整個行程應立即結束的致命錯誤。

### 立即中止：`std::abort()`

```cpp
#include <cstdlib>

[[noreturn]] void internalAbort() {
    std::abort();
}
```

特性：

- 通常產生不可恢復的當機訊號或核心檔案。
- 適合內部不變量違反或程式設計錯誤。
- 不執行一般的正常終止清理。

### 無限迴圈

```cpp
#include <chrono>
#include <thread>

[[noreturn]] void runForever() {
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
}
```

只有主迴圈或工作迴圈確實沒有正常結束路徑時才適用。

### 執行映像替換

```cpp
#include <unistd.h>

[[noreturn]] void replaceProcess(
    int fd,
    char* const argv[],
    char* const envp[]) {

    ::fexecve(fd, argv, envp);
    ::_exit(127);
}
```

- `fexecve()` 成功時，原行程映像會被新程式取代，不會回傳。
- 呼叫失敗時執行 `_exit()` 結束，仍符合整個函式不正常回傳。

相關筆記：[[fexecve]]、[[memfd_create 記憶體匿名檔案建立]]。

## 五、例外與 `[[noreturn]]`

函式只會拋出例外但例外可被攔截時，通常不使用 `[[noreturn]]`：

```cpp
void loadConfig() {
    throw std::runtime_error("設定格式錯誤");
}

try {
    loadConfig();
} catch (const std::exception&) {
    // 呼叫端處理例外後可能繼續執行
}
```

只有確認例外不會被正常攔截並繼續、或搭配終止機制時，才考慮標記。

若希望同時保留例外 RAII 清理，優先拋出例外並在最外層處理；需要立即結束行程時，再使用致命終止函式。

## 六、常見錯誤

### 實際可以正常回傳

```cpp
[[noreturn]] void badImplementation() {
    // 缺少 exit、abort、無限迴圈或例外
}
```

若控制流程到達函式結尾，會違反屬性承諾並觸發未定義行為。

### 條件分支漏掉不回傳路徑

```cpp
[[noreturn]] void invalid(bool stop) {
    if (stop) {
        std::abort();
    }
    // stop == false 時會正常到達結尾
}
```

當 `stop == false` 時仍可正常返回，因此不應標記。

### 使用於只在某些情況結束的函式

```cpp
// 正確：仍可能正常返回
void closeWhenRequested(bool requested) {
    if (requested) {
        std::exit(0);
    }
}
```

### 預期自動清理資源

`std::exit()` 不會展開呼叫堆疊上的區域變數解構流程；以下若外部資源需要釋放，不應直接透過它離開：

```cpp
[[noreturn]] void badCleanup() {
    Resource resource;
    std::exit(1);
}
```

可恢復錯誤應使用例外與 RAII；只在確認整個行程無法繼續時才呼叫致命終止。

## 七、編譯器診斷與最佳化

編譯器可利用此資訊：

- 判斷呼叫後不可到達的程式碼。
- 移除不可能執行的分支。
- 修正函式控制流程分析。
- 在除錯工具中提供更精確的呼叫後狀態。

GCC／Clang 可搭配：

```bash
c++ -std=c++17 -Wall -Wextra -Wpedantic -c example.cpp
```

若函式實際可能返回，編譯器可能診斷類似：

```text
function declared 'noreturn' should not return
```

實際訊息依編譯器與版本而異。

## 八、對照 C 語言

C11 使用 `_Noreturn`：

```c
_Noreturn void fatal(void);
```

C++11 使用標準屬性：

```cpp
[[noreturn]] void fatal();
```

C++ 不需要編譯器私有擴充；一般直接使用標準屬性即可。

## 九、適用情境

適合：

- 致命錯誤處理。
- 行程終止包裝函式。
- 無正常結束路徑的常駐主迴圈。
- 成功後取代行程映像的執行介面。

不適合：

- 普通驗證失敗。
- 可回傳錯誤碼的函式。
- 只記錄錯誤後繼續執行的函式。
- 可能由呼叫端攔截例外並恢復的函式。

## 十、與函式指標的關係

屬性不是函式指標型別的一部分：

```cpp
[[noreturn]] void fatal(const char* message);

using FatalFunction = void (*)(const char*);
FatalFunction callback = fatal;
```

公開介面仍應保留宣告上的 `[[noreturn]]`，讓呼叫端能取得不回傳資訊。

## 十一、速查結論

1. `[[noreturn]]` 宣告函式不會正常回傳。
2. 本身不終止行程；需搭配終止、例外、無限迴圈或映像替換。
3. 所有可執行控制流程都不得正常到達函式結尾。
4. 有可能正常返回時，絕對不應標記。
5. 適合致命啟動錯誤與不應由呼叫端恢復的系統層流程。

## 十二、實作練習

### 練習一：建立可攜的致命錯誤函式

先建立標準、可攜的版本：

```cpp
#include <cstdio>
#include <cstdlib>

[[noreturn]] void fatal(const char* message) {
    std::fprintf(stderr, "致命錯誤：%s\n", message);
    std::exit(EXIT_FAILURE);
}
```

預期行為：

```cpp
fatal("設定檔不存在");
// 不會繼續執行後續程式碼
```

### 練習二：加入錯誤碼與測試分支

```cpp
#include <cstdio>
#include <cstdlib>

[[noreturn]] void fatalExit(const char* message, int exitCode) {
    std::fprintf(stderr, "錯誤：%s（結束碼：%d）\n", message, exitCode);
    std::exit(exitCode);
}
```

呼叫：

```cpp
fatalExit("無法建立 memfd", 1);
```

驗證重點：

- 呼叫後沒有繼續執行的程式碼。
- 結束碼可在系統或服務管理器中查閱。
- 訊息不包含未初始化或過期的記憶體。

### 練習三：比較可能回傳與不回傳

下面是正確的不回傳函式：

```cpp
[[noreturn]] void stopBecauseInvalidState() {
    std::abort();
}
```

下面是錯誤的標記：

```cpp
[[noreturn]] void stopWhenRequested(bool requested) {
    if (requested) {
        std::abort();
    }
    // requested 為 false 時會正常返回，違反承諾
}
```

應改成：

```cpp
void stopWhenRequested(bool requested) {
    if (requested) {
        std::abort();
    }
}
```

### 練習四：對接執行映像替換

```cpp
#include <unistd.h>

[[noreturn]] void execFromMemfd(
    int fd,
    char* const argv[],
    char* const envp[]) {

    ::fexecve(fd, argv, envp);
    ::_exit(127);
}
```

成功時：目前行程映像由新程式取代。

失敗時：以結束碼 `127` 結束行程。

因此整個函式都不會正常回傳呼叫端。

## 十三、編譯與除錯指令

使用 GCC／Clang 編譯：

```bash
c++ -std=c++17 -Wall -Wextra -Wpedantic -c fatal_example.cpp
```

啟用較完整的靜態分析：

```bash
c++ -std=c++17 -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion fatal_example.cpp
```

使用更嚴格的未定義行為檢查：

```bash
c++ -std=c++17 -fsanitize=undefined,address -g fatal_example.cpp -o fatal_example
```

若編譯器仍不支援標準屬性，應先確認編譯器標準設定，而非直接回到私有語法：

```bash
c++ -std=c++17 fatal_example.cpp
```

## 十四、在 person_tracker loader 中的對照

目前載入器實作：

```cpp
[[noreturn]] void fatal(const std::string& msg) {
    std::fprintf(stderr, "person_tracker_loader: %s\n", msg.c_str());
    std::exit(1);
}
```

此函式只負責：

- 透過 `stderr`輸出載入器錯誤。
- 呼叫 `std::exit(1)` 終止整個載入器行程。
- 不讓呼叫端繼續執行租約、解密或啟動流程。

典型呼叫點：

```cpp
if (fd < 0) {
    fatal("memfd_create 失敗");
}
```

編譯器可據此推斷：

- `fd < 0` 時不會繼續到 memfd 寫入區段。
- 呼叫端不需要處理從 `fatal()` 正常回傳的情況。
- 錯誤分支後的控制流程不是正常執行路徑。

後續會直接執行或失敗：

```cpp
fexecve(fd, child_argv.data(), environ);
fatal("fexecve 失敗，無法啟動解密後的主程式");
```

若 `fexecve()` 成功：主程式取代載入器行程，不會執行下一行。

若 `fexecve()`失敗：呼叫 `fatal()` 結束載入器行程。

因此這個標記在此處是精確且合理的。

## 十五、延伸索引

相關筆記：

- [[編譯器私有擴充]]
- [[C++ 常用程式終止方法比較表]]
- [[C++ reference]]
- [[C++ operator]]
- [[C++ 預先定義巨集]]
- [[compiler_optimization]]
- [[process]]
- [[Application_binary_interface]]
- [[fexecve]]
- [[memfd_create 記憶體匿名檔案建立]]

本筆記集中記錄：

- `[[noreturn]]`標準語意。
- 不回傳函式的實作方式。
- 常見不回傳實作的清理差異。
- person_tracker載入器中的實際應用。

編譯器私有語法、GNU屬性、MSVC屬性與內建函式請參閱[[編譯器私有擴充]]。
