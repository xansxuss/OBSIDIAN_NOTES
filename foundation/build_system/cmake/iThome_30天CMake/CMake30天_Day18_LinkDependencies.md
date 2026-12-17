---
title: CMake30天 Day 18 注意！Link dependencies
source: https://ithelp.ithome.com.tw/articles/10321273
author: erichung0404
published: 2023-09-18
created: 2026-11-04
description: 說明避免 static library 被重複 link 的做法，並用 symbol visibility、generate_export_header 與 WHOLE_ARCHIVE 只 export 必要的 symbols。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - linker
  - symbol-visibility
  - generate_export_header
  - whole-archive
  - ithome-ironman
---

# CMake30天 Day 18 注意！Link dependencies

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day17_什麼是Symbols]]｜下一篇：[[CMake30天_Day19_InstallBasics]]

## 本日目標

link libraries 時要注意：盡量不要讓 static library 被重複 link，並只 export 必要的 symbols，讓程式更安全、輕量、執行更快。

## 問題：static library 被重複 link

範例結構：`Main` 同時 link `StaticLib` 與 `SharedLib`，而 `SharedLib` 也 link `StaticLib`。

```cpp
// main.cpp
extern int x;           // 來自 StaticLib
void Foo();             // 來自 SharedLib
int main() { Foo(); std::cout << x << std::endl; return 0; }
```

- 若 `SharedLib` 以 PRIVATE link `StaticLib`，`SharedLib` 自己會有一份 StaticLib 的內容，`Main` link `StaticLib` 時又塞了一份。
- 結果：最終同時存在**兩份** StaticLib 的 global variable，分別在 `Main` 與 `SharedLib` 中，兩邊讀寫的值會不一致。

## 解法：由 SharedLib 提供 StaticLib 的 symbols

- 讓 `SharedLib` 統一提供，`Main` 只 link `SharedLib`。
- 但這時 StaticLib 的 symbols 只有 `SharedLib` 看得到，還需要處理 export。

## Symbol Visibility

- gcc、clang 預設會 export `SharedLib` 的**所有** symbols，造成檔案變大、執行變慢。
- 較好的做法：預設全部隱藏，需要才 export。

```cmake
set(CMAKE_CXX_VISIBILITY_PRESET hidden)       # 預設隱藏所有 symbols
set(CMAKE_VISIBILITY_INLINES_HIDDEN TRUE)     # inline 函式也隱藏
```

- 改完之後 `Main` 看不到 `Foo()`，link 出現 `undefined reference to 'Foo()'`，需要把需要的 symbol 重新 export。

## Export Symbols：`generate_export_header()`

```cmake
include(GenerateExportHeader)               # 先 include module
generate_export_header(SharedLib)           # 產生 <target>_export.h，內含 SHAREDLIB_EXPORT 巨集
```

- 產生的巨集會依 compiler 轉成不同關鍵字：Visual Studio 是 `__declspec()`，gcc 是 `__attribute__()`。
- 把巨集加在想 export 的 function、variable 或 class 前面：

```cpp
#include "sharedlib_export.h"

SHAREDLIB_EXPORT void Foo() {}     // 會被 export
void Bar() {}                      // 沒加巨集，不會出現在 dynamic symbol table
```

- 要讓使用者找得到產生的 header，需 `target_include_directories(SharedLib PUBLIC ${CMAKE_CURRENT_BINARY_DIR})`。
- 用 `nm -gDC` 驗證：`-g` 只看外部 symbols、`-D` 看 dynamic symbols、`-C` demangle。結果只會有 `Foo()`，沒有 `Bar()`。

## 我全都要：WHOLE_ARCHIVE

- 若 `SharedLib` **沒有用到** `StaticLib` 的某些 symbols（例如 `x`），linker 會直接丟掉，之後 `Main` 需要時就找不到。
- 在 `Foo()` 內用到 `x`（如 `++x`），`x` 才會出現在 dynsym。
- 想在沒用到時也保留：告訴 linker 保留整個 archive。gcc、clang 的選項語法不同，所以用 CMake 的 compiler-independent 寫法：

```cmake
target_link_libraries(SharedLib PRIVATE
    $<LINK_LIBRARY:WHOLE_ARCHIVE,StaticLib>   # 即使沒用到也保留 StaticLib 的 symbols
)

# StaticLib 也要能使用 SharedLib 產生的 export header
target_include_directories(StaticLib PUBLIC ${CMAKE_CURRENT_BINARY_DIR})
```

```cpp
// static_lib.cpp
#include "sharedlib_export.h"
SHAREDLIB_EXPORT int x = 10;         // 讓 x 被 export
```

- 之後再用 `nm`/`objdump` 確認，即使 `SharedLib` 沒用到，dynsym 仍含 `x`，`Main` 只 link `SharedLib` 就找得到。
- `--whole-archive` 與編譯器差異呼應 [[CMake30天_Day10_BuildBasics]] 的 `LINKER:`/`SHELL:` 說明；查看 symbols 的工具見 [[CMake30天_Day17_什麼是Symbols]]。

## 小結

- 避免同一個 static library 被多條路徑重複 link。
- 預設 hidden，用 `generate_export_header()` 精準 export。
- 需要保留沒被使用的 symbols 時，用 `WHOLE_ARCHIVE`。
- 下一篇：[[CMake30天_Day19_InstallBasics]]（作者說原訂內容在 Day 15 已介紹過，改為提前講原定 Day 20 的安裝內容）。
