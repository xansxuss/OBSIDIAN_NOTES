---
title: CMake30天 Day 10 Build Basics
source: https://ithelp.ithome.com.tw/articles/10316556
author: erichung0404
published: 2023-09-10
created: 2026-11-04
description: 整理 PRIVATE、PUBLIC、INTERFACE 繼承範圍，以及 compiler、linker、archiver flags 的 target 指令與重複選項被去除的陷阱。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - scope-keywords
  - compiler-flags
  - linker-flags
  - target_link_libraries
  - ithome-ironman
---

# CMake30天 Day 10 Build Basics

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day09_第一個CMake專案]]｜下一篇：[[CMake30天_Day11_Library類型]]

## 本日重點

- 認識設定 compiler、linker flags 的 target 指令。
- CMake 不會把 flags 原封不動傳給 compiler、linker，而是先處理（例如**去重複**），所以實際執行的命令可能與預期不同。

## Scope Keywords（繼承範圍）

承 Day 8（[[CMake30天_Day08_Target類型]]）：部分 target properties 處理後會傳給 compiler、linker，且可被繼承。

| 關鍵字 | 適用範圍 |
|---|---|
| `PRIVATE` | 只有 target 本身 |
| `PUBLIC` | target 本身，以及 link 它的 target（consuming targets） |
| `INTERFACE` | target 本身**不套用**，只有 link 它的 target 才繼承 |

- 設定 flags 前要先想：這個 flag 要不要讓 consuming targets 也套用？

## Compiler Flags

CMake 將 compiler flags 分成三類（以 gcc 為例，如 `-O`、`-g`）：

### Header search paths

```cmake
target_include_directories(targetName [AFTER|BEFORE] [SYSTEM]
  <PRIVATE|PUBLIC|INTERFACE> dir1 [dir2 ...])
```

- `AFTER` / `BEFORE`：新路徑加在搜尋順序的後面或前面。
- `SYSTEM`：加入 system header search paths，搜尋順序在一般路徑之後。

### Compile definitions

```cmake
target_compile_definitions(targetName
  <PRIVATE|PUBLIC|INTERFACE> item1 [item2 ...])
```

- 設定 compiler macro，格式為 `VAR` 或 `VAR=VALUE`。

### Compile options

```cmake
target_compile_options(targetName [BEFORE]
  <PRIVATE|PUBLIC|INTERFACE> item1 [item2 ...])
```

- 其他 compiler flags。注意重複的選項會被去重複（見下）。

## Linker Flags

分成兩類：

### Link libraries

```cmake
target_link_libraries(targetName
  <PRIVATE|PUBLIC|INTERFACE> item1 [item2 ...])
```

- `item` 可以是：**CMake library target 名稱（建議）**、絕對路徑、或 library 名稱。
- 用 target 名稱時，產生 linker 命令時會自動轉成該 library 的 built path。

### Link options

```cmake
target_link_options(targetName [BEFORE]
  <PRIVATE|PUBLIC|INTERFACE> item1 [item2 ...])
```

- 只放一般 linker flags，不用在這裡指定 link 其他 library（那是 `target_link_libraries` 的工作）。
- 只適用 executable、shared library、module library；static library 會忽略，要改用 `STATIC_LIBRARY_OPTIONS` property（見下 Archiver）。
- CMake 實際是由 compiler 啟動 linker，所以 flags 要經由 compiler 傳遞，而各 compiler 寫法不同：gcc 用 `-Wl,...`，clang 用 `-Xlinker ...`。
- 用 `LINKER:` 前綴，讓 CMake 依 compiler 自動轉成對應寫法：

```cmake
target_link_options(MyApp PRIVATE
  "LINKER:-stats"          # 由 CMake 轉成該 compiler 對應的 linker 傳遞寫法
)
```

## Archiver Flags

- 沒有對應的 target 指令（shorthand）可用，只能用 `set_property()`：

```cmake
set_property(TARGET TestLib_Greeting PROPERTY
  STATIC_LIBRARY_OPTIONS "--thin"     # 傳給 ar 的選項，結果為 ar qc ... --thin ...
)
```

## Deduplicating Options（去重複）

CMake 在傳給 compiler、linker 前，會先把重複的 options 去掉。這在兩個選項需要成組時會出問題。

```cmake
# 問題範例：兩組 -Xassembler 會被合併，重複的 -Xassembler 被去掉
target_compile_options(MyTarget PRIVATE
  -Xassembler --keep-locals
  -Xassembler --warn
)
# 實際變成：-Xassembler --keep-locals --warn   （第二個 --warn 沒有 -Xassembler，意義改變）
```

```cmake
# linker 版本（原文此段擷取不完整，細節請對照原文）：
# LINKER: 前綴本身不受去重影響，但同一個 compiler 轉接參數仍可能被重複去除
target_link_options(MyTarget PRIVATE
  "LINKER:-stats"
  "LINKER:-z,defs"
)
```

### 解法：`SHELL:` 前綴

- 加上 `SHELL:` 後，CMake 會把選項合併為以空白分隔的單一字串，不再被拆開去重。

```cmake
target_link_options(SomeTarget PRIVATE
  "LINKER:SHELL:-stats"
  "LINKER:SHELL:-z,defs"
)
# clang 下會變成：-Xlinker -stats -Xlinker -z -Xlinker defs

target_compile_options(SomeTarget PRIVATE
  "SHELL:-Xassembler --keep-locals"
  "SHELL:-Xassembler --warn"
)
# 變成：-Xassembler --keep-locals -Xassembler --warn
```

- 所有 `target_...()` 系列指令都可用 `SHELL:` 避免被去重複。
- 注意：`STATIC_LIBRARY_OPTIONS` **不支援** `LINKER:`。

## 小結

- 先決定 scope（`PRIVATE` / `PUBLIC` / `INTERFACE`），再選對應指令。
- 懷疑 flags 被 CMake 改寫時，用 `SHELL:` 與 `LINKER:` 控制。
- 下一篇回頭深入介紹 library 類型：[[CMake30天_Day11_Library類型]]。
