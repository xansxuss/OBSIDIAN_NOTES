---
title: CMake install 目的地錯位：lib 與 include 沒有裝進平台子目錄
source:
author:
published:
created: 2026-10-19
description: install(TARGETS/FILES) 的 DESTINATION 若沒帶平台變數，lib 與 include 會落在 install/ 而不是 install/X86/。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - install
  - build-system
  - RPATH
  - demuxer
  - FFmpeg
---

## 問題現象

預期安裝結果：

```
install/X86/{bin, lib, include}
```

實際結果：

- `bin/` 在 `install/X86/bin`（正確）。
- `lib/` 與 `include/` 卻在 `install/lib`、`install/include`（錯位）。
- 一開始甚至完全沒有 `lib/`。

相關模組：[[demuxer]]，底層用 [[FFmpeg]]。

## 原因分析

### 1. 沒有 install 規則就沒有 lib

- `LIBRARY_OUTPUT_DIRECTORY` / `ARCHIVE_OUTPUT_DIRECTORY` 只是 **build 階段**的輸出位置。
- 只有 `install()` 規則才會在 `cmake --install` 時複製檔案。
- 函式庫沒有被登記到 `install()`，所以不會出現在 install 目錄。

### 2. DESTINATION 相對路徑接在 prefix 後面

- `DESTINATION lib` 會變成 `${CMAKE_INSTALL_PREFIX}/lib`。
- 此專案的 `CMAKE_INSTALL_PREFIX` 是 `install/`，平台子目錄 `X86` 是 bin 的規則自己寫進路徑的。
- 所以 lib / include 必須**用同一個變數**（本專案是 `${PLATFORM_DIR}`）補上平台層。

### 3. 舊檔不會自動刪除

- 之前錯位安裝的 `install/lib`、`install/include` 會一直留著。
- 修正後要手動清掉，避免誤判。

## 解法

```cmake
# LIBRARY 對應動態庫 (.so)，ARCHIVE 對應靜態庫 (.a)，兩個都寫才涵蓋 SHARED / STATIC / BOTH。
# ${DEMUXER_TARGETS} 在 foreach 之前就已填好，所以 install 要寫在它之後。
install(TARGETS ${DEMUXER_TARGETS}
  LIBRARY DESTINATION ${PLATFORM_DIR}/lib
  ARCHIVE DESTINATION ${PLATFORM_DIR}/lib
)

# demuxer.h 會 include codec_types.h，兩個都要裝，外部專案才能直接使用。
install(FILES
  ${CMAKE_CURRENT_SOURCE_DIR}/include/demuxer.h
  ${CMAKE_CURRENT_SOURCE_DIR}/../include/codec_types.h
  DESTINATION ${PLATFORM_DIR}/include
)
```

### 重新安裝流程

```bash
rm -rf install/include install/lib      # 清掉錯位的舊檔
cmake -S . -B build
cmake --build build
cmake --install build
tree install
```

## 重點整理

| 項目 | 說明 |
|---|---|
| build 輸出 vs install | 前者是編譯產物位置，後者要靠 `install()` 規則 |
| 相對 DESTINATION | 接在 `CMAKE_INSTALL_PREFIX` 後面 |
| 平台子目錄 | 與 bin 共用同一個變數（`PLATFORM_DIR`），不要自己用 `CMAKE_SYSTEM_PROCESSOR`（x86 上是 `x86_64`，會變成 `install/x86_64/lib`） |
| `install(TARGETS)` | 純安裝不匯出時，不需要 `$<INSTALL_INTERFACE:...>` |
| 舊檔 | CMake 不會清理，需手動刪除 |

## 容易踩的坑

### DEMUXER_LIB_TYPE 是 CACHE 變數

- 曾經指定過 `-DDEMUXER_LIB_TYPE=STATIC`，之後只會產生 `.a`。
- 重新 configure 時要明確指定：

```bash
cmake -S . -B build -DDEMUXER_LIB_TYPE=BOTH
```

### RPATH：install 會移除 build 的 RPATH

- 裝好後執行 `install/X86/bin/demuxer_test`，可能出現 `libdemuxer.so: cannot open shared object file`。
- 解法（放頂層 CMakeLists.txt）：

```cmake
# $ORIGIN 是執行檔自己所在的目錄；bin/ 與 lib/ 同層，所以用 ../lib。
set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib")
```

- 驗證：

```bash
ldd install/X86/bin/demuxer_test | grep demuxer
```

### 靜態庫不帶依賴資訊

- FFmpeg 是 `PRIVATE` 連結，安裝出去的 `.a` 不記錄依賴。
- 若外部專案連 `libdemuxer.a`，要自己再連 FFmpeg。
- 同一個 CMake 專案內用 `target_link_libraries(x demuxer)` 則 CMake 會自動處理。

## 補充：不要照搬別的模組的 install_module_package

- 別的專案的 `install_module_package()` 是自訂共用函式，這個專案不一定有定義。
- 該函式會產生 Config.cmake，才需要 `$<BUILD_INTERFACE>` / `$<INSTALL_INTERFACE>` 與 `EXTRA_CONFIG_CODE`。
- 只需要把 `.so`、`.a`、標頭裝到 `install/X86` 時，標準 `install(TARGETS / FILES)` 就夠了。

## 相關筆記

- [[cmake]]
- [[cross_compile]]
- [[RPATH]]
- [[FFmpeg]]