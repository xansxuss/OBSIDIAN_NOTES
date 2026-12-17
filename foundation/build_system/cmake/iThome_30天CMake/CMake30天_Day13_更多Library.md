---
title: CMake30天 Day 13 更多 Library
source: https://ithelp.ithome.com.tw/articles/10317726
author: erichung0404
published: 2023-09-13
created: 2026-11-04
description: 介紹引入外部套件的各種手段，包含 include()、find_package()、FindPkgConfig 的 pkg_check_modules 與 FetchContent 的用法與參數。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - find_package
  - pkg-config
  - FetchContent
  - external-library
  - ithome-ironman
---

# CMake30天 Day 13 更多 Library

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day12_寫出我的第一個Library]]｜下一篇：[[CMake30天_Day14_加入SystemLibrary]]

## 本日脈絡

- 前面介紹的是自己寫的 internal libraries，今天開始處理 **external libraries**。
- 難處在於「怎麼找到」與「怎麼引入」。依套件提供的東西選擇方法：

| 套件提供 | 引入方式 |
|---|---|
| `<module>.cmake` 或 `Find<module>.cmake` | `include()` / `find_package()` |
| 可從網路下載（如 GitHub） | `FetchContent` module |
| 只有 `*.pc` | `FindPkgConfig` 的 `pkg_check_modules()` / `pkg_search_modules()` |
| 都沒有 | `add_custom_command()` 把 build 流程整合進 CMake，再用 `add_library(IMPORTED)` 變成 target |

- 今天沒有 Colab，先介紹之後三天會用到的概念；實作見 [[CMake30天_Day14_加入SystemLibrary]]、[[CMake30天_Day15_加入OpenSourceLibrary]]。

## `include()`

```cmake
include(<file|module> [OPTIONAL] [RESULT_VARIABLE <var>] [NO_POLICY_SCOPE])
```

- 可引入檔案本身或 `<module>.cmake`；`RESULT_VARIABLE` 會把檔名存進變數。
- 會去 `CMAKE_MODULE_PATH` 找 module 名稱並執行。
- **重要差異**：`include()` 與 `add_subdirectory()` 都會執行檔案，但 `include()` **不會建立新的 variable scope**，直接在 caller scope 執行，使用時要注意（variable scope 見 [[CMake30天_Day05_Functions與Modules]]）。

## `find_package()`

```cmake
find_package(<PackageName> [version] [EXACT] [QUIET] [MODULE]
             [REQUIRED] [[COMPONENTS] [components...]]
             [OPTIONAL_COMPONENTS components...] [GLOBAL] ...)
```

- **Module mode**：搜尋並執行 `Find<package-name>.cmake`。
- **Config mode**：尋找外部套件提供的 `<package-name>Config.cmake` 或 `<package-name>-config.cmake`。
- 可搭配 FetchContent：若在 `CMAKE_MODULE_PATH` 與內建路徑找不到，可把請求轉給 FetchContent 處理。

## FindPkgConfig

- 是 CMake 對 `pkg-config` 的抽象。`pkg-config` 會搜尋 `*.pc`（通常是 `<libname>.pc`），取得 link 所需的 cflags 等資訊。

`.pc` 範例（精簡）：

```text
prefix=/usr
exec_prefix=${prefix}
includedir=${prefix}/include
libdir=${exec_prefix}/lib

Name: foo
Description: The foo library
Version: 1.0.0
Cflags: -I${includedir}/foo
Libs: -L${libdir} -lfoo
```

- 若套件有依賴，`.pc` 內會有 `Requires.private` 等欄位，CMake 會一併處理。
- 這份 `.pc` 格式與你的 CMake 慣例中「編譯模組時也要輸出 `*.pc`」直接相關，對照 [[cmake_reference]]。

### `pkg_check_modules()`

```cmake
pkg_check_modules(<prefix> [REQUIRED] [QUIET]
                  [NO_CMAKE_PATH] [NO_CMAKE_ENVIRONMENT_PATH]
                  [IMPORTED_TARGET [GLOBAL]]
                  <moduleSpec> [<moduleSpec>...])
```

| 參數 | 說明 |
|---|---|
| `prefix` | 依它產生 `<prefix>_FOUND`、`<prefix>_LINK_LIBRARIES`、`<prefix>_INCLUDE_DIRS`、`<prefix>_CFLAGS` 等；有多個 moduleSpec 時變成 `<prefix>_<moduleName>_*` |
| `REQUIRED` | 找不到就終止 build |
| `NO_CMAKE_PATH`、`NO_CMAKE_ENVIRONMENT_PATH` | 把 CMake 的路徑從 pkg-config 搜尋路徑移除（前者是 cache variable，後者是 environment variable） |
| `IMPORTED_TARGET` | 建出 imported target `PkgConfig::<prefix>` |
| `GLOBAL` | 讓上述 imported target 成為 global scope |

### `pkg_search_modules()`

- 參數與上面相同，差別：`pkg_check_modules()` 會找**所有**列出的 moduleSpec；`pkg_search_modules()` **只取第一個搜尋到的**。
- 因此無法從 `<prefix>_*` 看出是哪一個，可用 `<prefix>_MODULE_NAME` 取得 module 名稱。

## FetchContent

由兩個 function 組成：`FetchContent_Declare()` 負責下載或更新，`FetchContent_MakeAvailable()` 負責把套件加入 build。

```cmake
FetchContent_Declare(<name> <contentOptions>... [SYSTEM]
  [OVERRIDE_FIND_PACKAGE | FIND_PACKAGE_ARGS args...])
```

| 選項 | 說明 |
|---|---|
| `<name>` | 宣告給 `MakeAvailable` 用的名稱 |
| `<contentOptions>` | Download、Update、Patch 類選項，如 `GIT_REPOSITORY`、`GIT_TAG`、`URL`、`URL_HASH`；`URL` 可以是本機檔案路徑 |
| `SYSTEM` | 讓 subdirectory 的 `INTERFACE_INCLUDE_DIRECTORIES` 成為 system header search paths |
| `OVERRIDE_FIND_PACKAGE` | 之後的 `find_package()` 會找 `MakeAvailable` 產生的 package config；須搭配 `FetchContent_MakeAvailable()` 否則會 error |
| `FIND_PACKAGE_ARGS` | 當 `FETCHCONTENT_TRY_FIND_PACKAGE_MODE` 設為 true（opt-in），`MakeAvailable` 會先用 `find_package()` 找，這些參數會傳給它 |

```cmake
FetchContent_MakeAvailable(<name1> [<name2>...])
```

- **依賴順序陷阱**：若套件 `uses_other` 自己也用 FetchContent 拉 `other`，應先宣告所有 dependencies，再一次 `MakeAvailable`，否則你自己宣告的 `other` 會被跳過：

```cmake
FetchContent_Declare(uses_other ...)
FetchContent_Declare(other ...)
FetchContent_MakeAvailable(uses_other other)   # 正確：先全部 Declare，再一起 MakeAvailable
```

## 小結

- 有 Config/Find module 用 `find_package()`；只有 `.pc` 用 pkg-config；要直接抓原始碼用 FetchContent（作者認為最好用）。
- 實作在下一篇：[[CMake30天_Day14_加入SystemLibrary]]。
