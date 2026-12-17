---
title: CMake30天 Day 09 第一個 CMake 專案
source: https://ithelp.ithome.com.tw/articles/10316273
author: erichung0404
published: 2023-09-09
created: 2026-11-04
description: 建立第一個 CMake 專案，說明 cmake_minimum_required、project、語言標準變數與 add_subdirectory，並以 Unix Makefiles 分別 build Debug 與 Release。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - CMakeLists
  - project
  - add_subdirectory
  - debug-build
  - ithome-ironman
---

# CMake30天 Day 09 第一個 CMake 專案

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day08_Target類型]]｜下一篇：[[CMake30天_Day10_BuildBasics]]

> [!note] 完整度
> 抓取到的原文有部分條列遺失，語言標準變數的說明依原文可見內容與 CMake 官方語意整理。

## 本日目標

- 依 Day 3 的流程（configure、build、test、install、package），先專注在 **configure 與 build**，把可執行檔建出來。
- 範例在 Linux 開發；Linux 檔案系統可參考 FHS（Filesystem Hierarchy Standard），Day 20 會用到。

## 專案架構

```text
cmake-example/
├─ CMakeLists.txt        # 最上層 build script
├─ src/
│  ├─ CMakeLists.txt     # src 的 build script
│  └─ main.cpp           # 主程式入口點
```

- `src` 是 source directory，CMake 會依此路徑自動建出一系列 cache variables（Day 4）。
- build directory 之後由 CMake 自動產生。

## 最上層 `CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.26)         # 必須是第一行
project(HelloWorld
    LANGUAGES C CXX
)

set(CMAKE_CXX_STANDARD 11)                   # 建議使用的 C++ 標準
set(CMAKE_CXX_STANDARD_REQUIRED ON)          # 低於此標準就報錯
set(CMAKE_CXX_EXTENSIONS OFF)                # 不用 compiler 專屬擴充

add_subdirectory(src)                        # 進入 src 處理它的 CMakeLists.txt
```

`src/CMakeLists.txt`：

```cmake
add_executable(HelloWorld_Main
    main.cpp
)
```

## 各指令說明

### `cmake_minimum_required()`

```cmake
cmake_minimum_required(VERSION major.minor[.patch[.tweak]])
```

- 一定要放在第一行。
- 主要是相容性考量：CMake 3.0 起有 breaking change，且每個小版本行為可能不同（可參考 `cmake_policy()`）。
- `major`、`minor` 代表有新 feature，`patch` 代表修 bug，`tweak` 很少用到。

### `project()`

```cmake
project(<PROJECT-NAME>
        [VERSION <major>[.<minor>[.<patch>[.<tweak>]]]]
        [DESCRIPTION <project-description-string>]
        [HOMEPAGE_URL <url-string>]
        [LANGUAGES <language-name>...])
```

- 建議在 `cmake_minimum_required()` 的下一行就執行。
- 專案名稱：不能有空格，通常只用字母與底線；部分 generator（如 Xcode、Visual Studio）會用到。
- 好習慣是寫清楚專案版本，讓 CMake 其他部分可以引用。
- CMake 會檢查指定語言的 compiler、linker 是否能正常使用。
- `LANGUAGES`：預設是 `C`、`CXX`；給 `NONE` 就不檢查語言；多語言以空格分隔。
- 支援語言包含 `C`、`CXX`、`CSharp`（CMake 3.8 起）、`CUDA`、`OBJC`（3.8 起）、`OBJCXX`、`Fortran`、`HIP`、`ISPC`、`Swift`、`ASM` 系列等。

### `CMAKE_<LANG>_STANDARD` 三件組

- 這三個變數通常搭配使用，且因為 C/C++ 標準需要對應的 compiler、linker 版本，最好一開始就在 `project()` 之後設定。範例以 CXX 為例，可換成其他語言（如 C）。

| 變數 | 作用 |
|---|---|
| `CMAKE_CXX_STANDARD` | 指定語言標準；只是「建議」、沒有強制力，若 compiler 不支援，仍會退回最接近的標準版本 |
| `CMAKE_CXX_STANDARD_REQUIRED` | 標準的最低要求，低於指定版本會直接報錯 |
| `CMAKE_CXX_EXTENSIONS` | 是否使用 compiler 擴充。為了讓專案容易被他人使用，建議不要用 compiler-specific 擴充，故設為 `OFF` |

### `add_executable()`

- 新增 executable target，Day 8 已介紹：[[CMake30天_Day08_Target類型]]。

### `add_subdirectory()`

```cmake
add_subdirectory(source_dir [binary_dir] [EXCLUDE_FROM_ALL] [SYSTEM])
```

- `source_dir`：source tree 內用相對路徑（相對於 source directory）；在 source tree 外才用絕對路徑。
- `binary_dir`：預設會在 binary directory 建立與 `source_dir` 同名的資料夾；相對路徑是相對於 binary directory，source tree 外才用絕對路徑。
- `EXCLUDE_FROM_ALL`：控制該子資料夾的 target 是否納入專案的 `ALL` target。
- `SYSTEM`：讓子資料夾的 non-imported targets 把該資料夾加入 system header search path，這是給 consuming targets（link 它的 target）使用的。
  - 如果該資料夾本來就在我們專案裡，不必加到 system header search path。
  - 真正需要的是 imported targets（外部資源），但 imported targets 被加進來時 CMake 已自動處理。
  - 所以通常只用在 vendor 目錄；有選擇的話，還是建議改用 imported targets。

## 決定 Generator 並 build

- 使用較熟悉的 Makefile（Unix Makefiles）。它是 **single-config generator**，一次只能 build 一種 config（見 [[CMake30天_Day06_Generators]]）。

```bash
cmake -S src -B build -G "Unix Makefiles"   # configure：指定 source、build directory 與 generator
cmake --build build                         # build
```

## Debug build

為了日後除錯方便，另外建立 Debug 與 Release 兩個 build directory（因為是 single-config，所以要分開）：

```bash
cmake -S src -B build-Debug -G "Unix Makefiles" -DCMAKE_BUILD_TYPE:STRING=Debug
cmake --build build-Debug

cmake -S src -B build-Release -G "Unix Makefiles" -DCMAKE_BUILD_TYPE:STRING=Release
cmake --build build-Release
```

```text
cmake-example/
├─ CMakeLists.txt
├─ build-Debug/
├─ build-Release/
└─ src/
```

> [!bug] 原文疑似不一致
> 原文將型別寫成 `CMAKE_BUILD_TYPE:BOOL`，但 build type 是字串，應用 `:STRING`（上面已修正）。另外原文 Release 範例的 `-S` 寫成 `.`，與前面的 `src` 不一致，這裡統一用 `src`。

### 如何檢查 build 版本

- single-config generator 可先用 `CMAKE_BUILD_TYPE` 確認：

```cmake
message(DEBUG "Build type: ${CMAKE_BUILD_TYPE}")
```

```bash
cmake -S . -B build-Debug -G "Unix Makefiles" -DCMAKE_BUILD_TYPE:STRING=Debug --log-level=DEBUG
```

- 但 multi-config generator 是 build 階段才決定 type，這招會失效。
- 較可靠的做法是 generator expression（Day 26 介紹），搭配 `add_custom_target()`：

```cmake
set(isDebug "$<IF:$<CONFIG:Debug>, is debug, not debug>")
add_custom_target(mytarget
    COMMAND ${CMAKE_COMMAND} -E echo "isDebug? ${isDebug}"
    VERBATIM
)
```

## 與你的專案慣例的關聯

- 這個範例的 build directory 是 `build/`、`build-Debug/`，與你偏好的輸出配置（`bin/<平台>`、`lib/<平台>`）不同；日後可參考 [[CMake_初探]] 與 [[cmake_reference]] 調整輸出目錄。

## 下一篇

- 開始寫自己的 library 前，先看 link 時的注意事項：[[CMake30天_Day10_BuildBasics]]。
