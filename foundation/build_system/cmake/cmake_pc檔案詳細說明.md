---
title: .cmake 與 .pc 檔案詳細說明
source:
author:
published:
created: 2026-11-05
description: 說明 pkg-config 的 .pc 與 CMake Package 的 .cmake 檔案結構、產生方式與使用端用法。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - pkg-config
  - build-system
  - find_package
  - library-packaging
---

## 一、核心概念

`.pc` 與 `.cmake` 都是「**告訴別人怎麼使用你的函式庫**」的描述檔，差別在服務對象。

| 項目 | `.pc`（pkg-config） | `.cmake`（CMake Package） |
|---|---|---|
| 使用者 | 任何建置系統（Makefile、Meson、gcc 指令列） | 只有 CMake |
| 使用方式 | `pkg-config --cflags --libs mylib` | `find_package(mylib)` |
| 內容本質 | 純文字，描述 include 與連結參數 | CMake 腳本，可建立 imported target |
| 傳遞相依性 | `Requires:` 欄位 | `find_dependency()` 與 target 屬性 |
| 搜尋路徑 | `PKG_CONFIG_PATH` | `CMAKE_PREFIX_PATH`、`<Pkg>_DIR` |

> [!tip] 建議
> 同時提供兩者，模組才能被各種專案使用。相關基礎見 [[CMake30天_Day23_讓別人Link我的Project]]、[[CMake30天_Day22_打包我的Project]]。

## 二、`.pc` 檔案（pkg-config）

### 結構

分成「變數定義」與「欄位」兩部分：

```pc
prefix=/opt/mylib
libdir=${prefix}/lib/Linux-aarch64
includedir=${prefix}/include

Name: mylib
Description: My demuxer module
Version: 1.2.0
Requires: libavformat >= 58.0
Requires.private: zlib
Libs: -L${libdir} -lmylib
Libs.private: -lpthread -lm
Cflags: -I${includedir}
```

### 欄位

| 欄位 | 功用 |
|---|---|
| `Name` | 人類可讀名稱（查詢名稱其實是**檔名**） |
| `Version` | 供 `--atleast-version` 比對 |
| `Requires` | 公開相依，連結時一併帶入 |
| `Requires.private` | 只有靜態連結才需要的相依 |
| `Libs` / `Libs.private` | 連結參數（`-L`、`-l`） |
| `Cflags` | 編譯參數（`-I`、`-D`） |

### 常用指令

```bash
export PKG_CONFIG_PATH=/opt/mylib/lib/Linux-aarch64/pkgconfig:$PKG_CONFIG_PATH

pkg-config --exists mylib && echo OK     # 檢查是否存在
pkg-config --modversion mylib            # 版本
pkg-config --cflags --libs mylib         # 編譯與連結參數
pkg-config --libs --static mylib         # 靜態連結（含 .private）

g++ main.cpp $(pkg-config --cflags --libs mylib) -o app
```

### 可搬移（relocatable）寫法

寫死 `prefix` 搬家就失效，改用 `${pcfiledir}`（`.pc` 所在目錄）：

```pc
# .pc 位於 <root>/lib/Linux-aarch64/pkgconfig/，往上三層即 <root>
prefix=${pcfiledir}/../../..
```

可搬移概念對照 [[CMake30天_Day21_RelocatableProject]]。

## 三、`.cmake` 檔案

### 種類

| 檔案 | 角色 | 誰產生 |
|---|---|---|
| `<Pkg>Config.cmake` | `find_package` 的入口 | 手寫 `.in` 範本，CMake 展開 |
| `<Pkg>ConfigVersion.cmake` | 版本相容性檢查 | `write_basic_package_version_file()` |
| `<Pkg>Targets.cmake` | 匯出 imported target | `install(EXPORT ...)` |
| `<Pkg>Targets-<config>.cmake` | 各組態的實際檔案路徑 | 自動產生 |
| `Find<Pkg>.cmake` | 給沒有提供 Config 的第三方函式庫 | 手寫（例：[[FindCUDADriver_優缺點分析]]） |

### `find_package` 兩種模式

- **Module 模式**：找 `Find<Pkg>.cmake`，先 `CMAKE_MODULE_PATH`，再 CMake 內建目錄。
- **Config 模式**：找 `<Pkg>Config.cmake`，在 `<Pkg>_DIR`、`CMAKE_PREFIX_PATH` 下搜尋 `<prefix>/`、`<prefix>/cmake/`、`<prefix>/lib/cmake/<Pkg>/`、`<prefix>/lib/<arch>/cmake/<Pkg>/`。

### Config 範本（`.in`）

```cmake
@PACKAGE_INIT@                                  # 提供 set_and_check 等，使路徑可搬移

include(CMakeFindDependencyMacro)
find_dependency(Threads)                        # 相依套件，使用者不必自己找

include("${CMAKE_CURRENT_LIST_DIR}/mylibTargets.cmake")

check_required_components(mylib)                # 檢查使用者要求的 COMPONENTS
```

### Targets 的關鍵

`Targets.cmake` 以自身位置反推安裝根目錄（`_IMPORT_PREFIX`），所以整包搬走仍可使用；target 上的 include 路徑必須用 `BUILD_INTERFACE` / `INSTALL_INTERFACE` 區分，不可寫絕對路徑。

## 四、完整範例（輸出至 `bin/<平台>`、`lib/<平台>`）

### 目錄結構

```text
mylib/
├── CMakeLists.txt
├── include/mylib/mylib.h
├── src/mylib.cpp
├── cmake/mylibConfig.cmake.in
├── mylib.pc.in
└── (建置後產生)
    ├── bin/Linux-aarch64/
    ├── lib/Linux-aarch64/
    │   ├── libmylib.so
    │   ├── pkgconfig/mylib.pc
    │   └── cmake/mylib/{mylibConfig,mylibConfigVersion,mylibTargets}.cmake
    └── include/mylib/mylib.h
```

### 原始碼（不使用標準函式庫）

```cpp
// include/mylib/mylib.h
#pragma once
#if defined(_WIN32)
  #define MYLIB_API __declspec(dllexport)      // Windows 匯出符號
#else
  #define MYLIB_API __attribute__((visibility("default")))
#endif

extern "C" {
    MYLIB_API int mylib_add(int a, int b);     // 示範用的匯出介面
}
```

```cpp
// src/mylib.cpp
#include "mylib/mylib.h"

extern "C" int mylib_add(int a, int b)
{
    return a + b;   // 不依賴任何標準函式庫
}
```

### `.pc` 範本（`mylib.pc.in`）

```pc
prefix=@CMAKE_INSTALL_PREFIX@
libdir=${prefix}/lib/@PLATFORM@
includedir=${prefix}/include

Name: mylib
Description: @PROJECT_DESCRIPTION@
Version: @PROJECT_VERSION@
Libs: -L${libdir} -lmylib
Cflags: -I${includedir}
```

### `CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.16)
project(mylib VERSION 1.2.0 DESCRIPTION "Demo library" LANGUAGES CXX)

# (A) 平台名稱，供 bin/<平台>、lib/<平台> 共用
set(PLATFORM "${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")

# (B) 輸出目錄放在本目錄下；install 前綴也設為本目錄
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin/${PLATFORM})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/lib/${PLATFORM})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/lib/${PLATFORM})
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set(CMAKE_INSTALL_PREFIX ${CMAKE_CURRENT_SOURCE_DIR} CACHE PATH "" FORCE)
endif()

# (C) 目標：區分建置時與安裝後的 include 路徑
add_library(mylib SHARED src/mylib.cpp)
target_include_directories(mylib PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
set_target_properties(mylib PROPERTIES
  VERSION ${PROJECT_VERSION} SOVERSION 1 CXX_VISIBILITY_PRESET hidden)

# (D) 安裝與匯出
include(CMakePackageConfigHelpers)

install(TARGETS mylib EXPORT mylibTargets
  LIBRARY  DESTINATION lib/${PLATFORM}
  ARCHIVE  DESTINATION lib/${PLATFORM}
  RUNTIME  DESTINATION bin/${PLATFORM}
  INCLUDES DESTINATION include)
install(DIRECTORY include/ DESTINATION include)          # 複製 include 資料夾

install(EXPORT mylibTargets NAMESPACE mylib::
  DESTINATION lib/${PLATFORM}/cmake/mylib)               # mylibTargets.cmake

configure_package_config_file(cmake/mylibConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/mylibConfig.cmake
  INSTALL_DESTINATION lib/${PLATFORM}/cmake/mylib)       # mylibConfig.cmake

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/mylibConfigVersion.cmake
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)

configure_file(mylib.pc.in ${CMAKE_CURRENT_BINARY_DIR}/mylib.pc @ONLY)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/mylibConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/mylibConfigVersion.cmake
  DESTINATION lib/${PLATFORM}/cmake/mylib)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/mylib.pc
  DESTINATION lib/${PLATFORM}/pkgconfig)
```

### 區塊邏輯

| 區塊 | 功用 |
|---|---|
| (A) | 組出平台字串，所有路徑共用（見 [[cmake_判斷平台]]） |
| (B) | 控制編譯產物位置，並讓 install 結果與輸出目錄一致（見 [[cmake_install_目的地錯位]]） |
| (C) | `BUILD_INTERFACE` / `INSTALL_INTERFACE` 是匯出 target 的關鍵 |
| (D) | 依序產生 Targets、Config、ConfigVersion、`.pc` 並安裝（見 [[CMake30天_Day19_InstallBasics]]、[[CMake30天_Day20_安裝Project]]） |

```bash
cmake -S . -B build
cmake --build build
cmake --install build
```

## 五、使用端怎麼用

### CMake

```cmake
find_package(mylib 1.0 REQUIRED CONFIG)
add_executable(app main.cpp)
target_link_libraries(app PRIVATE mylib::mylib)   # include 與連結自動帶入
```

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/mylib
```

### pkg-config

```bash
export PKG_CONFIG_PATH=/path/to/mylib/lib/Linux-aarch64/pkgconfig
g++ main.cpp $(pkg-config --cflags --libs mylib) -o app
```

### CMake 讀取 `.pc`

```cmake
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavformat libavcodec)
target_link_libraries(app PRIVATE PkgConfig::FFMPEG)
```

此用法常見於 FFmpeg 類函式庫，見 [[FFmpeg_reference]]、[[cross_compile_ffmpeg]]。

## 六、常見問題

1. **找不到套件**：確認 `CMAKE_PREFIX_PATH` 或 `<Pkg>_DIR` 指到含 Config 檔的目錄；pkg-config 則看 `PKG_CONFIG_PATH`。
2. **`.pc` 的 `prefix` 寫死**：改用 `${pcfiledir}` 或安裝時重新產生。
3. **Targets 含絕對路徑**：改用 `BUILD_INTERFACE` / `INSTALL_INTERFACE`。
4. **交叉編譯**：`.pc` 路徑要用目標平台的，並設定 `PKG_CONFIG_LIBDIR` 與 `PKG_CONFIG_SYSROOT_DIR`，避免誤抓主機端函式庫（見 [[CMake30天_Day27_CrossCompile行前準備]]）。
5. **相依套件遺漏**：`.pc` 寫 `Requires:`，CMake 寫 `find_dependency()`，兩邊都要補。

## 七、相關筆記

- [[cmake_reference]]
- [[cmake_install]]
- [[cmake-install-resources-from-project-root]]
- [[CMake30天_Day16_管理Library版本]]
- [[CMake30天_系列索引]]
