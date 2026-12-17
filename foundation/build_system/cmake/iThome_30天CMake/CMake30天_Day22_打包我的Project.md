---
title: CMake30天 Day 22 打包我的 Project
source: https://ithelp.ithome.com.tw/articles/10325185
author: erichung0404
published: 2023-09-22
created: 2026-11-04
description: 介紹用 CPack 把專案打包成 TGZ 等 archive，包含 CPack generator、CPackConfig.cmake 與 package target 的使用方式。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - CPack
  - package
  - TGZ
  - archive
  - ithome-ironman
---

# CMake30天 Day 22 打包我的 Project

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day21_RelocatableProject]]｜下一篇：[[CMake30天_Day23_讓別人Link我的Project]]

## 為什麼要打包

- Day 21 已能用 `cmake --install` 把 targets 與 headers 安裝到 FHS 對應路徑，但不能要求一般使用者去下 CMake 指令。
- 因此要把專案打包成 installer 或 archive 交給使用者（例如 PyTorch 提供 `pytorch-v2.0.1.tar.gz`，Day 30 會看）。
- 今天用 **CPack** 打最簡單的 TGZ，並簡介 RPM、DEB、FreeBSD 等格式；Windows 安裝檔（InnoSetup、NSIS、WIX）留到 Day 28、29。

## Package tools 的分類

- archives、UI installer、non-UI installer；CMake 也支援產生 json 讓 package manager（如 NuGet）安裝，可不經 CPack。
- TGZ（`.tar.gz`）是 archive 的一種，結尾有 `z` 通常是壓縮檔，差別只在壓縮工具（TBZ2、7Z、TXZ 等也都是 archive）。
- **SFX（self-extracting archive）**：是可被作業系統直接執行的壓縮檔，內含所有壓縮後的檔案，不需先解壓縮。

### archive 的共同 root directory

```cmake
if(CPACK_GENERATOR MATCHES "^(7Z|TBZ2|TGZ|TXZ|TZ|TZST|ZIP)$")   # 只有 archive generator 才套用
  set(CPACK_COMPONENT_INCLUDE_TOPLEVEL_DIRECTORY YES)
endif()
```

## CPack generators

- CPack 把各種 package tools 抽象化。和 CMake generator 產生 build script 不同，**CPack generator 產生 package script**。
- `cpack --help` 的 Generators 列出：7Z、Bundle、DragNDrop、External、IFW、NSIS、NSIS64、NuGet、STGZ、TBZ2、TGZ、TXZ、TZ、TZST、ZIP、productbuild。今天介紹 TGZ。
- 常用選項：`-G <generators>`（覆寫 `CPACK_GENERATOR`）、`-C <Configuration>`、`--config <configFile>`、`-B <packageDirectory>`、`-P`、`-R`、`--preset`。

## CPack module 的運作

- `include(CPack)` 後會自動在 `PROJECT_BINARY_DIR` 產生：
  - `CPackConfig.cmake`：打包 binaries 的設定
  - `CPackSourceConfig.cmake`：打包 source files 的設定
- 同時建立 `package` target，可用 `cmake --build build --target package` 打包。
- 專案若會被別人使用，**最好不要**產生這些檔案（否則會出現在別人專案的頂端），所以先判斷是否為最上層：

```cmake
if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  include(CPack)
endif()
```

- 使用 CPack 前建議先設定：`CPACK_PACKAGE_NAME`、`CPACK_PACKAGE_VERSION_MAJOR/MINOR/PATCH`、`CPACK_PACKAGE_INSTALL_DIRECTORY`、`CPACK_VERBATIM_VARIABLES`，以及 `CPACK_RESOURCE_*` 系列、`CPACK_GENERATOR`。

## 範例：加入 `packaging` 子目錄

`packaging/CMakeLists.txt`：

```cmake
set(CPACK_PACKAGE_NAME ${PROJECT_NAME})
set(CPACK_PACKAGE_VERSION_MAJOR ${PROJECT_VERSION_MAJOR})
set(CPACK_PACKAGE_VERSION_MINOR ${PROJECT_VERSION_MINOR})
set(CPACK_PACKAGE_VERSION_PATCH ${PROJECT_VERSION_PATCH})
set(CPACK_PACKAGE_INSTALL_DIRECTORY ${PROJECT_NAME})
set(CPACK_VERBATIM_VARIABLES YES)            # 避免特殊字元被 shell 誤處理

if(NOT CPACK_GENERATOR)
  set(CPACK_GENERATOR TGZ)                   # 沒指定就預設 TGZ
  message(STATUS "CPack: generator set to ${CPACK_GENERATOR}")
endif()
include(CPack)
```

最上層 `CMakeLists.txt`：

```cmake
cmake_minimum_required(VERSION 3.25)
project(Day21Example LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)       # 預設隱藏 symbols（見 Day 18）
set(CMAKE_VISIBILITY_INLINES_HIDDEN TRUE)

include(GNUInstallDirs)                       # 提供標準安裝路徑變數
add_subdirectory(src)
if(PROJECT_IS_TOP_LEVEL)                      # 只有作為最上層專案才打包
  add_subdirectory(packaging)
endif()
```

- 這次也要把 `Main` 打包進來，所以需要先安裝 `Main` target。

## 打包與驗證

```bash
cmake -S . -B build                          # 產生 build scripts
cmake --build build --target package         # 方法一：build 並打包
cpack --config build/CPackConfig.cmake -C Debug   # 方法二：直接用 cpack
tar xvf build/Day21Example-0.1.1-Linux.tar.gz -C ..   # 解壓縮驗證
```

- 結果會在 build 目錄看到 `Day21Example-0.1.1-Linux.tar.gz`，解壓後出現 `bin`、`include`、`lib`，代表打包成功。

## 關聯

- 安裝路徑與 export：[[CMake30天_Day20_安裝Project]]；symbol 可見性：[[CMake30天_Day18_LinkDependencies]]。
- 下一篇：把這份打包結果當外部套件來 link，見 [[CMake30天_Day23_讓別人Link我的Project]]。
