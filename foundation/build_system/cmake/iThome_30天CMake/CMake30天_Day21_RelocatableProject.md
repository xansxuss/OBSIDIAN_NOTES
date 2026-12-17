---
title: CMake30天 Day 21 Relocatable project
source: https://ithelp.ithome.com.tw/articles/10324549
author: erichung0404
published: 2023-09-21
created: 2026-11-04
description: 以範例專案實際執行安裝，示範 FILE_SET 安裝 headers、SOVERSION 與用 cmake --install 搭配 prefix 安裝，並產生可 relocate 的 package config。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - install
  - relocatable
  - FILE_SET
  - package-config
  - ithome-ironman
---

# CMake30天 Day 21 Relocatable project

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day20_安裝Project]]｜下一篇：[[CMake30天_Day22_打包我的Project]]

> [!note] 完整度
> 本篇為實作篇，可取得的原文片段只含前半段 CMakeLists 與安裝指令，後半（完整 install 與 config 的腳本）以 Colab 為準，筆記僅記錄可確認的部分。

## 本日目標

了解安裝需要的基本概念和指令後（見 [[CMake30天_Day20_安裝Project]]），今天實際安裝看看。

## 專案設定

最上層 `CMakeLists.txt`：

```cmake
cmake_minimum_required(VERSION 3.25)
project(Day21Sample CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_subdirectory(src)
```

`src/lib/CMakeLists.txt`：

```cmake
set(CMAKE_CXX_VISIBILITY_PRESET hidden)         # 預設隱藏 symbols（見 Day 18）
set(CMAKE_VISIBILITY_INLINES_HIDDEN TRUE)

add_library(StaticLib STATIC static_lib.cpp)
add_library(SharedLib SHARED shared_lib.cpp)

set_target_properties(SharedLib PROPERTIES
  VERSION 1.0.0                                  # 版本與 soname（見 Day 16）
  SOVERSION 1
)

target_sources(StaticLib PRIVATE
  FILE_SET HEADERS                               # 以 FILE_SET 管理要安裝的 headers
  FILES ${PROJECT_SOURCE_DIR}/src/include/static_lib.h
  BASE_DIRS ${PROJECT_SOURCE_DIR}/src/include    # 安裝時以此為基準保留相對路徑
)
```

- 用 `FILE_SET HEADERS` 讓 headers 跟著 target 一起安裝，是 Day 20 建議的 headers 安裝方式。

## 安裝

Configure、build 之後，用 `--prefix` 指定 install directory 安裝 targets 與 libraries：

```bash
cmake --install build --prefix <安裝目錄>
```

- 原文範例的 prefix 值為 `include`，疑似是示範用名稱，實際可換成你要的安裝根目錄。
- 範例腳本會用 `write_basic_package_version_file()` 產生 `Day21SampleConfigVersion.cmake`，並用 `configure_package_config_file()` 產生 `Day21SampleConfig.cmake`，使安裝後的專案可被 relocate、可被 `find_package()` 找到（細節見 [[CMake30天_Day20_安裝Project]]）。

## 關聯

- 這份產出就是下一篇打包的基礎：[[CMake30天_Day22_打包我的Project]]。
- 你的 CMake 慣例要求輸出 `Config.cmake`、`ConfigVersion.cmake`、`Targets.cmake` 與 pkg-config，這篇的示範可作為參考，並對照 [[cmake_install]]。
