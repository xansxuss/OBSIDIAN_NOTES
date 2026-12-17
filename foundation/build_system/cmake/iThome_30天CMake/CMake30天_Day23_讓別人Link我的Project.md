---
title: CMake30天 Day 23 讓別人 Link 我的 Project
source: https://ithelp.ithome.com.tw/articles/10326130
author: erichung0404
published: 2023-09-23
created: 2026-11-04
description: 另寫一個只有執行檔的專案，分別用 FetchContent 與 find_package 引入前幾天打包的專案，驗證 namespace alias 與 package config 可被實際使用。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - FetchContent
  - find_package
  - namespace
  - alias-target
  - ithome-ironman
---

# CMake30天 Day 23 讓別人 Link 我的 Project

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day22_打包我的Project]]｜下一篇：[[CMake30天_Day24_BuildPerformance一]]

## 本日目標

延續 Day 21 的範例，但與 Day 22 打包不同，這次另寫一個**只有執行檔**的專案，使用範例提供的 headers 與 libraries，驗證前幾天寫的 Project 是否真的能被使用。

## 先加上 Namespace（alias target）

```cmake
add_library(Day21Example::SharedLib ALIAS SharedLib)
add_library(Day21Example::StaticLib ALIAS StaticLib)
```

- 用 `::` 風格的 alias，讓 target 名稱與外部套件一致、避免撞名；與 `install(EXPORT NAMESPACE)` 的概念相同（見 [[CMake30天_Day20_安裝Project]]）。
- 原文範例中 alias 前綴（`Day21Example::`）與 link 時寫的 `Day21Sample::` 並不一致，實作時需讓兩者與 project 名稱對應。

## 專案架構

最上層 `CMakeLists.txt` 把外部套件集中在 `src/cmake/dependencies.cmake`：

```cmake
cmake_minimum_required(VERSION 3.25)
project(Day23Sample CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/src/cmake)
include(dependencies)           # 在此引入外部專案
add_subdirectory(src)
```

```cmake
# src/CMakeLists.txt
add_executable(Day23Sample_Main main.cpp)
target_link_libraries(Day23Sample_Main PRIVATE
  Day21Sample::SharedLib
  Day21Sample::StaticLib
)
```

```cpp
// src/main.cpp：直接使用前幾天專案提供的 headers 與函式
#include <shared_lib.h>
#include <static_lib.h>

int main() {
  print_shared_lib();
  print_static_lib();
  return 0;
}
```

## 方法一：FetchContent

```cmake
# src/cmake/dependencies.cmake
include(FetchContent)
set(FETCHCONTENT_QUIET OFF)
FetchContent_Declare(Day21Sample
  GIT_REPOSITORY https://github.com/erichung0404/cmake-example.git
  GIT_TAG        day22-packaging           # 指定 tag
  GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(Day21Sample)
```

- FetchContent 會**直接把該專案的 build tree 拉進來**，不需要先安裝就能用它的 library targets。
- 成功引入前幾天自己寫的 libraries（參考 [[CMake30天_Day15_加入OpenSourceLibrary]]）。

## 方法二：find_package()

- FetchContent 是引入 build tree；改成引入「已安裝的套件」：

```cmake
# src/cmake/dependencies.cmake
find_package(Day21Example REQUIRED)
```

- 步驟：下載 Day 22 打包好的套件，解壓縮到 `/usr/local/opt`：

```bash
tar xvf <package>.tar.gz -C /usr/local/opt
```

- 重新 configure 後，成功引入安裝的套件。
- 補充（非原文）：若套件裝在非標準路徑，`find_package()` 需靠 `CMAKE_PREFIX_PATH` 或 `<Pkg>_DIR` 指向其 `lib/cmake/<Pkg>`，這也是 relocatable config 的價值所在（見 [[CMake30天_Day21_RelocatableProject]]）。

## 小結

- 單平台的建置到此告一段落，接著進入 build 效能優化：[[CMake30天_Day24_BuildPerformance一]]。
