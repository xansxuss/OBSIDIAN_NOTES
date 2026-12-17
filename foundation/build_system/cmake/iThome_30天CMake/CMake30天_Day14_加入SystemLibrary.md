---
title: CMake30天 Day 14 加入 System library
source: https://ithelp.ithome.com.tw/articles/10318177
author: erichung0404
published: 2023-09-14
created: 2026-11-04
description: 以 fmt 為例，示範從原始碼 build 並安裝到系統後，分別用 find_package、FindPkgConfig 與 FetchContent 把它加入 CMake 專案。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - fmt
  - find_package
  - pkg-config
  - FetchContent
  - imported-target
  - ithome-ironman
---

# CMake30天 Day 14 加入 System library

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day13_更多Library]]｜下一篇：[[CMake30天_Day15_加入OpenSourceLibrary]]

## 本日目標

用 C++ 開源專案 `fmtlib/fmt` 示範「從系統上加入套件」；FetchContent 下載 Git 專案留到 Day 15。

## fmt Build from Source

```bash
git clone https://github.com/fmtlib/fmt
cd fmt
cmake -S . -B build -G "Unix Makefiles" -DCMAKE_BUILD_TYPE:STRING=Release
cmake --build build
cmake --install build          # 預設安裝到 /usr/local
```

安裝後 `/usr/local/` 底下有：

| 路徑 | 內容 |
|---|---|
| `lib/cmake/fmt` | fmt 提供的 CMake modules（給 `find_package()`） |
| `include/fmt/*.h` | 可供 link 時使用的 headers |
| `lib/` 內的 library 與 `.pc` | 給 pkg-config 使用 |

`fmt.pc` 內容（精簡）：

```text
prefix=/usr/local
exec_prefix=/usr/local
libdir=${exec_prefix}/lib
includedir=${prefix}/include
Name: fmt
Version: 10.1.1
Libs: -L${libdir} -lfmt
Cflags: -I${includedir}
```

## 專案架構

```text
cmake-example/
├─ CMakeLists.txt
└─ src/
   ├─ cmake/dependencies.cmake    # 外部套件集中在這裡處理
   ├─ CMakeLists.txt
   └─ main.cpp
```

- CMake 慣例：`cmake/` 放專案自己的 modules；外部套件建議集中在 `dependencies.cmake`。
- 作法回顧見 [[CMake30天_Day05_Functions與Modules]]（`CMAKE_MODULE_PATH` 與 `include()`）。

`main.cpp`（用到 fmt 的格式化）：

```cpp
#include <iostream>
#include <fmt/core.h>

int main() {
  std::cout << fmt::format("Test fmt {}", "specifier") << std::endl;  // fmt::format 回傳 std::string
  return 0;
}
```

## 方法一：`find_package()`

```cmake
# src/cmake/dependencies.cmake
find_package(fmt REQUIRED)
if (TARGET fmt::fmt-header-only)
  message(DEBUG "Found fmt::fmt-header-only")
else()
  message(FATAL_ERROR "Failed to find fmt::fmt-header-only")   # 沒有這個 target 就中止
endif()

# src/CMakeLists.txt
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_LIST_DIR}/cmake)
include(dependencies)
add_executable(MyApp main.cpp)
target_link_libraries(MyApp PRIVATE fmt::fmt-header-only)
```

## 方法二：FindPkgConfig

```cmake
include(FindPkgConfig)
pkg_check_modules(FMT REQUIRED IMPORTED_TARGET fmt)   # IMPORTED_TARGET 會建出 PkgConfig::FMT
# ...
target_link_libraries(MyApp PRIVATE PkgConfig::FMT)
```

- target 名稱由我們自己的 prefix 決定（`PkgConfig::<prefix>`）。

## 方法三：FetchContent（指向本機原始碼）

```cmake
include(FetchContent)
FetchContent_Declare(FMT SOURCE_DIR ${PROJECT_SOURCE_DIR}/../fmt)   # 指向剛下載的 fmt 專案
FetchContent_MakeAvailable(FMT)                                      # 內部用 add_subdirectory 加入
target_link_libraries(MyApp PRIVATE fmt::fmt-header-only)
```

- 該專案此時等同我們的 sub-project，可直接用它的 targets；結果與 `find_package()` 相同。

## 我要怎麼知道套件有哪些 targets？

- 除了 FindPkgConfig 的 target 名稱是自己取的，`find_package()` 與 FetchContent 拉進來的 target 常與套件名稱**不完全相同**（例如 `fmt::fmt`、`fmt::fmt-header-only`）。
- 做法一：先查官方文件，通常會寫怎麼 link。
- 做法二：到 build 目錄找 `<packageName>-config.cmake` 或 `<packageName>-targets.cmake`，例如 `fmt-targets.cmake` 內有一段 `foreach(_cmake_expected_target IN ITEMS fmt::fmt fmt::fmt-header-only)`，就能看出可用的 targets。

## 與你的 CMake 慣例的關聯

- 這裡安裝出的 `lib/cmake/fmt`（Config、Targets）與 `.pc`，就是你偏好「編譯模組時一併輸出」的那類檔案；安裝與 export 細節見 [[cmake_install]]。
- 下一篇：[[CMake30天_Day15_加入OpenSourceLibrary]]。
