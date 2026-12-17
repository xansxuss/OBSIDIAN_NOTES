---
title: CMake30天 Day 12 寫出我的第一個 Library
source: https://ithelp.ithome.com.tw/articles/10317355
author: erichung0404
published: 2023-09-12
created: 2026-11-04
description: 實作 Link Seams 的專案架構與各層 CMakeLists.txt，並用 nm 驗證 undefined symbol 由最終 executable 提供，再用 INTERFACE_LINK_LIBRARIES_DIRECT 簡化。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - link-seams
  - library
  - nm
  - INTERFACE_LINK_LIBRARIES_DIRECT
  - ithome-ironman
---

# CMake30天 Day 12 寫出我的第一個 Library

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day11_Library類型]]｜下一篇：[[CMake30天_Day13_更多Library]]

## 專案架構

```text
cmake-example/
├─ src/
│  ├─ lib/{seam, middle}/      # SeamImpl、SeamIface、Middle
│  ├─ include/seam/seam_iface.h
│  ├─ bin/                     # Exe1
│  ├─ mock/{middle, seam}/     # MiddleStub、SeamStub
│  ├─ test/                    # TestExe1
│  └─ CMakeLists.txt
```

Link dependency 目標：`Exe1 → Middle → SeamIface`，實作 `SeamImpl` 由 `Exe1` 提供；測試版 `TestExe1 → Middle`，實作換成 `SeamStub`。概念見 [[CMake30天_Day11_Library類型]]。

## 各層 CMakeLists.txt 在做什麼

### 最上層（`src/CMakeLists.txt`）

- 設定 project-wide 變數（`project()`、C++ 標準三件組，見 [[CMake30天_Day09_第一個CMake專案]]），再 `add_subdirectory` 加入 `bin`、`lib`、`mock`、`test`。

### `lib/seam`

```cmake
add_library(SeamImpl OBJECT seam_impl.cpp)       # 實作：object library
add_library(SeamIface INTERFACE)                 # 介面：不產生檔案，只是抽象

target_include_directories(SeamIface INTERFACE
    ${PROJECT_SOURCE_DIR}/include                # 把 include 路徑傳給 consuming targets
)
target_link_libraries(SeamImpl PRIVATE SeamIface)
```

### `lib/middle`

```cmake
add_library(Middle STATIC middle.cpp)
target_link_libraries(Middle PRIVATE SeamIface)  # 只 link 介面，不含實作
```

### `bin`

```cmake
add_executable(Exe1 exe1.cpp)
target_link_libraries(Exe1 PRIVATE Middle SeamImpl)   # 實作由 executable 提供
```

### `mock` 與 `test`

```cmake
add_library(MiddleStub STATIC middle_stub.cpp)
target_link_libraries(MiddleStub PRIVATE SeamIface)

add_library(SeamStub OBJECT seam_stub.cpp)
target_link_libraries(SeamStub PRIVATE SeamIface)

add_executable(TestExe1 test_exe1.cpp)
target_link_libraries(TestExe1 PRIVATE Middle SeamStub)  # 實作換成 stub
```

## 用 `nm` 驗證

- `libMiddle.a` 中，`print_seam()` 的 symbol 標記為 **U**（undefined / unresolved），這是正確的，因為實作由最後的 executable 提供。
- `Exe1` 中同一個 symbol 變成 **T**（defined），代表 `SeamImpl` 已被連進來。
- 補充：C++ 的 symbol 會被 name mangling（例如 `__Z10print_seamv`），可用 `nm -C` 解碼。

## 簡化：`INTERFACE_LINK_LIBRARIES_DIRECT`

為避免每個 executable 都要重寫 `target_link_libraries(... SeamImpl)`：

```cmake
# src/lib/middle/CMakeLists.txt
set_target_properties(Middle PROPERTIES
    INTERFACE_LINK_LIBRARIES_DIRECT SeamImpl     # link Middle 的 target 會直接連到 SeamImpl
)

# src/mock/middle/CMakeLists.txt
set_target_properties(MiddleStub PROPERTIES
    INTERFACE_LINK_LIBRARIES_DIRECT SeamStub
)
```

- 之後再用 `nm` 檢查，結果與手動 link 相同。

## 關聯

- 後續會延續此範例加入更多 libraries：[[CMake30天_Day13_更多Library]]。
- Day 15 會用 Link Seams 把外部套件的使用 mock 掉：[[CMake30天_Day15_加入OpenSourceLibrary]]。
