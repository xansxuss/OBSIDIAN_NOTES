---
title: CMake30天 Day 06 什麼是 Generators
source: https://ithelp.ithome.com.tw/articles/10315505
author: erichung0404
published: 2023-09-06
created: 2026-11-04
description: 說明 generator 如何產生各平台的 build script，並比較 single-config 與 multi-config generator 決定 build type 的時機與優缺點。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - generator
  - Ninja
  - build-type
  - multi-config
  - ithome-ironman
---

# CMake30天 Day 06 什麼是 Generators

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day05_Functions與Modules]]｜下一篇：[[CMake30天_Day07_如何Debug]]

## Generator 是什麼

每種 build tool 都有自己的 build script：

| Build tool | Build script |
|---|---|
| [[make_reference\|Make]] | Makefile（`*.make`） |
| Ninja | `*.ninja` |
| Visual Studio | `.vcxproj`（Day 28 介紹） |
| Xcode | `.xcodeproj`（本系列不介紹 Apple 系列的 cross compile） |

- build script 很難手寫，每個人寫法不同也難管理，所以建議用工具自動產生。Ninja 的設計目標就明確建議由其他程式產生 ninja files。
- **Generator** 是 CMake 內建的邏輯，依你指定的 generator 產生對應 build script。
- 嚴格說它不是「工具」而是一連串內建邏輯，但當成工具比較好理解（就像大家把 gcc 稱為 compiler）。

## Build Type

- 又稱 build config、build scheme，決定 build 過程是否要加額外操作，通常是增減 compiler flags、linker flags。
- 內建四種，由 cache variable `CMAKE_BUILD_TYPE` 控制：

| type | 特性（補充，依 GCC/Clang 的 CMake 預設 flags） |
|---|---|
| `Debug` | 不優化，帶 debug symbol（`-g`） |
| `Release` | 高度優化（`-O3 -DNDEBUG`），build 慢、執行快，無 symbol |
| `RelWithDebInfo` | 優化加 debug symbol（`-O2 -g -DNDEBUG`） |
| `MinSizeRel` | 以縮小檔案為優先（`-Os -DNDEBUG`） |

- CMake 會在使用 compiler、linker 時，依 build type 自動帶入基本 flags，也能另外加自己的（Day 8、Day 10 介紹）。
- 注意：single-config 與 multi-config 決定 build type 的**階段不同**。

## Single-Config Generator

- build type 在 **configure 階段**就要決定。
- 例：Unix Makefiles、Ninja。

```bash
cmake -G Ninja -DCMAKE_BUILD_TYPE:STRING=<build-type> <source-dir>   # configure 時決定 type
cmake --build .                                                      # build
```

### 缺點

- 開發流程常是 Debug 與 Release 來回切換。若共用同一個 build directory，每次切換都要清掉舊產物重 build。
- 清掉 build directory 也等於清掉 cache，大型專案 build 可能要 20 分鐘以上。

### 解法：每種 build type 用獨立的 build directory

```text
├─ build/
│  ├─ Release/
│  ├─ Debug/
└─ src/
   └─ CMakeLists.txt
```

```bash
# 進入 build/Debug 後
cmake -G Ninja -DCMAKE_BUILD_TYPE:STRING=Debug ../../src
cmake --build .

# 進入 build/Release 後
cmake -G Ninja -DCMAKE_BUILD_TYPE:STRING=Release ../../src
cmake --build .
```

## Multi-Config Generator

- build type 到 **build 階段**才決定。
- 用 cache variable `CMAKE_CONFIGURATION_TYPES` 一次指定多個 type：

```bash
cmake -G "Ninja Multi-Config" -DCMAKE_CONFIGURATION_TYPES="Debug;Release" <source-dir>
cmake --build . --config=<build-type>     # build 時才選 type
```

> [!bug] 原文疑似筆誤
> 原文寫成 `-DCMAKE_CONFIGURATION_TYPES "Debug;Release"`，少了 `=`，上面已修正。

- 效果與「分資料夾的 single-config」相同，但不必手動建資料夾、也不必 `cd`。
- configure 階段會為每個 type 產生 `build-<build-type>.ninja`；single-config 則是產在各 type 對應的資料夾。

### 其他 Multi-Config Generators

| Generator | 控制方式 | 介紹時機 |
|---|---|---|
| Xcode | build scheme | 本系列不介紹 |
| Visual Studio | current solution config | Day 27 |
| Ninja Multi-Config | 除 build option 外，還能用 `CMAKE_DEFAULT_BUILD_TYPE`，彈性較大 | Day 26 |

- 可用 `GENERATOR_IS_MULTI_CONFIG` 查詢是否為 multi-config（需 CMake 3.9 以上）。

## 遺珠問題

- build script 在 configure 階段就產生，但 multi-config 的 build type 要到 build 階段才知道，那 script 怎麼決定要加哪些 flags？
- 答案留待 Day 26（generator expression）。

## 與其他篇的關聯

- 先備觀念：[[CMake30天_Day03_CMake介紹]]（generator 列表）、[[CMake30天_Day04_Variables類型]]（cache variable）。
- 實際應用：[[CMake30天_Day09_第一個CMake專案]]（用 Unix Makefiles 分 Debug、Release 兩個 build directory）。
