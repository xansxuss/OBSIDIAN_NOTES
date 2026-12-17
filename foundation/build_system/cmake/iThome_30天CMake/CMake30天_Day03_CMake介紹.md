---
title: CMake30天 Day 03 CMake 介紹
source: https://ithelp.ithome.com.tw/articles/10314617
author: erichung0404
published: 2023-09-03
created: 2026-11-04
description: 說明 CMake 是管理各平台 build tool 的上層工具，並介紹 source/binary directory、generator 與 Configure、Build、Test、Package 各階段。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - generator
  - build-system
  - toolchain-file
  - ithome-ironman
---

# CMake30天 Day 03 CMake 介紹

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day02_環境設置與HelloWorld]]｜下一篇：[[CMake30天_Day04_Variables類型]]

## 核心觀念：CMake 是「build tool 的管理工具」

- 與其說 CMake 是 build tool，不如說它管理眾多 build tools。
- 複雜專案用 [[make_reference|Make]] 要寫 Makefile，換平台又要學另一套 build tool。
- 學會 CMake 後，不用手刻各平台 build script，而是讓 CMake 產生。

## 兩個必要路徑

用 `cmake --help` 可看到，CMake 需要下列兩個目錄才能產生 build system：

| 名稱 | 意義 | 常見位置 |
|---|---|---|
| source directory | 放 source code 的路徑 | `<project-root>/src` |
| build directory（又稱 binary directory） | 放 build 出來的產物 | `<project-root>/build` |

- 所謂 build system，是指包含 build 設定與所需各種檔案的環境。

## Generator

- `cmake --help` 底部的 Generators 區段，列出當前系統支援的所有 generator。
- 例：Unix Makefiles、Ninja、Ninja Multi-Config，以及各種 IDE 專案檔產生器（Eclipse CDT4、CodeBlocks 等）。
- 名稱前面標 `*` 的是預設值；Colab（GNU/Linux）預設為 Unix Makefiles。
- 可自行指定 generator，例如改用 Ninja 取代 GNU Make。
- Generator 會依指定產生對應的 build script（例如 Makefile），細節見 [[CMake30天_Day06_Generators]]。

## 為什麼 Linux 上看不到 Windows 的 build tool

- 正常情況 Linux 不會有其他平台的 build tool。
- 要跨平台就需要 **toolchain file**，Day 27 才會深入介紹，另見 [[cross_compile/_index|cross_compile]]。

## CMake 能做的事（各階段）

CMake 一手包辦：產生 build script、build、測試、安裝、打包。

- Configure：產生 build script
- Build：呼叫 build tool 實際編譯
- Test：由 CTest 負責
- Package：由 CPack 負責

每個階段都可獨立執行：

```bash
cmake -G <generator>        # Configure：依指定 generator 產生 build script
cmake --build <dir>         # Build：呼叫 build tool（如 make）搭配上面產生的 script 來編譯
```

- 補充（非原文）：實務上常寫成 `cmake -S <source-dir> -B <build-dir> -G <generator>`，一次指定兩個目錄與 generator。
- CTest、CPack 也可以換成其他工具，之後章節會再介紹。

## 小結

- CMake 的價值是用一份描述檔，產生各平台對應的 build script。
- 下一篇進入 CMake 語言本身：[[CMake30天_Day04_Variables類型]]。
