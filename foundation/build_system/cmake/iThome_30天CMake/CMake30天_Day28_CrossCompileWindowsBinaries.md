---
title: CMake30天 Day 28 Cross Compile Windows Binaries
source: https://ithelp.ithome.com.tw/articles/10330178
author: erichung0404
published: 2023-09-28
created: 2026-11-04
description: 在 Linux 以 crosstool-NG 建出 MinGW-w64 toolchain，撰寫 CMake toolchain file 並 cross compile 出可在 Windows 執行的 Hello World。
categorization: foundation/build_system/cross_compile
tags:
  - CMake
  - cross-compile
  - toolchain-file
  - MinGW-w64
  - CMAKE_FIND_ROOT_PATH
  - ithome-ironman
---

# CMake30天 Day 28 Cross Compile Windows Binaries

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day27_CrossCompile行前準備]]｜下一篇：[[CMake30天_Day29_WindowsInstaller]]

## 本日目標

用 Day 27 裝好的 crosstool-NG，在 Linux 將 **MinGW-w64 toolchain** build 出來，並 cross compile 出 Windows 版可執行檔，解決 Day 2 提到的「Linux-built binary 無法給 Windows 使用」的問題（見 [[CMake30天_Day02_環境設置與HelloWorld]]）。

## Build Windows Toolchain

- 把 `x86_64-w64-mingw32` 這個 cross config 加入 crosstool-NG（設定步驟同 Day 27），再 `ct-ng build`，約需 1 小時以上。
- target tuple 命名規則 `<arch>[endian][-vendor]-<kernel>[-os]`，以 `x86_64-w64-mingw32` 拆解為 Arch `x86_64`、kernel `w64`、OS `mingw32`（依原文的拆法）。

## CMake Toolchain File

```cmake
# toolchain/x86_64-w64-mingw32.cmake
set(CMAKE_SYSTEM_NAME Windows)                       # 目標系統是 Windows，CMake 因此進入 cross compile 模式

set(CMAKE_C_COMPILER   /root/x-tools/x86_64-w64-mingw32/bin/x86_64-w64-mingw32-gcc)
set(CMAKE_CXX_COMPILER /root/x-tools/x86_64-w64-mingw32/bin/x86_64-w64-mingw32-g++)

set(CMAKE_FIND_ROOT_PATH /root/x-tools/x86_64-w64-mingw32)   # Toolchain Directory
set(CMAKE_SYSROOT /root/x-tools/x86_64-w64-mingw32/x86_64-w64-mingw32/sysroot)

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)         # 找 build host 的程式
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)          # 只在目標系統 root 找 library
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)          # 只在目標系統 root 找 headers
```

### 變數說明

| 變數 | 說明 |
|---|---|
| `CMAKE_FIND_ROOT_PATH` | 讓 `find_*()` 系列的搜尋路徑都加上這個 prefix，實際規則由下列 MODE 決定；只需設為 Toolchain Directory，CMake 會自動在底下找指定的 cross compiler |
| `CMAKE_FIND_ROOT_PATH_MODE_*` | 影響對應 `find_*()` 的搜尋路徑，有三種設定 |
| `NEVER` | 不搜尋 `CMAKE_FIND_ROOT_PATH` prefix 路徑 |
| `ONLY` | 僅搜尋有 prefix 的路徑 |
| `BOTH` | 先搜尋有 prefix 的路徑，再搜尋沒有 prefix 的路徑 |
| `..._MODE_PROGRAM` | 通常 `NEVER`：`find_program()` 是為了控制 cmake build 流程，所以找 build host 上的程式 |
| `..._MODE_LIBRARY`、`..._MODE_INCLUDE` | 通常 `ONLY`：cross build 時，要讓 cross compiler 找到**目標平台**的 libraries 與 headers |

- toolchain file 放在專案的 `toolchain/` 下。

## Hello World 與 Cross Compile

```cmake
cmake_minimum_required(VERSION 3.25)
project(ItHome2023 CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)     # 原文拼成 REQURIED，已修正
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(Main main.cpp)
```

指定 toolchain file 有兩種方式：

```bash
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=toolchain/x86_64-w64-mingw32.cmake   # cache variable
cmake -S . -B build --toolchain=toolchain/x86_64-w64-mingw32.cmake              # --toolchain 選項
cmake --build build
```

- 產出是 Windows 的 `.exe`，在 Linux 上確認無法執行；下載到 Windows 執行，就看到 `Hello World!`。

> [!bug] 原文疑似筆誤
> 原文 `CMAKE_CXX_STANDARD_REQURIED` 拼錯，會導致設定無效，筆記已更正為 `REQUIRED`。

## 與你的 cross compile 筆記的關聯

- 想看其他目標的 cross compile 流程，可對照 [[cross_compile/_index|cross_compile]]。

## 預告

- 下一篇把 Windows executable 用 Day 22 的方法打包成安裝檔：[[CMake30天_Day29_WindowsInstaller]]（打包基礎見 [[CMake30天_Day22_打包我的Project]]）。
