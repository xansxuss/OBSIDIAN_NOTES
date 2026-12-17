---
title: CMake30天 Day 19 Install Basics
source: https://ithelp.ithome.com.tw/articles/10322661
author: erichung0404
published: 2023-09-19
created: 2026-11-04
description: 介紹安裝前該思考的問題、GNUInstallDirs 依 FHS 提供的標準安裝路徑變數，以及用 RPATH 相關 target properties 讓專案可 relocate。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - install
  - GNUInstallDirs
  - FHS
  - RPATH
  - relocatable
  - ithome-ironman
---

# CMake30天 Day 19 Install Basics

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day18_LinkDependencies]]｜下一篇：[[CMake30天_Day20_安裝Project]]

> [!note] 完整度
> 本篇是概念篇，沒有 sample code。原文擷取遺漏了「安裝前要思考的問題」第 5 點，以及部分 RPATH 屬性的說明，已標註。

## 安裝前要先想的問題

專案開發並測試完成、要給別人用，程式就會在**未知條件**下執行，寫安裝 script 前先想：

1. 目標使用者（TA）的平台是什麼？
2. 專案要用什麼形式打包，讓使用者安裝？
3. 檔案是否依賴目標系統上的外部套件？
4. 檔案是否要裝在特定路徑下才能執行？
5. （原文第 5 點擷取遺漏）

## GNUInstallDirs

- CMake 提供 `GNUInstallDirs` module，把 GNU Coding Standards 的 install 規則抽象化，也可參考 Filesystem Hierarchy Standard（FHS）。
- 會依 FHS 設定許多 cache variables，格式為 `CMAKE_INSTALL_<dir>`：

| 變數 | 預設路徑 | 用途 |
|---|---|---|
| `BINDIR` | `bin` | 一般執行檔 |
| `SBINDIR` | `sbin` | 系統管理用執行檔 |
| `LIBEXECDIR` | `libexec` | 給程式內部呼叫的執行檔 |
| `SYSCONFDIR` | `etc` | 系統設定檔 |
| `LOCALSTATEDIR` | `var` | 會變動的資料 |
| `LIBDIR` | `lib` | libraries（補充：給 `bin`、`sbin` 使用的 libraries） |
| `INCLUDEDIR` | `include` | headers |
| `OLDINCLUDEDIR` | `/usr/include` | 舊式 include 路徑 |
| `DATADIR` | `share` | 與架構無關的共用資料 |

搭配 `install(TARGETS)` 的 `DESTINATION`：

```cmake
include(GNUInstallDirs)                       # 載入後才有 CMAKE_INSTALL_* 變數
install(TARGETS Main SharedLib StaticLib)     # 沒指定 DESTINATION，依 target 類型自動裝到對應路徑
```

- `install(TARGETS)` 的詳細用法見 [[CMake30天_Day20_安裝Project]]。
- 補充（非原文）：Day 22 的打包範例就是用 `include(GNUInstallDirs)` 取得標準路徑，見 [[CMake30天_Day22_打包我的Project]]。

## RPATH

- RPATH（runtime path）是**寫死在 binary 中的多個路徑**，告訴 dynamic linker 執行時去哪裡找需要的 shared libraries。
- 查看：用 Day 17 提過的工具（見 [[CMake30天_Day17_什麼是Symbols]]）：

```bash
readelf -d <binary>      # 看 dynamic section，其中含 RPATH / RUNPATH
objdump -x <binary>      # 看完整 header 資訊
```

- build-time 與 install 之後的 RPATH 通常不同，可用 CMake target properties 控制：

| property | 作用 |
|---|---|
| `BUILD_RPATH` | 把指定路徑加入 binary 的 search path；通常給 module library 用，讓 `dlopen()` 找得到該 `.so` |
| `BUILD_RPATH_USE_ORIGIN` | 很重要：rpath 改成相對於 `$ORIGIN`（binary 所在位置），而非 build tree 的絕對路徑；因為相對於 `$ORIGIN`，專案才能 **relocate** 而不會壞掉 |
| `INSTALL_RPATH` | 安裝後使用的 RPATH（原文說明擷取遺漏） |
| `INSTALL_RPATH_USE_LINK_PATH` | 補充：把 link 時用到的路徑自動加進 install RPATH |

## 關聯

- relocatable 的完整做法：[[CMake30天_Day21_RelocatableProject]]。
- 下一篇開始實作 `install()`：[[CMake30天_Day20_安裝Project]]。
