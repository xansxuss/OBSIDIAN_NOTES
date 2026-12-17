---
title: CMake30天 Day 20 安裝 Project
source: https://ithelp.ithome.com.tw/articles/10323547
author: erichung0404
published: 2023-09-20
created: 2026-11-04
description: 介紹 install(TARGETS)、install(EXPORT) 與 CMakePackageConfigHelpers 產生 Config 與 ConfigVersion 檔，讓專案可被 find_package 引用並可 relocate。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - install
  - install-export
  - package-config
  - GNUInstallDirs
  - relocatable
  - ithome-ironman
---

# CMake30天 Day 20 安裝 Project

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day19_InstallBasics]]｜下一篇：[[CMake30天_Day21_RelocatableProject]]

> [!tip] 與你的 CMake 配置慣例直接相關
> 你的慣例要求編譯模組時一併產出 `Config.cmake`、`ConfigVersion.cmake`、`Targets.cmake` 與 pkg-config。本篇的 `install(EXPORT)` 加 `CMakePackageConfigHelpers` 正是產生前三者的標準做法，可與 [[cmake_install]]、[[cmake_reference]] 對照。

## install() 指令家族

本系列只介紹 `install(TARGETS)` 與 `install(EXPORT)`，其餘先簡述：

| 指令 | 用途 |
|---|---|
| `install(IMPORTED_RUNTIME_ARTIFACTS)` | 安裝 build-time 用到的**外部** shared library；注意 `find_package()` 找到的 imported target 有時是 `UNKNOWN` type，就無法用它安裝 |
| `install({FILES \| PROGRAMS})` | 安裝一般檔案與 binaries；一般檔案指非 headers，headers 建議用 `target_sources(FILE_SET)` |
| `install(DIRECTORY)` | 保留原專案架構安裝，headers 散落各資料夾時比 FILE_SET 方便 |
| `install(SCRIPT)` | 安裝時**執行**指定 script，而非真的安裝 |
| `install(CODE)` | 安裝時執行的 CMake 指令 |
| `install(RUNTIME_DEPENDENCY_SET)` | 搭配上面兩個指令，把 targets 的 runtime dependencies 一併安裝 |

## `install(TARGETS)`

依 FHS 規則把 targets 安裝到對應資料夾。

```cmake
install(TARGETS targets... [EXPORT <export-name>]
        [RUNTIME_DEPENDENCIES args...|RUNTIME_DEPENDENCY_SET <set-name>]
        [[ARCHIVE|LIBRARY|RUNTIME|OBJECTS|FRAMEWORK|BUNDLE|
          PRIVATE_HEADER|PUBLIC_HEADER|RESOURCE|FILE_SET <set-name>|CXX_MODULES_BMI]
         [DESTINATION <dir>] [PERMISSIONS permissions...]
         [CONFIGURATIONS [Debug|Release|...]] [COMPONENT <component>]
         [NAMELINK_COMPONENT <component>] [OPTIONAL] [EXCLUDE_FROM_ALL]
         [NAMELINK_ONLY|NAMELINK_SKIP]
        ] [...]
        [INCLUDES DESTINATION [<dir> ...]])
```

| 選項 | 說明 |
|---|---|
| `TARGETS` | 可指定多個，CMake 依 target type 自動裝到對應路徑（executable→bin、library→lib） |
| `EXPORT` | 搭配 `install(EXPORT)` |
| `RUNTIME_DEPENDENCIES` | 安裝 target 時一併安裝指定的 dependencies |
| `RUNTIME_DEPENDENCY_SET` | 只先設定 set 名稱，等 `install(RUNTIME_DEPENDENCY_SET)` 才安裝 |
| `DESTINATION` | 沒給就用 `GNUInstallDirs` 依 target type 決定；建議以其為主，例如 headers 裝到 `${CMAKE_INSTALL_INCLUDEDIR}/<project-name>` 而非 lib 底下 |
| `PERMISSIONS` | 基於 Unix permissions，如 `OWNER_READ`、`GROUP_EXECUTE`、`WORLD_READ`、`SETUID`、`SETGID`；Windows（ACL）會忽略部分權限（Day 28 再談） |
| `CONFIGURATIONS` | 可指定多個 build types |
| `COMPONENT` | 將 targets 歸入 component，可用 `cmake -DCOMPONENT=<component>` 單獨安裝 |
| `NAMELINK_*` | namelink 是指向 soname 的 symlink（soname 見 [[CMake30天_Day16_管理Library版本]]），可歸入 component 單獨安裝或跳過 |
| `INCLUDES DESTINATION` | 把路徑加到 target 的 `INTERFACE_INCLUDE_DIRECTORIES`，讓 import 它的 target 找得到 headers |

## `install(EXPORT)`

產生讓別人 import 我們 targets 的 cmake file，預設為 `<export-name>.cmake`。

```cmake
install(EXPORT <export-name> DESTINATION <dir>
        [NAMESPACE <namespace>] [FILE <name>.cmake]
        [PERMISSIONS permissions...] [CONFIGURATIONS [Debug|Release|...]]
        [CXX_MODULES_DIRECTORY <directory>] [EXPORT_LINK_INTERFACE_LIBRARIES]
        [COMPONENT <component>] [EXCLUDE_FROM_ALL])
```

| 選項 | 說明 |
|---|---|
| `EXPORT` | 搭配 `install(TARGETS <t> EXPORT <export-name>)` |
| `DESTINATION` | export targets 安裝的路徑 |
| `NAMESPACE` | 很重要。像 fmt 的 `fmt::fmt-header-only`，前面的 `fmt::` 就是 namespace；可避免與別人的 target 撞名，通常用 `<project-name>::` |
| `FILE` | 指定檔名，須有 `.cmake` 副檔名，預設 `<export-name>.cmake` |
| `CONFIGURATIONS`、`COMPONENT` | 僅安裝符合條件的 build types、component |

## Package Config File

要讓使用者能用 `find_package()` 引入我們的專案（引入方式見 [[CMake30天_Day13_更多Library]]），版本也很重要。使用 `CMakePackageConfigHelpers` module 的兩個 function。

### `write_basic_package_version_file()`

產生 `<export-name>ConfigVersion.cmake`，標示目前 library 版本：

```cmake
write_basic_package_version_file(<filename>
  [VERSION <major.minor.patch>]
  COMPATIBILITY <AnyNewerVersion|SameMajorVersion|SameMinorVersion|ExactVersion>
  [ARCH_INDEPENDENT])
```

- `ARCH_INDEPENDENT`：給 header-only library 用，不檢查目的地的指令集架構是否相同。

### `configure_package_config_file()`

產生 `<package-name>Config.cmake`：

```cmake
configure_package_config_file(<input> <output>
  INSTALL_DESTINATION <path>
  [PATH_VARS <var1> <var2> ... <varN>]
  [NO_SET_AND_CHECK_MACRO] [NO_CHECK_REQUIRED_COMPONENTS_MACRO]
  [INSTALL_PREFIX <path>])
```

- 只靠它產生的 config 檔，會在 **build-time** 就決定所有安裝路徑；但 Windows、Apple 平台的安裝是在 **install stage** 才進行，這會綁死使用者的安裝路徑。
- 要讓專案可 relocate（裝在任意路徑）：先自己寫 `<package-name>Config.cmake.in`
  - 檔案開頭必須包含 `@PACKAGE_INIT@`
  - 內容路徑都用 `@PACKAGE_<path-var>@`；這些變數會被轉成相對於安裝路徑的字串

| 參數 | 說明 |
|---|---|
| `INSTALL_DESTINATION` | 安裝目的地，相對路徑是相對於 `INSTALL_PREFIX` |
| `PATH_VARS` | 建出 `PACKAGE_<path-var>` 系列變數，讓 `.in` 檔裡的路徑在 install-time 被解析成真實路徑 |
| `INSTALL_PREFIX` | 安裝時的 base directory |

## 下一步

- 實際操作與 relocatable 做法：[[CMake30天_Day21_RelocatableProject]]；打包見 [[CMake30天_Day22_打包我的Project]]。
