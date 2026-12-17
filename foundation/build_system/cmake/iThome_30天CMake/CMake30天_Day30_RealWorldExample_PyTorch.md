---
title: CMake30天 Day 30 Real-world example - PyTorch
source: https://ithelp.ithome.com.tw/articles/10331530
author: erichung0404
published: 2023-09-30
created: 2026-11-04
description: 以 PyTorch v2.0.1 為例，觀察大型專案如何組織最上層 CMakeLists.txt、cmake 模組資料夾、torch library 與各平台 build scripts。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - PyTorch
  - real-world-example
  - cross-compile
  - caffe2
  - ithome-ironman
---

# CMake30天 Day 30 Real-world example - PyTorch

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day29_WindowsInstaller]]

## 本日目標

最後一篇，用 PyTorch v2.0.1 欣賞大型 CMake 專案的設計，看它用了哪些前面介紹過的工具、有哪些沒涵蓋的部分（PyTorch 也支援 bazel，本篇只看 cmake）。

## 最上層 `CMakeLists.txt`

- 共 **1,228 行**，是個很大的 build script；最上層像是專案的**導覽**，放 developer 會接觸到的 options 與設定，各 library 與 executable 的實作放在各自路徑，符合 CMake 3.0 target-centric 風格（見 [[CMake30天_Day08_Target類型]]）。

重點項目：

| 項目 | 觀察 |
|---|---|
| `cmake_minimum_required(VERSION 3.18 FATAL_ERROR)` | 低於 3.18 直接停止並報錯 |
| `cmake_policy()` 系列 | 本系列沒介紹，主要為相容性考量（例如 CMP0010 針對 2.6 以前 variable reference 的行為） |
| `project(Torch CXX C)` | 支援 C 與 C++，並針對 Linux 用 `CMAKE_SYSTEM_NAME` 設 `LINUX` 變數 |
| C/C++ 標準 | `CMAKE_CXX_STANDARD 17`、`CMAKE_C_STANDARD 11`，以 `CACHE STRING` 設定，並偵測環境變數中是否已有 `-std=c++` 設定而警告（標準概念見 [[CMake30天_Day09_第一個CMake專案]]） |
| Linux ABI 檢查 | `include(cmake/CheckAbi.cmake)`，並加上 `-D_GLIBCXX_USE_CXX11_ABI=...`；ABI 為 0 時加 `-fabi-version=11` 以相容 gcc 7 與 9 |
| ccache | `USE_CCACHE` 開啟時用 `find_program(ccache)`，設定 C、CXX、CUDA 的 `COMPILER_LAUNCHER`（與 [[CMake30天_Day25_BuildPerformance二]] 相同做法） |
| 安裝 shared library | 只在 `BUILD_SHARED_LIBS` 時產生 targets cmake；原因是 static library 的 PRIVATE dependencies 會變成 interface libraries，若有未 export 的依賴，install export 會失敗 |
| 安裝內容 | `Caffe2Config.cmake` 以 `configure_file(... @ONLY)` 從 `.in` 產生，裝到 `share/cmake/Caffe2`（依 FHS，`share` 放共用資料），並用 `install(EXPORT Caffe2Targets ...)` 匯出 targets |
| Summary | `include(cmake/Summary.cmake)` 與 `caffe2_print_configuration_summary()`，最後印出目前設定供確認 |

- caffe2 的設定很多：caffe2 在 2018 年已被整合進 PyTorch 1.0，提供核心功能。
- 與你的慣例直接相關：PyTorch 的 `Config.cmake.in` → `Config.cmake` 與 `Targets.cmake` 安裝流程，就是 [[CMake30天_Day20_安裝Project]] 所講的 export 模式。

## `cmake/` 模組資料夾

- `*.cmake` 都是 CMake module（見 [[CMake30天_Day05_Functions與Modules]]）。
- `*Config.cmake.in`、`*ConfigVersion.cmake.in`：對應 Day 21 的 `configure_package_config_file()` 與 `write_basic_package_version_file()`，讓使用者能引入 PyTorch 的 targets（見 [[CMake30天_Day21_RelocatableProject]]）。
- `Dependencies.cmake`：依 developer 的設定 `include()` `External` 與 `Modules` 內對應的 module，檢查套件是否可用。
- 其他有特定平台與套件的模組（`iOS.cmake`、`Metal.cmake`、`ProtoBuf.cmake`、`VulkanCodegen.cmake`、`CheckAbi.cmake` 等）。

## torch library

- 不是由最上層引入，而是由 caffe2 的 build script 以 `add_subdirectory(../torch torch)` 引入，因為 torch 會用到 caffe2 的 libraries 與 headers，先 build caffe2 合理。
- 該 script 產生 `torch_python`、`nnapi_backend` 兩個 shared libraries。
- `torch_python` link：`python::python`、`pybind::pybind11`、`shm`、`fmt::fmt-header-only`、`ATEN_CPU_FILES_GEN_LIB`，以及依選項加入的 sanitizer targets（`USE_ASAN`、`USE_TSAN`）、cuda、mpi、nccl 等；`ucc` 是在後面單獨 link，作者覺得有點怪。
- source 包含 `GENERATED_THNN_CXX` 與 `GENERATED_CXX_PYTHON`（一批 `python_*_functions_*.cpp` 的產生檔）；`GENERATED_THNN_CXX_CUDA` 看起來已不再使用，作者不確定為何仍保留。

## 各平台 build scripts

- PyTorch 提供許多 build scripts 範例，含 `build_ios.sh`、`build_android.sh`，可 cross compile iOS 與 Android。
- iOS 的做法：傳 `-DCMAKE_TOOLCHAIN_FILE=.../iOS.cmake`；若機器有 ccache，改把 `CMAKE_C_COMPILER`、`CMAKE_CXX_COMPILER` 指向 ccache wrapper 下的 gcc、g++ 以加速。
- toolchain file 的概念見 [[CMake30天_Day28_CrossCompileWindowsBinaries]]。

## 完賽感言（重點）

- 作者想表達：CMake 只是 build tool（或 meta build system），免去手刻 build scripts 與呼叫 compiler，但開發者仍須理解每個步驟的意義。
- 遇到時間壓力的做法：每週假日花兩天先擬好下一週的稿。
- 日後希望回頭補好偷懶的幾天。

## 全系列回顧

回到索引：[[CMake30天_系列索引]]。
