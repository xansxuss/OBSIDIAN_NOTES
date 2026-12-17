---
title: FindCUDADriver.cmake 獨立模組的優缺點分析
source: 
author: 
published: 
created: 2026-10-28
description: 分析自訂 FindCUDADriver.cmake 以避開 libcuda stub 被寫進 RPATH 的設計取捨、缺點與改進方向。
categorization: foundation/build_system/cmake
tags:
  - cmake
  - CUDA-Driver
  - find-module
  - RPATH
  - libcuda-stub
  - Jetson
  - build-system
---

# FindCUDADriver.cmake 獨立模組的優缺點分析

## 一、模組在做什麼

核心設計：**stub 只以 `-L<dir> -lcuda` 旗標形式連結，CMake 不會把它當成「函式庫路徑」寫進 RPATH。**

| 區塊 | 功能 | 設計意圖 |
|---|---|---|
| `_cuda_hints` | 彙整 `CUDA_DRIVER_ROOT`、`CUDA_HOME` 等 cmake／環境變數 | 多種方式指定路徑 |
| `find_path` | 找 `cuda.h` | 只要標頭，不依賴 `nvcc` |
| `find_library`（真驅動） | 只在系統目錄找 `libcuda.so.1` | 避開 toolkit 底下的 stub |
| `find_library`（stub） | 在 toolkit 的 `stubs/` 找 | 沒裝驅動時的退路（CI、Docker build） |
| 選擇邏輯 | 優先真驅動，其次 stub，設定 `CUDADriver_IS_STUB` | 讓下游判斷目前狀態 |
| 匯入目標 | 建立 `CUDADriver::CUDADriver` | stub 用旗標、真驅動用完整路徑 |

### 為什麼不直接用 `CUDA::cuda_driver`
- toolkit 的 `lib64/stubs/libcuda.so` 只有符號、沒有實作，僅供連結。
- `CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE` 時，stub 目錄可能進入執行檔 RPATH，執行時有機會載入 stub 而非真驅動，導致 `cuInit` 等呼叫失敗。
- 相關背景：[[lib_reference]]、[[cmake_reference]]、[[cmake_install_目的地錯位]]

## 二、優點

1. **避開 stub 被載入的風險**：連結後 `NEEDED` 為 `libcuda.so.1`，執行時交給 `ldconfig` 解析。
   - 風險是否實際發生，取決於 stub 目錄內是否有名為 `libcuda.so.1` 的檔案（多數只有 `libcuda.so`）；有人為了讓程式在 build 階段能跑而手動建立符號連結時會中招。這是低成本的保險。
2. **不依賴 CUDA 語言或 `CUDAToolkit`**：純 C/C++ 專案不需要 `enable_language(CUDA)` 或 `nvcc`；相容 CMake 3.16（`FindCUDAToolkit` 需 3.17 以上）。
3. **優先連結真驅動**：build tree 內的執行檔不需設定 `LD_LIBRARY_PATH`；找不到時退回 stub，build 階段不會失敗。
4. **平台路徑涵蓋較廣**：x86_64、aarch64（Jetson、SBSA）、`/usr/lib64`（RHEL 系）、`/usr/lib/wsl/lib`（WSL2）。
5. **可診斷**：`CUDADriver_IS_STUB` 為 TRUE 時，可在 CMake 內跳過需要真驅動的 `add_test`。目標標記 `GLOBAL`，子目錄都能用。
6. **集中管理**：全專案統一使用 `CUDADriver::CUDADriver`，換策略只改一個檔。

## 三、缺點與潛在問題

1. **需要自行維護**：寫死 `/usr/local/cuda-12.6`、`cuda-12.8`，toolkit 升級就得改；可只依賴 `/usr/local/cuda` 符號連結與使用者提示。
2. **漏掉 Jetson 的真驅動位置**：L4T 的 `libcuda.so` 常在 `/usr/lib/aarch64-linux-gnu/tegra/` 一類子目錄，導致 Jetson 上幾乎恆走 stub 分支，`IS_STUB` 失去意義（實際路徑依 JetPack 版本，以 `ldconfig -p | grep libcuda` 確認）。相關：[[NVIDIA_Jetson_reference]]、[[jetson_jp5_cross_compile_notes]]
3. **`FORCE` 覆寫使用者設定**：`-DCUDADriver_LIBRARY=...` 每次 configure 都被蓋掉，違反 Find 模組慣例。
4. **搜尋順序與註解不完全一致**：`find_path` 實際順序為 `<Package>_ROOT` → `CMAKE_PREFIX_PATH` 等 cache 變數 → 環境變數 → `HINTS` → 系統路徑 → `PATHS`，`CMAKE_PREFIX_PATH` 可能先於 `CUDA_HOME`。
5. **沒有版本檢查**：無 `CUDADriver_VERSION`，無法 `find_package(CUDADriver 12.0)`；標頭（toolkit）比驅動新時，新 API 執行時可能回傳 `CUDA_ERROR_NOT_FOUND`，配置階段看不出來。
6. **交叉編譯風險**：`PATHS` 是主機絕對路徑，若 `CMAKE_FIND_ROOT_PATH_MODE_LIBRARY` 不是 `ONLY`，可能找到主機的 x86_64 `libcuda`。
7. **只支援 Linux**：Windows 需找 `nvcuda.lib`（toolkit 的 `lib/x64`）。
8. **匯出（install/export）會帶出建置機路徑**：stub 分支的 `-L<建置機路徑>` 會寫進匯出目標，下游可能因路徑不存在而失敗；下游需自備此 Find 模組，或在 `Config.cmake` 用 `find_dependency` 重找。
9. **`unset(... CACHE)` 手法不標準**：好處是換 toolkit 或裝驅動後免清 cache；壞處是使用者無法以 `-D` 干預、ccmake 看不到。`IS_STUB` 是一般變數，子目錄呼叫時上層看不到。

## 四、與其他做法比較

| 做法 | 優點 | 缺點 |
|---|---|---|
| 自訂 `FindCUDADriver.cmake` | 避開 stub 的 RPATH 問題、不需 nvcc、控制力最高 | 需自行維護路徑與版本 |
| `find_package(CUDAToolkit)` + `CUDA::cuda_driver` | 官方維護、跨平台 | 需 CMake ≥ 3.17；以 stub 完整路徑連結，有 RPATH 疑慮 |
| 直接 `find_library(cuda)` | 最簡單 | 容易誤抓 stub；無目標與診斷資訊 |
| 執行時 `dlopen("libcuda.so.1")` | 完全不連結 libcuda，沒裝驅動也能優雅降級 | 需自行載入每個 API 符號（FFmpeg 的 nv-codec-headers 即此做法） |

延伸閱讀：[[ffmpeg_nvidia硬體解碼器系列]]、[[NvDecoder類別解析]]、[[cuda_reference]]

## 五、建議的改進

### 1. 補上 Jetson 與 multiarch 路徑
```cmake
find_library(_CUDADriver_REAL
    NAMES libcuda.so.1 cuda
    PATHS
        /usr/lib/x86_64-linux-gnu
        /usr/lib/aarch64-linux-gnu
        /usr/lib/aarch64-linux-gnu/tegra   # Jetson（依 JetPack 版本確認）
        /usr/lib64 /usr/lib /usr/lib/wsl/lib)
```
- 用途：讓 Jetson 能找到真驅動，`CUDADriver_IS_STUB` 才有意義。

### 2. 尊重使用者手動指定
```cmake
# 使用者已指定就直接用，不再搜尋
if(NOT CUDADriver_LIBRARY)
    # ...原本的搜尋與 set(... CACHE ...) 但不使用 FORCE
endif()
```
- 取捨：拿掉 `FORCE` 後，換 toolkit 需清 cache，這是 Find 模組的標準行為。

### 3. 解析 `cuda.h` 取得版本
```cmake
if(CUDADriver_INCLUDE_DIR AND EXISTS "${CUDADriver_INCLUDE_DIR}/cuda.h")
    # 讀出形如 "#define CUDA_VERSION 12060" 的那一行
    file(STRINGS "${CUDADriver_INCLUDE_DIR}/cuda.h" _ver_line
         REGEX "^#define CUDA_VERSION [0-9]+")
    string(REGEX MATCH "[0-9]+" _ver "${_ver_line}")
    math(EXPR _major "${_ver} / 1000")          # 12060 -> 12
    math(EXPR _minor "(${_ver} % 1000) / 10")   # 12060 -> 6
    set(CUDADriver_VERSION "${_major}.${_minor}")
endif()

find_package_handle_standard_args(CUDADriver
    REQUIRED_VARS CUDADriver_INCLUDE_DIR CUDADriver_LIBRARY
    VERSION_VAR CUDADriver_VERSION)
```
- 用途：支援 `find_package(CUDADriver 12.0)` 的最低版本要求。

### 4. 交叉編譯保護
- 在 toolchain file 設定 `CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY`，避免誤抓主機的庫。相關：[[cross_compile_opencv]]、[[cmake_判斷平台]]

## 六、結論

- **適合獨立成模組**：純 C/C++ 專案、不想引入 CUDA 語言、CI／[[Docker]] 內無驅動也要能 build、很在意執行時不載到 stub。
- **不建議**：專案已使用 `enable_language(CUDA)`（直接用 `CUDA::cuda_driver` 較省事），或需要 Windows 支援。
- **個人情境（dGPU + Jetson 解碼 pipeline）**：優先補 **Jetson tegra 路徑** 與 **版本檢查**；若要把模組發布給他人，再處理匯出時的路徑問題。
