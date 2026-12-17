---
title: CMake30天 Day 25 你需要再快一點！Build Performance (二)
source: https://ithelp.ithome.com.tw/articles/10327773
author: erichung0404
published: 2023-09-25
created: 2026-11-04
description: 用自動產生大量 headers 與 sources 的 Python 腳本，實測 Unity Build、Precompiled Headers、ccache 與平行化各自能加速多少 build 時間。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - build-performance
  - ccache
  - unity-build
  - benchmark
  - ithome-ironman
---

# CMake30天 Day 25 你需要再快一點！Build Performance (二)

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day24_BuildPerformance一]]｜下一篇：[[CMake30天_Day26_Ninja]]

## 實驗設計

- 用 `generate-sources.py` 自動產生測試專案：

```bash
./generate-sources.py <n> <nfunc> <nexec>
# n     ：header 與對應 source 的數量
# nfunc ：每個 header 內的函式數量
# nexec ：產生 nexec + 1 個 executables
```

腳本邏輯：

- `generate_headers`：產生 `header{id}.h`，內含 `void foo{id}_{i}();` 宣告。
- `generate_sources`：產生對應 `.cpp`，函式內容為空實作。
- `generate_binary`：產生 `main_{id}.cpp`，include 所有 headers 並各呼叫一個函式。
- 實驗配置：**50 個 headers 與 sources、每個 header 10 個 functions、6 個 executables**，用 `time cmake --build build` 計時（`./generate-sources.py 50 10 5`）。
- 實測環境是 Colab，僅 2 核。

## 實測結果

### Unity Build

只需在 configure 時加上 cache variable `CMAKE_UNITY_BUILD`：

| | real | user | system |
|---|---|---|---|
| 無 unity build | 9.456s | 5.954s | 3.267s |
| 有 unity build | 2.216s | 1.476s | 0.655s |

- 單單加一個 cache variable，總時間快了 **76.5%**。

### Precompiled Headers

```cmake
file(GLOB _headers ${CMAKE_SOURCE_DIR}/src/include/*.h)
target_precompile_headers(Main PRIVATE ${_headers})    # 產生 cmake_pch.hxx 等檔案
```

| | real |
|---|---|
| 無 pch | 8.644s |
| 有 pch（第一次） | 9.581s |

- 第一次多了產生 pch 的時間，反而更慢。
- 第二次（pch 已存在）差異也不明顯：0.252s 對 0.262s。作者不確定是否專案設計不適合，結論是此例看不出效果。

### ccache

```bash
apt install ccache
ccache -sv                 # 查看 cache 狀態
ccache -z                  # 重置統計
```

```cmake
find_program(CCACHE_EXECUTABLE ccache)
if(CCACHE_EXECUTABLE)
  set(CMAKE_CXX_COMPILER_LAUNCHER ${CCACHE_EXECUTABLE})   # 讓編譯器經由 ccache 啟動
endif()
```

| | real |
|---|---|
| 無 ccache | 8.644s |
| 有 ccache（第一次，全部 miss） | 11.964s |
| 有 ccache（第二次，cache 命中） | 2.504s |

- 第一次因為還沒有 cache（miss 612 次、產生 612 個 cache files），反而更慢。
- 第二次快了約 **71%**；重置統計後 hit rate 為 100%。
- 注意：未重置統計時 hit rate 會被第一次的 miss 拉低成 50%，要先 `ccache -z` 才準確。

### Parallelism

```bash
time cmake --build build -j $(nproc --all)    # nproc --all 取得最大核心數
```

| | real |
|---|---|
| 無平行化 | 8.644s |
| 有平行化 | 7.404s |

- 因為核心數少（2 核）改善不明顯，僅提升約 **14.3%**。

## 小結

- 此例中 Unity Build 與 ccache 最有效；pch 效果不明顯；平行化取決於核心數。
- 原理與取捨見 [[CMake30天_Day24_BuildPerformance一]]。
- 下一篇介紹新的 generator：[[CMake30天_Day26_Ninja]]（generator 概念見 [[CMake30天_Day06_Generators]]）。
