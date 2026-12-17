---
title: CMake30天 Day 24 你需要再快一點！Build Performance (一)
source: https://ithelp.ithome.com.tw/articles/10326670
author: erichung0404
published: 2023-09-24
created: 2026-11-04
description: 說明 build 時間的瓶頸在於重複處理 headers 與重新編譯 object files，並介紹 Unity Build、Precompiled Headers、平行化與 ccache 的原理與取捨。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - build-performance
  - unity-build
  - precompiled-headers
  - ccache
  - ithome-ironman
---

# CMake30天 Day 24 你需要再快一點！Build Performance (一)

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day23_讓別人Link我的Project]]｜下一篇：[[CMake30天_Day25_BuildPerformance二]]

> [!note] 完整度
> 原文只取得前半段（到 Unity Build 缺點為止），其餘（Precompiled Headers、Parallelism、ccache 的原理）依文章目錄與 Day 25 的實測整理，已標註。

## 先評估再優化

- 今天只介紹造成 build-time overhead 的可能原因與工具，下一篇才實際測量（見 [[CMake30天_Day25_BuildPerformance二]]）。
- 提醒：使用任何優化前，先確認專案真的有 build performance 問題、瓶頸在哪。若是**專案架構**問題，建議優先修改架構。
- 瓶頸分兩類：
  - 重複處理 headers
  - 重新 compile object files

## Bottleneck 1：重複處理 headers

- compiler 處理每個 `.cpp` 時，會把它 `#include` 的 headers 展開處理。若有 N 個 translation unit、M 個 headers、每個耗時 t ms，總共要花 `M × N × t`。

### Unity Build

- 把 N 個 source files 合併成 1 個 translation unit，header 處理時間變成 `M × 1 × t`，**省下 N 倍時間**。
- source files 越多，改善越大。
- CMake 用 `UNITY_BUILD` target property 把該 target 的 source files 合併：

```cmake
set_target_properties(<target-name> PROPERTIES
    UNITY_BUILD TRUE         # 也可在 configure 時用 cache variable CMAKE_UNITY_BUILD 全域開啟
)
```

#### 缺點（trade-offs）

1. 記憶體用量明顯增加。
2. re-compile 次數與量增加：本來只需重編其中一個 source file，現在合併成大檔，整個大檔都要重編，其他沒改動的 source 也被連帶重編。
3. 平行化程度下降：或許不要合併成一個大檔，而是平行處理每個 source file，就能減少不必要的 re-compile；需考量機器核心數，在平行化與 unity 間取捨。
4. 補充（非原文）：合併 translation unit 可能引發 ODR（One Definition Rule）衝突，例如匿名 namespace、重複的 static 變數，可用 `SKIP_UNITY_BUILD_INCLUSION` 排除特定檔案。

### Precompiled Headers（依目錄與 Day 25 整理）

- 先把常用 headers 預先編譯成 pch，讓後續 source files 重用，不必每次重新解析 headers。
- CMake 用 `target_precompile_headers()` 產生。

## Parallelism（依目錄整理）

- 讓多個 source files 同時 compile，如 `cmake --build build -j <N>`；效果受機器核心數限制。

## Bottleneck 2：重新 compile object files

### ccache（依目錄與 Day 25 整理）

- 把 object files cache 起來，內容沒變時直接拿 cache 用，不必重編。
- 優點：
  - 支援跨平台
  - 有 dependency detection
- 缺點：
  - 會 cache object files，所以**很占硬碟空間**
  - cache 是基於 compiler options 與 build system；若跨平台時用錯 build system，會導致奇怪的錯誤
- 在 CMake 以 `CMAKE_CXX_COMPILER_LAUNCHER` 指向 `ccache` 啟用。

## 小結

- 先找瓶頸，再決定用哪個工具。
- 各方法實測的加速倍率見 [[CMake30天_Day25_BuildPerformance二]]。
