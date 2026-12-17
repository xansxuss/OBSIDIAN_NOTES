---
title: CMake30天 Day 26 Ninja 與 generator expression（原文待補）
source: https://ithelp.ithome.com.tw/users/20161950/ironman/6278
author: erichung0404
published: 2023-09-26
created: 2026-11-04
description: Day 26 原文未能取得，先依其他篇的預告與 CMake 官方文件整理 Ninja Multi-Config 與 generator expression 的重點，待補全。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - Ninja
  - Ninja-Multi-Config
  - generator-expression
  - 待補
  - ithome-ironman
---

# CMake30天 Day 26 Ninja 與 generator expression（原文待補）

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day25_BuildPerformance二]]｜下一篇：[[CMake30天_Day27_CrossCompile行前準備]]

> [!warning] 原文未取得
> 搜尋與抓取都找不到 Day 26 的網址，所以本篇**不是原文整理**。下面只整理「其他篇對 Day 26 的預告」與「CMake 官方文件」的內容，`source` 欄位暫填系列頁，找到原文後請替換並補全。

## 其他篇對 Day 26 的預告

- Day 6：multi-config generator 的 build type 到 build 階段才決定，但 build script 在 configure 階段就產生，flags 怎麼決定？答案留待 Day 26（generator expression）。見 [[CMake30天_Day06_Generators]]。
- Day 6：Ninja Multi-Config 除 build option 外，還能用 `CMAKE_DEFAULT_BUILD_TYPE`，彈性較大，Day 26 介紹。
- Day 9：判斷目前是否為 Debug，在 multi-config generator 要靠 generator expression，例如 `$<CONFIG:Debug>`。見 [[CMake30天_Day09_第一個CMake專案]]。
- Day 8：`$<TARGET_FILE:...>` 等 generator expressions 可建立 dependency。見 [[CMake30天_Day08_Target類型]]。

## 補充（CMake 官方文件，非原文）

### Ninja Multi-Config

- 自 CMake 3.17 加入，與 Ninja generator 很像，但一次產生**多個 configuration**。
- 使用 `CMAKE_CONFIGURATION_TYPES`（預設為 `Debug;Release;RelWithDebInfo`，不含 `MinSizeRel`），每個 config 產生一個 `build-<Config>.ninja`。
- 另外還會產生一個 `build.ninja`，使用 `CMAKE_DEFAULT_BUILD_TYPE` 指定的 config，沒設定則用 `CMAKE_CONFIGURATION_TYPES` 的第一項。
- `CMAKE_CROSS_CONFIGS`：指定可跨 config 使用的 configurations，讓 custom command 能在不同 config 間運作。

```bash
cmake -S . -B build -G "Ninja Multi-Config"
cmake --build build --config Debug      # build 階段才決定 type（見 Day 6）
cmake --build build --config Release
```

### Generator expression

- 在 configure 階段寫好、**build 階段才求值**的表達式，因此能處理 multi-config 的 build type 問題。
- 例：`$<CONFIG:Debug>`（是否為 Debug）、`$<IF:條件,真值,假值>`、`$<TARGET_FILE:target>`。

## 待辦

- [ ] 找到 Day 26 原文網址後，重新整理本篇並更新 `source`、`title`、`description`。
