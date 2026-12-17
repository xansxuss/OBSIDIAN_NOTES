---
title: CMake30天 系列索引
source: https://ithelp.ithome.com.tw/users/20161950/ironman/6278
author: erichung0404
published: 2023-09-01
created: 2026-11-04
description: 2023 iThome 鐵人賽「30 天 CMake 跨平台之旅」的筆記索引與整理進度。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - build-system
  - cross-compile
  - ithome-ironman
  - 索引
---

# CMake30天 系列索引

## 系列簡介

- 以 C++ 為例，用白話方式說明 source code 如何變成可執行檔，並以 CMake 處理 build 與跨平台。
- 共 30 篇，作者 erichung0404，2023-09-01 起連載。
- 命名規則：`CMake30天_DayNN_<短名>`。

## 進度（Day 26 為待補，其餘皆已整理）

### 觀念與基礎（Day 1～5）

- [x] [[CMake30天_Day01_前言]]
- [x] [[CMake30天_Day02_環境設置與HelloWorld]]
- [x] [[CMake30天_Day03_CMake介紹]]
- [x] [[CMake30天_Day04_Variables類型]]
- [x] [[CMake30天_Day05_Functions與Modules]]

### Generator、Debug 與 Target（Day 6～10）

- [x] [[CMake30天_Day06_Generators]]
- [x] [[CMake30天_Day07_如何Debug]]
- [x] [[CMake30天_Day08_Target類型]]
- [x] [[CMake30天_Day09_第一個CMake專案]]
- [x] [[CMake30天_Day10_BuildBasics]]

### Library 與外部套件（Day 11～18）

- [x] [[CMake30天_Day11_Library類型]]
- [x] [[CMake30天_Day12_寫出我的第一個Library]]
- [x] [[CMake30天_Day13_更多Library]]
- [x] [[CMake30天_Day14_加入SystemLibrary]]
- [x] [[CMake30天_Day15_加入OpenSourceLibrary]]
- [x] [[CMake30天_Day16_管理Library版本]]
- [x] [[CMake30天_Day17_什麼是Symbols]]（原文擷取不完整）
- [x] [[CMake30天_Day18_LinkDependencies]]

### 安裝、打包與使用（Day 19～23）

- [x] [[CMake30天_Day19_InstallBasics]]
- [x] [[CMake30天_Day20_安裝Project]]
- [x] [[CMake30天_Day21_RelocatableProject]]（原文僅取得前半）
- [x] [[CMake30天_Day22_打包我的Project]]
- [x] [[CMake30天_Day23_讓別人Link我的Project]]

### Build 效能與 Cross Compile（Day 24～30）

- [x] [[CMake30天_Day24_BuildPerformance一]]（原文僅取得前半）
- [x] [[CMake30天_Day25_BuildPerformance二]]
- [ ] [[CMake30天_Day26_Ninja]]（原文未取得，目前為待補筆記）
- [x] [[CMake30天_Day27_CrossCompile行前準備]]
- [x] [[CMake30天_Day28_CrossCompileWindowsBinaries]]
- [x] [[CMake30天_Day29_WindowsInstaller]]
- [x] [[CMake30天_Day30_RealWorldExample_PyTorch]]

## 主題脈絡

- Day 1～3：觀念與工具定位
- Day 4～5：CMake 語言（變數、function、module）
- Day 6～10：generator、debug、target、第一個專案、compiler 與 linker flags
- Day 11～18：library 類型、外部套件引入、版本、symbols 與 link 依賴
- Day 19～23：安裝、relocatable、打包、被別人使用
- Day 24～26：build 效能與 Ninja
- Day 27～30：cross compile、Windows 安裝檔、PyTorch 實例

## 相關既有筆記

- [[CMake_初探]]
- [[cmake_reference]]
- [[cmake_install]]
- [[make_reference|Make]]
- [[cross_compile/_index|cross_compile]]
