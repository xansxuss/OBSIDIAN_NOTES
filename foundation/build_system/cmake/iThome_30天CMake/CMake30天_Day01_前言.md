---
title: CMake30天 Day 01 前言 - 關於本系列
source: https://ithelp.ithome.com.tw/articles/10314370
author: erichung0404
published: 2023-09-01
created: 2026-11-04
description: 說明 CMake 是支援 cross compile 的 build tool，並介紹本系列的對象、內容範圍與 30 天主題。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - build-system
  - cross-compile
  - ithome-ironman
  - 2023
---

# CMake30天 Day 01 前言 - 關於本系列

系列索引：[[CMake30天_系列索引]]｜下一篇：[[CMake30天_Day02_環境設置與HelloWorld]]

## CMake 是什麼

- CMake 是支援 cross compile 的 build tool，讓開發者能產生適用於不同 compiler、作業系統與環境的 build script。
- 沒有 CMake 時，想在不同平台 build code，就得為每個平台各寫一份 script，相當麻煩。
- CMake 會自動產生這些 script，例如 Makefile、Ninja、Visual Studio 專案等。
- 價值：省下為多平台 build 所需的人力與時間，讓開發者專注在業務功能，也能改善專案架構。

## 適合誰

- 初階內容，適合不熟 CMake 但想學怎麼用的人。
- 有 C++ 經驗更好，沒有也可以：範例程式很簡單，重點放在 CMake。
- 不熟作業系統、計算機組織也能閱讀。
- 作者推薦的延伸閱讀：Effective C++ / More Effective C++（C++）、恐龍本（作業系統）、楓葉本（計算機組織）。

## 此系列有什麼

- CMake 是什麼、基本語法、建議用法、如何 cross compile。
- 相關概念會順帶簡單解釋：
  - 一般說的 build code 到底是什麼？
  - Generator 是什麼？
  - Toolchain 又是什麼？
  - 為什麼需要 cross compile？
- 專案架構也很重要：好的架構讓 CMake 寫起來更愉快，對測試、安裝、打包、cross compile 都有很大影響。
- 初期用簡單程式讓人專注在語法與特性；最後幾天會看 Open Source 專案（PyTorch）怎麼寫 CMake。
- 目標：不只能自己開發跨平台程式，也能看懂別人的 CMake 專案、自己 debug、自己 compile。

## 此系列沒有

- 做出很厲害的 Side Project。
- 介紹或使用 cmake-gui。
- Build Apple 系列程式（iOS、macOS、watchOS、tvOS）。
- 使用 IDE（CLion、Visual Studio、Xcode、VSCode 等）。

## 30 天主題

完整進度與各篇連結見 [[CMake30天_系列索引]]。

## 關聯筆記

- [[make_reference|Make]]：Day 2 會從 GNU Make 開始。
- [[cross_compile/_index|cross_compile]]：本系列後半才會實際跨平台編譯。
