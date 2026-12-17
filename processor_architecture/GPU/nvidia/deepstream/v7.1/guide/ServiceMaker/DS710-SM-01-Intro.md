---
title: DeepStream 7.1 Service Maker 簡介
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_service_maker_intro.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream 7.1 Service Maker 高階抽象層概覽：C++ OO API、Python Pipeline API、Python Flow API 三層架構與 runtime module 插件機制。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ServiceMaker
tags:
  - DeepStream
  - deepstream-7.1
  - ServiceMaker
  - pyservicemaker
---

# DeepStream 7.1 Service Maker 簡介

## 一、定位

- 建構在 DeepStream SDK 之上的**高階抽象層**，用來簡化即時多媒體處理與 AI 推論應用開發
- 官方宣稱可把應用開發時間從「數天」縮短到「數小時」
- 同時提供 **C++ 與 Python API**，並特別著重 Python
- DS 7.1 狀態：**C++ 為正式版**，**Python 為 Alpha**（DS 7.0 只有 C++，見 [[DS710-RN]]）

## 二、核心特性

| # | 特性 | 說明 |
|---|------|------|
| 1 | 物件導向 C++ API | 隱藏 GStreamer / GLib 細節；以自動參考計數管理物件生命週期，避免記憶體洩漏；內建併發管理避免 deadlock |
| 2 | 高階 Python Flow API | Pythonic、樣板程式碼極少，適合 DeepStream 新手與快速原型 |
| 3 | Python Pipeline API | C++ API 的**直接綁定**，給需要細部控制、進階功能的開發者 |
| 4 | Runtime module 機制 | 支援自訂插件，與標準 DeepStream 插件完全相容 |
| 5 | 統一錯誤處理 | 所有 API 皆以**例外（exception）** 回報錯誤 |

## 三、架構分層

```
┌──────────────────────────────────────────┐
│  Python Flow API（最高階，宣告「做什麼」）  │
├──────────────────────────────────────────┤
│  Python Pipeline API（C++ API 直接綁定）    │
├──────────────────────────────────────────┤
│  C++ 物件導向 API（基礎層）                 │
├──────────────────────────────────────────┤
│  DeepStream SDK / GStreamer / CUDA / TRT   │
└──────────────────────────────────────────┘
          ▲ Runtime module（自訂插件 .so）
```

| 層 | 適合對象 |
|----|---------|
| Flow API | 不熟 DeepStream 的開發者、快速原型 |
| Pipeline API（Python） | 熟悉 SDK、要完整控制但想用 Python |
| C++ API | 需要最高效能 / 與既有 C++ 系統整合 |

## 四、章節索引

- [[DS710-SM-02-Cpp]] — C/C++ 開發者指南
- [[DS710-SM-03-Python-Overview]] — Python（Alpha）安裝
- [[DS710-SM-04-Python-QuickStart]] — Python 快速上手
- [[DS710-SM-05-Python-FlowAPI]] — Flow API
- [[DS710-SM-06-Python-PipelineAPI]] — Pipeline API
- [[DS710-SM-07-Python-AdvancedFeatures]] — 進階功能
- [[DS710-SM-08-Python-Migration]] — 傳統應用遷移
- [[DS710-SM-09-Plugin]] — Service Maker 插件

## 相關筆記

- [[DS800-ServiceMaker-Intro]] — DS 8.0 版本（Python 已脫離 Alpha）
