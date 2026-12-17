---
title: "DeepStream 8.0 ServiceMaker 介紹"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_service_maker_intro.html
author: NVIDIA
published: 2025-01-01
created: 2026-11-20
description: DeepStream ServiceMaker 高階 API 框架介紹，涵蓋 C++ API、Python Flow API 與 Python Pipeline API 三層架構
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ServiceMaker
tags:
  - DeepStream
  - ServiceMaker
  - GStreamer
  - Pipeline
  - NVIDIA
---

## 什麼是 DeepStream ServiceMaker

DeepStream ServiceMaker 是 [[DeepStream SDK]] 的高階抽象層，大幅簡化即時多媒體與 AI 推論應用的開發流程，可將開發週期從數天縮短至數小時。

提供 C++ 與 Python 兩種 API，Python 為主要推廣對象。

---

## 三層 API 架構

### 1. 物件導向 C++ API

- 隱藏底層 [[GStreamer]] / GLib 細節
- 自動管理物件參考計數，防止記憶體洩漏
- 透過健全的並行管理避免死鎖
- 統一例外錯誤回報機制

### 2. Python Flow API（高階）

- **目標族群**：不熟悉 DeepStream SDK 的開發者、需快速原型開發者
- Pythonic 風格，程式碼簡潔易讀
- 最少樣板程式碼
- 簡化 AI 推論與多媒體處理存取

### 3. Python Pipeline API（直接綁定）

- **目標族群**：熟悉 DeepStream SDK 的進階開發者
- C++ API 的直接 Python binding
- 保有 SDK 完整能力與精細控制
- 無需 Makefile 或編譯流程

---

## 架構分層

```
應用程式
   ├── Python Flow API（高階 / 初學者）
   └── Python Pipeline API（進階 / 直接綁定）
         │
   C++ 物件導向 API
   （物件生命週期、並行管理、錯誤處理）
         │
   DeepStream SDK + GStreamer / GLib
   （底層多媒體與推論能力）
         │
   Runtime 模組（自訂插件，相容標準 DS 插件）
```

---

## 核心特性

| 特性 | 說明 |
|------|------|
| Runtime 模組機制 | 支援自訂插件，與標準 DS 插件完全相容，可動態更新與擴充 |
| 統一錯誤處理 | 所有 API 透過例外回報錯誤，行為可預期 |
| 自動生命週期管理 | 防止常見執行期記憶體洩漏 |
| 無死鎖設計 | 健全的並行管理機制 |

---

## 子章節

- [[DS800-SM-02-Cpp]] — C++ API 詳細說明
- [[DS800-SM-03-Python-Overview]] — Python 安裝與章節導覽
- [[DS800-SM-04-Python-QuickStart]] — Python 快速入門
- [[DS800-SM-05-Python-FlowAPI]] — Python Flow API 詳細說明
- [[DS800-SM-06-Python-PipelineAPI]] — Python Pipeline API 詳細說明
- [[DS800-SM-07-Python-AdvancedFeatures]] — Python 進階功能
- [[DS800-SM-08-Python-Migration]] — 傳統應用遷移（Python）
- [[DS800-SM-09-Plugin]] — Plugin 機制
