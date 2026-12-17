---
title: NPP Ch06 - Core NPP Functions
source: https://docs.nvidia.com/cuda/archive/12.9.2/npp/core_npp.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: nppcore.h函式庫管理函式總覽：版本查詢、GPU屬性查詢、NPP全域stream狀態管理(nppGetStream/nppSetStream/StreamContext)
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - nppcore
  - stream
  - nvidia
---

# 第 6 章 Core NPP Functions

對應標頭檔 `nppcore.h`。這些是函式庫管理用的基礎函式，主要分兩類：版本/裝置屬性查詢、NPP 全域 stream 狀態管理。

## 1. 版本與裝置屬性查詢

| 函式 | 用途 |
|------|------|
| `nppGetLibVersion()` | 取得 NPP 函式庫版本（回傳 `NppLibraryVersion`） |
| `nppGetGpuComputeCapability()` | 取得目前作用中 CUDA 裝置支援的運算能力等級 |
| `nppGetGpuNumSMs()` | 取得作用中裝置的 SM(Streaming Multiprocessor)數量 |
| `nppGetGpuName()` | 取得作用中裝置名稱字串 |
| `nppGetGpuDeviceProperties()` | 一次取得 maxThreadsPerSM、maxThreadsPerBlock、numberOfSMs |
| `nppGetMaxThreadsPerBlock()` | 取得每個 block 最大執行緒數 |
| `nppGetMaxThreadsPerSM()` | 取得每個 SM 最大執行緒數 |

## 2. NPP Stream 狀態管理

NPP 透過一個**全域 stream 狀態變數**支援並行的裝置工作：

| 函式 | 用途 |
|------|------|
| `nppGetStream()` | 取得目前 NPP 使用的 CUDA stream |
| `nppSetStream(hStream)` | 設定 NPP 使用的 CUDA stream（更新全域狀態；只在需要切換時呼叫，否則不必要的 flush 會明顯影響效能） |
| `nppGetStreamContext(pNppStreamContext)` | 取得目前 NPP 管理的 `NppStreamContext`（含裝置屬性，避免重複呼叫 `cudaGetDeviceProperties`） |
| `nppGetStreamNumSMs()` | 取得目前 NPP stream 所屬裝置的 SM 數量 |
| `nppGetStreamMaxThreadsPerSM()` | 取得目前 NPP stream 所屬裝置每 SM 最大執行緒數 |

## 3. 設計重點
- NPP 預設 stream 為 **stream 0**（非並行模式）；呼叫 `nppSetStream` 後，之後所有 NPP 發出的 CUDA 指令（含內部 kernel）都會送往該 stream
- **12.5 版起**：許多函式改為要求傳入應用程式自行管理的 `NppStreamContext`（取代純粹依賴全域 stream 狀態），對應 `_Ctx` 後綴的函式變體
- 呼叫 `nppGetStreamContext` 可避免每次都重新查詢裝置屬性，是效能較佳的做法

---
上一章：[[NPP-Ch05-DataTypesStructsEnums]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch07-ImageArithmeticLogicalOperations]]
