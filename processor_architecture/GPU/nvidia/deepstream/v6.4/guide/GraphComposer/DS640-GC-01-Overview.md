---
title: DeepStream 6.4 Graph Composer Overview
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/GraphComposer_intro.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Graph Composer 3.1.0工具套件與GXF核心概念總覽：entity-component、codelet、system、edge、message、extension，GXE執行流程與周邊工具。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF
---

# DeepStream 6.4 Graph Composer Overview

## 一、Graph Composer 是什麼

- 建置與部署**高效能、低延遲** AI 應用（edge 到 cloud）的工具套件，**DS 6.4 版本為 3.1.0**
- 三種開發方式：**C++ API**、**Python API**、**GUI（Composer）**
- 核心規格：**GXF（Graph eXecution Format）**
- 本版主要聚焦在**運算堆疊更新**，以支援 **Ubuntu 22.04**

## 二、GXF 核心概念

採 **entity-component** 設計，「組合優於繼承」：entity 是只擁有 component 的輕量物件，component 決定 entity 的行為。

| 概念 | 說明 |
|------|------|
| **Graph** | 應用的資料驅動表示，比單體程式易分析、最佳化與維護；可依名稱查詢節點 |
| **Node** | 一個 entity，以組合 component 客製化（不繼承基底節點），每個有唯一 ID |
| **Component** | 主要功能單元；標準有 transmitter、receiver、codelet、subgraph，可注入自訂 component |
| **Codelet** | 最常用的 component，實作 `start` / `tick` / `stop` 等生命週期，由 Scheduler 在收到訊息或週期時間到時呼叫 |
| **Subgraph** | 把整張圖包成單一處理單元，有自己的 scheduler，內部對外隱藏 |
| **System** | 建立、管理、銷毀 component；標準：Greedy / Multi-thread / Event Based Scheduler、GraphWorker、GraphDriver |
| **Edge** | 也是 entity，預設含 `DirectedEdge`（記錄來源與目標），由 `MessageRouter` 統一管理 |
| **Message** | 也是 entity；標準 component：Header、Checksum、GPU Buffer、CPU Buffer；標準 system：GPU / CPU Buffer Pool |
| **Extension** | 編譯好的 `.so`，打包 component 型別定義與實作，以及模型、相依函式庫、標頭等資產 |

## 三、GXE（Graph Execution Engine，v3.1.0）

輸入：**應用檔**（列出 GXF component）+ **manifest**（相依 extension）

```
1. 建立 GXF context
2. 載入 manifest（extensions）
3. 載入應用檔（entities 與連線）
4. 啟用 entities
5. 等待圖執行完成
6. 銷毀 GXF context
```

> DS 6.4 的 GXE 改進了 Python API，用於組建與執行圖。

## 四、工具

| 工具 | 功能 |
|------|------|
| **Composer**（3.1.0） | GUI 建 AI 管線，僅支援 x86（Ubuntu 22.04 / Windows 10） |
| **Registry**（1.1.0） | extension 與工具間的統一介面，支援本地與 NVIDIA Cloud（CUDA 12.2變體） |
| **Container Builder（CB）** | 為圖建 Docker 映像並推送到雲端 |
| **GXF Server** | gRPC server，整合 Registry 與 CB |
| **GXF CLI** | 遠端連到 GXF runtime 做監控或設定 |

## 相關筆記

- [[DS640-GC-02-Platforms]]
- [[DS640-GC-03-App-Dev-Workflow]]
