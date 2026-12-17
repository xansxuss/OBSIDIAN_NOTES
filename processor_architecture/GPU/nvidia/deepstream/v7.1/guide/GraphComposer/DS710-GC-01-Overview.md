---
title: DeepStream 7.1 Graph Composer Overview
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/GraphComposer_intro.html
author: NVIDIA
published:
created: 2026-11-28
description: Graph Composer 工具套件與 GXF（Graph eXecution Format）核心概念：entity-component、codelet、system、edge、message、extension，GXE 執行流程與周邊工具。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF
---

# DeepStream 7.1 Graph Composer Overview

## 一、Graph Composer 是什麼

- 建置與部署**高效能、低延遲** AI 應用（edge 到 cloud）的工具套件
- 三種開發方式：**C++ API**、**Python API**、**GUI（Composer）**
- 核心規格：**GXF（Graph eXecution Format）**

## 二、GXF 核心概念

採 **entity-component** 設計，「組合優於繼承」：entity 是只擁有 component 的輕量物件，component 決定 entity 的行為。

GXF 規格涵蓋：
- 以可擴充 entity-component 架構定義運算圖
- 把程式碼與資料掛到圖上的 API
- 排程規則與 source → sink 資料流
- 圖的檔案格式（YAML）
- 執行期分析、監控與除錯資訊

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

Extension 讓 runtime 能：
- 建立該 extension 型別的 component
- 查詢 component 資訊：型別名稱、基底型別、說明、參數（名稱、型別、說明）
- 查詢 extension 中繼資料：名稱、版本、授權、作者、說明

## 三、GXE（Graph Execution Engine）

輸入：**應用檔**（列出 GXF component）+ **manifest**（相依 extension）

```
1. 建立 GXF context
2. 載入 manifest（extensions）
3. 載入應用檔（entities 與連線）
4. 啟用 entities
5. 等待圖執行完成
6. 銷毀 GXF context
```

## 四、工具

| 工具 | 功能 |
|------|------|
| **Composer** | GUI 建 AI 管線；基於 NVIDIA **Omniverse Kit**，硬體加速介面 |
| **Registry** | extension 與工具間的統一介面，透過 registry CLI 存取 |
| **Container Builder（CB）** | 為圖建 Docker 映像並推送到雲端 |
| **GXF Server** | gRPC server，整合 Registry 與 CB，服務 CB CLI 與 Composer；安裝 Composer deb 後自動啟動；預設 port **50051**（`GXF_SERVER_PORT` 可改） |
| **GXF CLI** | 遠端連到 GXF runtime 做監控或設定 |

### Container Builder 細節
- 從 Registry 下載 extension 與相關檔案
- 複製必要檔案到工作目錄並產生最佳化 Dockerfile
- 把套件相依轉為 Docker 指令，產生最小映像；支援 **multi-stage build**
- 在 x86 Ubuntu 安裝圖與建映像；可用 **QEMU + binutils** 在 x86_64 建 arm64 映像；multiarch 映像需推到遠端 repository

## 五、工作流程

用多方 extension + 自訂 extension 在 GUI 組圖 → 以 Container Builder **零程式碼部署**；NVIDIA 提供各硬體平台最佳化 extension 的中央 repository（NGC）。

## 相關筆記

- [[DS710-GC-03-App-Dev-Workflow]]
- [[DS710-GC-09-GXF-Internals]]
- [[DS710-GC-10-Graph-Execution-Engine]]
