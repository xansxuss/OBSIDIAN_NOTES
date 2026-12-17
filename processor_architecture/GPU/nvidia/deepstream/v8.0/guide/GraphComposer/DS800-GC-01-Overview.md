---
title: "DeepStream 8.0 Graph Composer 概覽"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/GraphComposer_intro.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: Graph Composer 的定位、GXF 核心概念（Entity/Component/Codelet/Subgraph/Extension/GXE）與工具鏈（Composer/Registry/Container Builder）
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - GXF
  - NVIDIA
---

Graph Composer 是一套工具，讓使用者從邊緣到雲端建構與部署高效能、低延遲的 AI 應用。應用可用 C++／Python API 或 GUI 環境建立，這些 API 與工具建立在 GXF 的核心原則之上。

## 概念

| 概念 | 說明 |
| --- | --- |
| **GXF（Graph eXecution Format）** | 遵循 entity-component 設計模式（「組合優於繼承」）。entity 本身只是擁有 component 的輕量物件，component 決定 entity 如何與應用其他部分互動。GXF 規格包含五項：以可擴充 entity-component 架構定義的計算圖；讓開發者把程式碼與資料附加到計算圖的 API；排程規則與來源／匯流之間資料流的規格；把計算圖存成檔案的格式；執行期產生的分析、監控與除錯資訊。效益：促進程式碼重用且整合成本低、建立通用的串流媒體資料型別與客製化介面、提供分析／除錯／最佳化／部署的工具組 |
| **Graph（圖）** | AI 應用的資料驅動表示。用程式碼建立並連結物件會得到單塊式難維護的程式，因此改用圖物件組織應用。圖由其擁有的節點組成，可用查詢函式找節點（例如依名稱） |
| **Node（節點）** | GXF 計算節點即 GXF entity：輕量物件，主要用途是擁有 component；節點是 component 的組合，每個節點在圖中有唯一識別 |
| **Component（元件）** | 應用的主要功能區塊。GXF 提供標準元件（transmitter、receiver、codelet、subgraph），也允許注入自訂元件擴充執行期 |
| **Codelet** | 最常見的元件，用於資料處理與程式執行；自訂 codelet 需實作 `start`、`stop` 等函式，由 GXF Scheduler 在適當時機呼叫 |
| **Subgraph（子圖）** | 讓節點包裝整張圖，視為子處理單元，提升模組化並可跨應用重用；子圖內部對外不透明，可有自己的排程器 |
| **System（系統）** | 建立、管理與銷毀元件。標準系統：Greedy Scheduler、Multi-thread Scheduler、Event Based Scheduler、GraphWorker、GraphDriver |
| **Edge／Connection（邊／連線）** | 邊本身也是 GXF entity（輕量且唯一可識別的容器）。預設每條邊有儲存來源與目標的 `DirectedEdge` 元件，所有邊預設由 `MessageRouter` 管理 |
| **Message（訊息）** | 訊息同樣是 entity。標準訊息元件：Header、Checksum、GPU Buffer、CPU Buffer；典型的訊息系統是處理 buffer 配置的資料池 |
| **Extension（擴充）** | 一組元件型別定義與實作的編譯後共享函式庫，加上執行元件所需的其他資產檔（模型檔、extension 連結的共享函式庫等）。它是以標準格式編譯、可在執行期載入的模組，讓 runtime 能建立元件，並查詢元件型別資訊（名稱、基底型別、說明、參數名稱／型別／說明）與 extension 本身資訊（名稱、版本、授權、作者、說明） |
| **GXE（Graph eXecution Engine）** | 接受列出 GXF 元件的應用檔與列出相依 extension 的 manifest 檔，載入圖與相依 extension 並啟動所有 entity。步驟：建立 GXF context → 載入 manifest → 載入應用檔 → 啟動 entity → 等待圖完成 → 銷毀 GXF context |

## 工具

- **Graph Composer**：以 GUI 建立 AI 應用管線的程式，降低開發複雜度、縮短上市時間；建立在 Omniverse Kit 之上（高回應、硬體加速的 GUI）。
- **Registry**：Graph Composer 生態系的一環，提供 extension 與工具之間的統一介面，以 registry CLI 存取。
- **Container Builder（CB）**：為用 Composer 建立的圖建置 docker 映像檔，並可把最終映像檔推送到雲端部署。CB 與 Registry 互動：下載 extension 與相關檔案、複製設定檔指定的其他必要檔案以產生中間工作資料夾與最佳化的 dockerfile、把封裝／套件相依與指令轉成 docker 並盡量建出最小映像（可設定多階段建置）。
- **GXF Server**：整合 registry、container builder 等工具的 gRPC 伺服器，為 container builder CLI、graph composer 等命令列工具提供服務。安裝 graph composer debian 套件時自動啟動，預設埠 50051，可用環境變數 `GXF_SERVER_PORT` 在啟動前更改。
- **GXF CLI**：遠端連線 GXF runtime 做監控或設定工作。

## 工作流程

Graph Composer 流程讓 AI 應用開發者運用不同貢獻者的 extension 與自訂 extension，用 GUI 工具建立應用，再用 Container Builder 部署，無需自己開發程式。

## 子章節

- [[DS800-GC-02-Platforms]] — 支援平台與版本
- [[DS800-GC-03-App-Dev-Workflow]] — 應用開發流程
- [[DS800-GC-04-Create-AI-App]] — 建立 AI 應用
- [[DS800-GC-05-Reference-Graphs]] — 參考圖
- [[DS800-GC-06-Ext-Dev-Workflow]] — Extension 開發流程
- [[DS800-GC-07-Developing-DS-Extensions]] — 開發 DeepStream Extension
- [[DS800-GC-08-DS-Components]] — DeepStream 元件
- [[DS800-GC-09-GXF-Internals]] — GXF 內部機制
- [[DS800-GC-10-Graph-Execution-Engine]] — GXE
- [[DS800-GC-11-Containers]] — Container 細節
- [[DS800-GC-12-Component-Interfaces]] — 元件介面
- [[DS800-GC-13-App-Cpp-APIs]] — App C++ API
- [[DS800-GC-14-App-Python-APIs]] — App Python API
- [[DS800-GC-15-Core-Cpp-APIs]] — Core C++ API
- [[DS800-GC-16-Core-C-APIs]] — Core C API
- [[DS800-GC-17-Core-Python-APIs]] — Core Python API
