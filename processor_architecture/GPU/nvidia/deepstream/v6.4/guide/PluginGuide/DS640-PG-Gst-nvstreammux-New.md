---
title: DeepStream 6.4 插件指南 - Gst-nvstreammux New
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvstreammux2.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: 新版nvstreammux，6.4可用USE_NEW_NVSTREAMMUX=yes啟用，支援批次內混合解析度、獨立mux設定檔與調校參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvstreammux
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvstreammux New

## 與舊版的核心差異

新版 nvstreammux 同樣負責把多路輸入來源組成批次，但**批次中的畫面可以來自不同解析度的來源**——不像舊版強制統一縮放成單一解析度，`width`/`height` 兩屬性在新版中已標記為 **deprecated**（功能由批次內各畫面各自保留原始解析度取代）。新版自 DS 5.0 以 beta 特性引入，6.4 版本仍需手動以環境變數 `USE_NEW_NVSTREAMMUX=yes` 啟用（見 [[DS640-RN]]），官方預告未來版本將讓新版成為預設並廢棄此環境變數旗標。

每個來源會嘗試平均分配 `batch-size / num-source` 張畫面到每個批次中（假設所有來源皆為即時來源且幀率相同），實際每個來源分配到的張數仍依其個別幀率而異。

## Gst 屬性（部分與舊版相同、部分不同）

| 屬性 | 說明 |
|---|---|
| `batch-size` | 批次最大畫面數 |
| `num-surfaces-per-frame` | 每個畫面對應的 surface 數（用於多視角等場景） |
| `batched-push-timeout` | 批次逾時（與舊版相同概念） |
| `config-file-path` | **新增**：指向獨立的 mux 設定檔，內含大量僅新版才有的調校參數（見下表），是新版最大的架構差異——許多細節參數不再透過 Gst 屬性直接設定 |
| `width` / `height` | 已標記 **deprecated**（新版不再統一批次解析度） |
| `live-source` | 舊版中用來標示即時來源，在新版中部分文件版本標記為 deprecated（相關邏輯改由設定檔內的參數控制） |

## Mux Config Properties（設定檔內的調校參數，部分節錄）

| 群組 | config-key | 說明 |
|---|---|---|
| `[property]` | `adaptive-batching` | 啟用/停用自適應批次（預設啟用）：啟用時 `batch-size` 會自動等於「來源數 × num-surfaces-per-frame」 |
| `[property]` | `max-fps-control` | 是否依 `overall-max-fps-n/d` 控制批次輸出的最大幀率 |
| `[property]` | `algorithm-type` | 定義批次演算法（如 Round-Robin 等） |
| `[source-config-N]` | `max-fps-n` / `max-fps-d` | 個別來源的最大幀率分數表示 |
| `[source-config-N]` | 每來源每批次最大畫面數 | 與全域 `max-same-source-frames` 取最小值 |

## 特性演進

| 特性 | 說明 | 首次支援版本 |
|---|---|---|
| 新版 nvstreammux（獨立設定檔架構） | | DS 5.0（Beta） |
| Buffer 時間戳同步支援 | | — |
| 音訊/視訊 buffer 延遲量測支援 | nvstreammux 與 nvstreamdemux 皆支援 | DS 6.1 |

## 相關筆記

- [[DS640-PG-Gst-nvstreammux]] — 舊版（6.4預設）
- [[DS640-PG-Gst-nvstreamdemux]] — 批次的逆操作：將批次拆分回個別串流
- [[DS640-RN]] — 6.4 Release Notes 中關於新版 nvstreammux 的啟用說明
