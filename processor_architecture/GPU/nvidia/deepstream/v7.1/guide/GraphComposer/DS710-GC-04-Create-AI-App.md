---
title: DeepStream 7.1 Creating an AI Application (Graph Composer)
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_GraphComposer_Create_Graph.html
author: NVIDIA
published:
created: 2026-11-28
description: 在 Composer 從零建立 deepstream-test1 圖：元件選擇、參數設定、連線規則、加入 scheduler、人數計數 probe、儲存與多路輸入兩種作法。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - deepstream-test1
---

# DeepStream 7.1 用 Composer 建立 AI 應用

> ⚠️ 7.1 本頁拒絕自動擷取，依 7.0 同章節與 7.1 搜尋摘要整理（內容一致）。

目標：從零建立 **deepstream-test1**（單路影片偵測人並在畫面上繪框）。

## 一、步驟

### 1. 啟動

```bash
composer
```

### 2. 找元件

- GStreamer 插件在 Composer 中以 **`INvDsElement`** 基底型別表示
- 用 **GroupBy** 依基底型別分組，`INvDsElement` 下即所有 GStreamer 插件
- 元件清單完整說明見 [[DS710-GC-08-DS-Components]]

### 3. 加入元件

| 角色 | 說明 |
|------|------|
| Source | 輸入 |
| Mux | 推論前必須有 streammux |
| Video inference | 偵測模型 |
| OSD | 繪製 BBox |
| Render | 顯示輸出 |

### 4. 設定參數（點選畫布上的元件）

| 元件 | 參數 | 範例 |
|------|------|------|
| Source | 輸入檔 | `/opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4` |
| Mux | batch size、GPU ID | `0` |
| Video inference | 模型 | `nvidia::deepstream::NvDsResnet10_4ClassDetectorModel` |

- 插件元件屬性與 GStreamer 插件屬性**一對一對應**；未設定者用預設值
- `NvDsInferVideo` / `NvDsInferAudio` 另有 **`infer-model-config`** 連接點（接模型設定 component），也可直接設 `config-file-path`

### 5. 連線

- 只能 **out → in**（例如 `video-out` → `video-in`），不能 in→in 或 out→out
- Composer **只檢查 port 相容性**，不檢查資料型別

### 6. 加入 scheduler

- 加 GStreamer scheduler 元件（`NvDsScheduler`）：負責背景 GStreamer 功能，依圖建立並執行管線
- 沒有 scheduler 的話 DeepStream 元件不會被排程

### 7. 人數計數（選用）

- 在輸出 video port 加計數元件當 **probe handler**，資料抵達時收到 callback，可讀取或修改 buffer

### 8. 儲存

- 在畫布右鍵存成 `.yaml`，執行方式見 [[DS710-GC-10-Graph-Execution-Engine]]
- Container Builder 設定可參考 `reference_graphs/deepstream-test1`

## 二、多路輸入

| 作法 | 說明 |
|------|------|
| A：多個 `NvDsSingleSrcInput` | 各自接到 mux；**不能在執行期增減** |
| B：`NvDsMultiSrcInput` | GStreamer bin 接受輸入清單；可透過 runtime manipulator 元件在**執行期增減**；支援 smart record 開始 / 停止；可由自訂元件（雲端訊息、鍵盤事件）觸發 |

## 相關筆記

- [[DS710-GC-05-Reference-Graphs]]
- [[DS710-GC-08-DS-Components]]
