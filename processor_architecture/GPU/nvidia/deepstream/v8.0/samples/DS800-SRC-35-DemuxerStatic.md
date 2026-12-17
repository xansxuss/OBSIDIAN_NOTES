---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-demuxer-static
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-demuxer-static/deepstream_demuxer_static.c
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-demuxer-static原始碼解析：demuxer已靜態連結於管線，執行期以REST API動態新增src pad，8.0全新範例
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - GStreamer
  - nvstreamdemux
  - REST-API
---

# deepstream-demuxer-static 原始碼解析

> 檔案：`deepstream_demuxer_static.c`（約450行）。**DeepStream 8.0 全新範例**（v7.1 未收錄）。與 [[DS800-SRC-34-DemuxerDynamic]] 的差異在於：本範例的 `nvstreamdemux` 元件**一開始就已靜態連結在管線中**，只是其 src pad 會隨著來源加入而動態新增。

## 一、管線拓樸

```
nvmultiurisrcbin → pgie → nvstreamdemux ┬→ (預先給定URI時，啟動即建立) queue → nvdsosd → sink
                                         ├→ (REST API新增來源時，動態建立) queue → nvdsosd → sink
                                         └→ ...（每個 src pad 各自一條分支）
```

- 透過 `nvmultiurisrcbin` 接收一或多路 H.264/H.265/RTSP 輸入，送入 `pgie` 做批次推論後，由 **`nvstreamdemux`**（而非 demuxer-dynamic 的 tee+二階段架構）直接把批次畫面拆分回各別串流。
- 每個來源串流對應 `nvstreamdemux` 的一個 src pad，各自連到一條「queue → nvdsosd → sink」的獨立處理分支。
- 支援兩種來源新增方式並存：
  1. **預先給定 URI 清單**：啟動時在設定檔 `uri-list` 直接列出多個來源，對應的 pad 在啟動時就建立好（靜態）
  2. **REST API 動態新增**：執行期以 `curl` 呼叫新增來源，對應 pad 在執行期動態建立

## 二、程式碼功能分類

### 1. 啟動時的靜態 pad 建立

解析設定檔 `uri-list` 中以逗號分隔的多個 URI，為每個 URI 在 `nvmultiurisrcbin` 建立來源，並在 `nvstreamdemux` 上對應建立靜態 src pad 與其處理分支（queue+nvdsosd+sink）。

### 2. 執行期動態 pad 新增（REST API）

與 [[DS800-SRC-34-DemuxerDynamic]] 相同的 REST API 介面（`http://localhost:9010/api/v1/stream/add`），但差異在於：此處是對**已經靜態連結在管線中**的 `nvstreamdemux` 動態要求新 pad，不需要像 demuxer-dynamic 那樣先動態建立整個 bin2。

```bash
curl -XPOST 'http://localhost:9010/api/v1/stream/add' -d '{
  "key": "sensor",
  "value": {
      "camera_id": "1",
      "camera_url": "file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4",
      "change": "camera_add",
      "metadata": {"resolution": "1920 x1080", "codec": "h264", "framerate": 30}
  },
  "headers": {"source": "vst", "created_at": "2021-06-01T14:34:13.417Z"}
}'
```

> ⚠️ 官方 README 特別強調：**不可同時透過 REST API 一次新增多個來源**（需逐一新增並間隔等待），且 URI 清單中多個 URI 之間**不可有空白字元**。

### 3. 各分支的畫面輸出

每條分支為「queue → nvdsosd → sink」，結構比 [[DS800-SRC-34-DemuxerDynamic]] 簡單（demuxer-dynamic 額外用了 `input-selector` + `videotestsrc` 做雙路切換以避免黑畫面）；本範例因 demuxer 本身已靜態存在於管線中，新增 pad 時不需要這層額外的保護機制。

### 4. 推論後端二選一

同樣支援 `nvinfer`（TensorRT）或 `nvinferserver`（Triton，需於 DeepStream-Triton docker 容器執行）。

## 三、編譯需求

```bash
# MakeFile 內設定 CUDA_VER
# x86: CUDA_VER=12.8　|　Jetson: CUDA_VER=13.0
sudo make
./deepstream-demuxer-static ds_static_demuxer_config.yml
```

## 四、與 deepstream-demuxer-dynamic 的核心差異

| 項目 | demuxer-static | [[DS800-SRC-34-DemuxerDynamic]] |
|------|----------------|-----------------|
| nvstreamdemux 建立時機 | 啟動時即靜態連結於管線 | 第一次有來源加入時才動態建立整個 demuxer 分支 |
| 展示重點 | 對既有 demuxer 動態「加 pad」 | 從零開始動態建立 demuxer 與其後續分支 |
| 分支複雜度 | 較單純（queue+nvdsosd+sink） | 較複雜（多一層 input-selector 防黑畫面機制） |
| 混合輸入模式 | 支援「啟動時靜態URI + 執行期REST API」並存 | 完全依賴 REST API 動態新增 |

## 相關筆記

- [[DS800-SRC-34-DemuxerDynamic]] — 完全動態建立 demuxer 分支版本
- [[DS800-SA-07-Sample-Configs-Streams]] — REST API 新增來源範例指令出處
- [[DS800-PG-Gst-nvstreamdemux]] / [[DS800-PG-Gst-nvmultiurisrcbin]] — 核心插件
