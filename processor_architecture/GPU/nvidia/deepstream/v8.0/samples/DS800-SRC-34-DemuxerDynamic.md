---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-demuxer-dynamic
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-demuxer-dynamic/deepstream_demuxer_dynamic.c
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-demuxer-dynamic 原始碼解析：執行期動態建立demuxer分支與pad，示範以REST API動態新增串流的進階管線管理，8.0全新範例
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - GStreamer
  - nvstreamdemux
  - REST-API
---

# deepstream-demuxer-dynamic 原始碼解析

> 檔案：`deepstream_demuxer_dynamic.c`（約500行）。**DeepStream 8.0 全新範例**（v7.1 未收錄），示範如何在管線**執行期動態建立 demuxer 與其後續處理分支**，而非像 [[DS800-SRC-35-DemuxerStatic]] 那樣在啟動時就把所有 pad 靜態建好。

## 一、管線拓樸

**bin1（起始固定架構）**：
```
nvmultiurisrcbin → pgie → tee ┬→ queue → nvvideoconvert → nvmultistreamtiler → nvdsosd → sink   (tee_0，一開始就存在)
                               └→ (執行期動態建立) queue → nvstreamdemux                          (tee_1，第一次新增來源時才建立 bin2)
```

**bin2（動態建立後，每新增一路來源就擴充一條分支）**：
```
nvstreamdemux 的新 src pad → queue → nvdsosd → input_selector ─┬→ displaysink(nv3dsink / nveglglessink)
                                      videotestsrc → switch_queue ─┘
```

- 透過 `nvmultiurisrcbin` 接收一或多路 H.264/H.265/RTSP 輸入，統一送入 `pgie` 做批次推論。
- `tee` 讓同一來源訊號可以同時分流給「平鋪顯示」與「動態 demuxer」兩條路徑。
- 第一次有來源透過 REST API 加入時，才會動態建立 bin2（`queue → nvstreamdemux`）並連接到 `tee_1`；之後每新增一路來源，就在既有的 `nvstreamdemux` 上動態要求（request）一個新的 src pad。
- 每個 `nvstreamdemux` 新 src pad 都會觸發 `create_branch()` 動態建立一條完整的輸出分支：用 `input-selector` 在「videotestsrc 測試訊號」與「實際推論後影像」之間切換輸出，確保 pad 建立初期（尚未真正連結好）仍有畫面可顯示，避免黑畫面或管線卡住。

## 二、程式碼功能分類

### 1. `create_branch()` — 動態分支建立

對每個新的 `nvstreamdemux` src pad 呼叫一次，動態 `gst_element_factory_make()` 建立 `queue`、`nvdsosd`、`input-selector`、`videotestsrc`、`switch_queue`、`displaysink`，並以 `gst_bin_add_many()` 加入 `bin2`、`gst_element_link_many()` 串接。所有元件名稱以 `num_src_pad` 編號（如 `queue_%u`、`nvosd_%u`）避免重複。

### 2. 平台判斷（displaysink 型別）

```c
if (prop.integrated) {
  displaysink = gst_element_factory_make("nv3dsink", sink_name);
} else {
  #ifdef __aarch64__
    displaysink = gst_element_factory_make ("nv3dsink", sink_name);
  #else
    displaysink = gst_element_factory_make ("nveglglessink", sink_name);
  #endif
}
```
與 [[DS800-SRC-01-Test1]] 相同手法，以 `cudaDeviceProp.integrated` 判斷 Jetson（iGPU）或 dGPU，選擇對應的顯示 sink。

### 3. `input-selector` 雙路切換

每條分支用 `input-selector` 在 `sink_0`（`videotestsrc` 測試畫面）與 `sink_1`（`nvstreamdemux` 實際畫面）間切換，新 pad 剛建立、上游尚未送出真實資料前先顯示測試圖樣，待真實資料就緒後再切換，避免顯示元件因無資料而卡住。

### 4. `demux_src_pad_probe_cb` — pad probe 回呼

監看 `nvstreamdemux` 新建立的 src pad，偵測資料流是否就緒，驅動 `input-selector` 的來源切換時機。

### 5. REST API 動態新增來源

執行期用 `curl` 呼叫 `http://localhost:9010/api/v1/stream/add` 送出 JSON（含 `camera_id`、`camera_url`、解析度、codec、framerate），每加入一路來源就觸發一次 `nvstreamdemux` 新 pad 建立 + `create_branch()`。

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

> ⚠️ 官方 README 註明：URI list 中多個 URI 間**不可有空白**（`<uri1>,<uri2>` 而非 `<uri1>, <uri2>`），否則會解析錯誤。REST API 目前**一次只能新增一路**來源（官方 ToDo 項目：尚未支援一次新增多路）。

### 6. 推論後端二選一

可透過 YAML 設定選擇 `nvinfer`（TensorRT 本地推論）或 `nvinferserver`（Triton，需於 DeepStream-Triton docker 容器內執行）。

## 三、編譯需求

```bash
# MakeFile 內設定 CUDA_VER
# x86: CUDA_VER=12.8　|　Jetson: CUDA_VER=13.0
sudo make
./deepstream-demuxer-dynamic ds_dynamic_demuxer_config.yml
```

## 四、與 deepstream-demuxer-static 的差異

| 項目 | demuxer-dynamic | [[DS800-SRC-35-DemuxerStatic]] |
|------|-----------------|-----------------|
| bin2（demuxer分支）建立時機 | 執行期第一次有來源加入才動態建立 | 啟動時即建立，demuxer 已靜態連結在管線中 |
| 新增來源時機 | 完全透過 REST API 動態新增 | 支援啟動時預先給定 URI 列表（靜態 pad）+ REST API 動態新增（混合模式） |
| 展示重點 | 從零動態建立 demuxer 與分支 | 在既有已連結的 demuxer 上動態新增 pad |

## 相關筆記

- [[DS800-SRC-35-DemuxerStatic]] — 靜態連結 demuxer + 動態新增 pad 版本
- [[DS800-SA-07-Sample-Configs-Streams]] — REST API 新增來源範例指令出處
- [[DS800-PG-Gst-nvstreamdemux]] / [[DS800-PG-Gst-nvmultiurisrcbin]] — 核心插件
- [[DS800-PG-Gst-nvdsdynamicsrcbin]] — 8.0 新插件，單一解碼器切換多來源（不同於本範例的 demuxer 動態 pad 機制，可對照比較）
