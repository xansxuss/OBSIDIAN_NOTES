---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-server
author: NVIDIA
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-server/deepstream_server_app.c
published:
created: 2026-12-12
description: deepstream-server-app 原始碼解析：nvmultiurisrcbin內建REST API server，執行期以curl/Postman對stream/add、roi/update、decoder、nvinfer等端點動態改管線。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - nvmultiurisrcbin
  - RESTAPI
  - DynamicStream
---

# deepstream-server-app 原始碼解析

> 檔案：`deepstream_server_app.c`（約 22KB）＋ `dsserver_config.yml`。示範 `nvmultiurisrcbin`（內建啟用 HTTP REST server）如何讓一個**正在執行中的 DeepStream 管線**接受外部 HTTP 請求（`curl`／Postman）即時新增/移除串流來源、調整 ROI、解碼器丟幀策略、推論間隔等參數，**不需要重啟程式或重建管線**。

相關筆記：[[DS640-SRC-26-NmosApp]]、[[DS640-SRC-16-NvdsanalyticsTest]]、[[DS640-SRC-17-PreprocessTest]]

## 一、架構——REST Server 內建於 `nvmultiurisrcbin`，應用層幾乎不需手刻 HTTP 邏輯

REST API server 以函式庫形式實作；只要在管線中使用 `nvmultiurisrcbin` 作為多路來源輸入元件，HTTP server、路由、callback 全部內建，應用程式本身的 `.c` 檔案只需要組裝管線、讀取 YAML 設定，REST 事件觸發後的「on-the-fly 屬性更新」邏輯也封裝在 `nvmultiurisrcbin` 插件內部。

## 二、支援的 REST API 端點分類（版本 v1）

### 1. `/api/v1/stream/add`、`/api/v1/stream/remove`——動態增減串流來源

```json
POST /api/v1/stream/add
{ "key": "sensor", "value": {
    "camera_id": "uniqueSensorID1", "camera_name": "front_door",
    "camera_url": "file:///.../sample_1080p_h264.mp4",
    "change": "camera_add" } }
```
`camera_id` 必須在所有已新增串流中唯一。這是本系列**唯一支援執行期動態增減來源數量**的範例——對比 [[DS640-SRC-26-NmosApp]] 是依外部協定（NMOS）事件動態增減，本範例是依**通用 HTTP REST 請求**動態增減。

### 2. `/api/v1/roi/update`——動態更新感興趣區域

對應 `stream_id` 指定的那一路即時更新多個矩形 ROI 區域，常用於結合 [[DS640-SRC-16-NvdsanalyticsTest]] 的 ROI 計數規則做執行期監控區域調整，而不必重啟整條管線。

### 3. `/api/v1/dec/drop-frame-interval`、`/api/v1/dec/skip-frames`——解碼器效能/品質動態調校

`drop_frame_interval`（0~30）每隔 N 幀才真正解碼輸出一幀；`skip_frames`（`0`=全解碼、`1`=只解非參考幀、`2`=只解關鍵幀）是視訊監控系統常見的「依系統負載動態降級」策略。

### 4. `/api/v1/infer/set-interval`、`/api/v1/inferserver/set-interval`——推論間隔動態調整

`interval` 指定連續幾個 batch 要跳過推論；要讓其生效，必須先在 pgie 設定檔停用 `input-tensor-meta` 屬性（兩者不可並存，概念上與 [[DS640-SRC-17-PreprocessTest]] 的 `input-tensor-meta` 用法相關但用途不同）。`stream_id` 欄位目前實際上會套用到所有啟用中的串流，這是文件明確記錄的已知限制。

### 5. Encoder 群組——執行期開關輸出編碼器

`encoder` 群組預設停用，可透過設定檔啟用輸出端編碼器。

## 三、`USE_NEW_NVSTREAMMUX` 的隱性相依性

預設使用舊版 `nvstreammux`，若要驗證 REST API 在新版 streammux 下的行為，必須額外 `export USE_NEW_NVSTREAMMUX=yes` 後再執行。

## 四、與其他範例的關係

- 動態增減串流來源的另一種控制介面（NMOS 事件 vs REST API）對照 [[DS640-SRC-26-NmosApp]]。
- ROI 概念與 [[DS640-SRC-16-NvdsanalyticsTest]] 的 ROI 計數規則互補。
- `input-tensor-meta` 屬性語意對照 [[DS640-SRC-17-PreprocessTest]]。

## 相關筆記

- [[DS640-SRC-26-NmosApp]]
- [[DS640-SRC-16-NvdsanalyticsTest]]
- [[DS640-SRC-17-PreprocessTest]]
