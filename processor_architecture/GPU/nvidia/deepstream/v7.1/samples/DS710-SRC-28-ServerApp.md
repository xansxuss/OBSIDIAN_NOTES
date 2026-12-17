---
title: DeepStream 7.1 Sample App 原始碼解析 - deepstream-server
author: NVIDIA
source: /opt/nvidia/deepstream/deepstream-7.1/sources/apps/sample_apps/deepstream-server/deepstream_server_app.c
published:
created: 2026-12-11
description: deepstream-server-app 原始碼解析：nvmultiurisrcbin內建REST API server，執行期以curl/Postman對stream/add、roi/update、decoder、nvinfer等端點動態改管線
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/samples
tags:
  - DeepStream
  - deepstream-7.1
  - sample-code
  - nvmultiurisrcbin
  - RESTAPI
  - DynamicStream
---

# deepstream-server-app 原始碼解析

> 檔案：`deepstream_server_app.c`（約 22KB）＋ `dsserver_config.yml`。示範 `nvmultiurisrcbin`（內建啟用 HTTP REST server）如何讓一個**正在執行中的 DeepStream 管線**接受外部 HTTP 請求（`curl`／Postman）即時新增/移除串流來源、調整 ROI、解碼器丟幀策略、推論間隔等參數，**不需要重啟程式或重建管線**。README 以 `curl -XPOST` 範例詳列每個端點的 JSON schema，是本系列文件最完整、程式碼本身相對單純（主要工作由 `nvmultiurisrcbin` 承擔）的範例。

## 一、架構——REST Server 內建於 `nvmultiurisrcbin`，應用層幾乎不需手刻 HTTP 邏輯

README 開宗明義：「REST API server 以函式庫形式實作，提供初始化/反初始化的標準介面；應用程式可以直接呼叫該函式庫，也可以直接使用已內建啟用 REST API 介面的 `nvmultiurisrcbin`」。`deepstream-server-app` 選擇後者——只要在管線中使用 `nvmultiurisrcbin` 作為多路來源輸入元件，HTTP server、路由、callback 全部內建，應用程式本身的 `.c` 檔案只需要組裝管線、讀取 YAML 設定，REST 事件觸發後的「on-the-fly 屬性更新」邏輯也封裝在 `nvmultiurisrcbin` 插件內部，呼應 README 所說「自訂事件由各自插件攔截與解析」。

## 二、支援的 REST API 端點分類（版本 v1）

### 1. `/api/v1/stream/add`、`/api/v1/stream/remove`——動態增減串流來源
```json
POST /api/v1/stream/add
{ "key": "sensor", "value": {
    "camera_id": "uniqueSensorID1", "camera_name": "front_door",
    "camera_url": "file:///.../sample_1080p_h264.mp4",
    "change": "camera_add",
    "metadata": { "resolution": "1920x1080", "codec": "h264", "framerate": 30 }
}, "headers": { "source": "vst", "created_at": "..." } }
```
`camera_id` 必須在所有已新增串流中唯一；移除時使用相同 `camera_id` 比對。這是本系列**唯一支援執行期動態增減來源數量**（而非僅動態調整既有來源參數）的範例——對比 [[DS710-SRC-26-NmosApp]] 是依外部協定（NMOS）事件動態增減，本範例是依**通用 HTTP REST 請求**動態增減，兩者解決同一類問題（執行期彈性管理多路來源）但走不同的控制介面。

### 2. `/api/v1/roi/update`——動態更新感興趣區域
```json
{ "stream": { "stream_id": "0", "roi_count": 2,
    "roi": [ {"roi_id":"0","left":100,"top":300,"width":400,"height":400},
             {"roi_id":"1","left":550,"top":300,"width":500,"height":500} ] } }
```
對應 `stream_id` 指定的那一路即時更新多個矩形 ROI 區域，顯示端會立即反映新的 ROI 範圍，常用於結合 [[DS710-SRC-16-NvdsanalyticsTest]] 的 ROI 計數規則做執行期監控區域調整，而不必重啟整條管線重新設定 `nvdsanalytics` config。

### 3. `/api/v1/dec/drop-frame-interval`、`/api/v1/dec/skip-frames`——解碼器效能/品質動態調校
- `drop_frame_interval`（0~30）：每隔 N 幀才真正解碼輸出一幀、其餘捨棄，用於動態降低運算負載。
- `skip_frames`：`0`=全解碼、`1`=只解非參考幀、`2`=只解關鍵幀（I-frame）——數值越大畫面流暢度越差但 CPU/GPU 負載越低，是視訊監控系統常見的「依系統負載動態降級」策略，透過 REST API 讓外部排程系統（例如偵測到 GPU 過載）即時下令降級特定串流的解碼品質。

### 4. `/api/v1/infer/set-interval`、`/api/v1/inferserver/set-interval`——推論間隔動態調整
`interval` 指定連續幾個 batch 要跳過推論（只做追蹤延續，不重新偵測），是用運算資源換取吞吐量的經典取捨；README 特別提醒要讓 `interval` 生效，必須先在 `dsserver_pgie_config.yml` 停用/註解 `input-tensor-meta` 屬性（因為 `input-tensor-meta=TRUE` 代表上游已自行準備好張量輸入，`nvinfer` 內部的批次跳過邏輯路徑與此屬性互斥，兩者不可並存，概念上與 [[DS710-SRC-17-PreprocessTest]] 的 `input-tensor-meta` 用法相關但用途不同）。目前版本的限制：`stream_id` 欄位實際上不會精確作用到單一指定串流，而是套用到**所有啟用中的串流**，這是文件明確記錄的已知限制。

### 5. Encoder 群組——執行期開關輸出編碼器
README 第 6 點說明 `encoder` 群組預設停用（`enable: 0`），可透過設定檔啟用輸出端編碼器；與前述幾項不同，編碼器開關目前未見獨立 REST 端點描述，主要仍透過啟動時的 YAML 設定決定。

## 三、`USE_NEW_NVSTREAMMUX` 的隱性相依性

README 特別提醒：**預設使用舊版 `nvstreammux`**，若要驗證 REST API 在新版 streammux 下的行為，必須額外 `export USE_NEW_NVSTREAMMUX=yes` 後再執行——這代表 `nvmultiurisrcbin` 的 REST 事件處理邏輯（尤其是動態增減來源涉及的 streammux pad 請求/釋放）在新舊兩版 streammux 下行為路徑不同，與其他範例「新版是必要條件」的情況不同，本範例新舊版本皆可運作，只是行為路徑分歧，使用者需自行選擇測試對象。

## 四、與其他範例的關係

- 動態增減串流來源的另一種控制介面（NMOS 事件 vs REST API）對照 [[DS710-SRC-26-NmosApp]]。
- ROI 概念與 [[DS710-SRC-16-NvdsanalyticsTest]] 的 ROI 計數規則互補（本範例只動態調整區域座標，不涉及計數分析邏輯）。
- `input-tensor-meta` 屬性語意對照 [[DS710-SRC-17-PreprocessTest]]。
- `nvinferserver`（Triton）雙模式切換見 [[DS800-EXT-37-NvDsTriton]]。

## 相關筆記

- [[DS710-SRC-26-NmosApp]]
- [[DS710-SRC-16-NvdsanalyticsTest]]
- [[DS710-SRC-17-PreprocessTest]]
