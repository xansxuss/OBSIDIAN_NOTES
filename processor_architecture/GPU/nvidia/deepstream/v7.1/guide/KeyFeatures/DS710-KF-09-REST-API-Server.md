---
title: DeepStream 7.1 DeepStream With REST API Server
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_RestServer.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream REST API Server：Civetweb + jsoncpp 實作、nvds_rest_server.h 完整 callback 結構、11 類端點完整 curl 範例（已對照本機 nvds_rest_server.h 與 deepstream-server README 校正）。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-7.1
  - REST-API
  - nvmultiurisrcbin
---

# DeepStream 7.1 REST API Server

> 本篇已依 `/opt/nvidia/deepstream/deepstream-7.1/sources/includes/nvds_rest_server.h` 與 `sources/apps/sample_apps/deepstream-server/README` 逐項核對、改寫，不再是依搜尋摘要重建的內容。

## 一、概述

- DeepStream 應用以**伺服器模式**執行，透過 REST API 在執行期調整部分元件參數
- x86：DS 6.2 起；Jetson：DS 6.3 起
- HTTP server：**Civetweb**；JSON 解析：**jsoncpp**
- `nvmultiurisrcbin` 實作各元件的 runtime 設定 callback
- DS 7.1 版本：**`/api/v1`**

## 二、DS 7.1 支援的更新項目（對照 `nvds_rest_server.h` 的 flag enum）

| 元件 | 可更新 | 對應 Flag enum |
|------|--------|-----------------|
| 串流 | 新增 / 移除 | `NvDsServerStreamStatus` |
| nvdspreprocess | ROI | `NvDsServerRoiPropFlag::ROI_UPDATE` |
| nvv4l2decoder | `drop-frame-interval`、`skip-frames`、`low-latency-mode` | `NvDsServerDecPropFlag`（`DROP_FRAME_INTERVAL`/`SKIP_FRAMES`/`LOW_LATENCY_MODE`） |
| nvinfer | `interval` | `NvDsServerInferPropFlag::INFER_INTERVAL` |
| nvinferserver | `interval` | `NvDsServerInferServerPropFlag::INFERSERVER_INTERVAL` |
| nvstreammux（舊版） | `batched-push-timeout`、`max-latency` | `NvDsServerMuxPropFlag`（`BATCHED_PUSH_TIMEOUT`/`MAX_LATENCY`） |
| nvdsosd | `process-mode` | `NvDsServerOsdPropFlag::PROCESS_MODE` |
| nvv4l2encoder | `bitrate`、`force-idr`、`force-intra`、`iframeinterval` | `NvDsServerEncPropFlag`（`BITRATE`/`FORCE_IDR`/`FORCE_INTRA`/`IFRAME_INTERVAL`） |
| nvvideoconvert | `src-crop`、`dest-crop`、`flip-method`、`interpolation-method` | `NvDsServerConvPropFlag`（`SRC_CROP`/`DEST_CROP`/`FLIP_METHOD`/`INTERPOLATION_METHOD`） |
| 應用程式本身 | `app-quit`（結束應用程式） | `NvDsServerAppInstanceFlag::QUIT_APP` |
| 串流資訊查詢（GET） | `get-live-stream-info` | `NvDsServerGetRequestPropFlag::GET_LIVE_STREAM_INFO` |

> `force-intra`、`iframeinterval` 在 DS 7.1 的標頭中就已存在（並非 8.0+ 才新增），先前版本筆記誤植為「新版（8.0+）才加入」，已更正。

## 三、端點範例（逐項對照 `deepstream-server/README` 實際內容）

```bash
# 新增串流
curl -XPOST 'http://localhost:9000/api/v1/stream/add' -d '{
  "key": "sensor",
  "value": {
    "camera_id": "uniqueSensorID1",
    "camera_name": "front_door",
    "camera_url": "file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4",
    "change": "camera_add",
    "metadata": { "resolution": "1920 x1080", "codec": "h264", "framerate": 30 }
  },
  "headers": { "source": "vst", "created_at": "2021-06-01T14:34:13.417Z" }
}'

# 移除串流（camera_id 需與新增時相同）
curl -XPOST 'http://localhost:9000/api/v1/stream/remove' -d '{
  "key": "sensor",
  "value": { "camera_id": "uniqueSensorID1", "camera_name": "front_door",
    "camera_url": "file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4",
    "change": "camera_remove",
    "metadata": { "resolution": "1920 x1080", "codec": "h264", "framerate": 30 } },
  "headers": { "source": "vst", "created_at": "2021-06-01T14:34:13.417Z" }
}'

# 更新 ROI（roi 陣列可一次帶多個）
curl -XPOST 'http://localhost:9000/api/v1/roi/update' -d '{
  "stream": { "stream_id": "0", "roi_count": 2,
    "roi": [
      { "roi_id": "0", "left": 100, "top": 300, "width": 400, "height": 400 },
      { "roi_id": "1", "left": 550, "top": 300, "width": 500, "height": 500 }
    ] }
}'

# 解碼器 drop-frame-interval（範圍 0~30）
curl -XPOST 'http://localhost:9000/api/v1/dec/drop-frame-interval' -d '{
  "stream": { "stream_id": "0", "drop_frame_interval": 2 }
}'

# 解碼器 skip-frames（0=全解碼 1=只解非參考幀 2=只解關鍵幀）
curl -XPOST 'http://localhost:9000/api/v1/dec/skip-frames' -d '{
  "stream": { "stream_id": "0", "skip_frames": 2 }
}'

# nvinfer interval（stream_id 目前不生效，會套用到所有 active 串流）
curl -XPOST 'http://localhost:9000/api/v1/infer/set-interval' -d '{
  "stream": { "stream_id": "0", "interval": 2 }
}'

# nvinferserver interval
curl -XPOST 'http://localhost:9000/api/v1/inferserver/set-interval' -d '{
  "stream": { "stream_id": "0", "interval": 2 }
}'

# encoder force-idr（需先在 dsserver_config.yml 的 encoder 群組設 enable: 1）
curl -XPOST 'http://localhost:9000/api/v1/enc/force-idr' -d '{
  "stream": { "stream_id": "0", "force_idr": 1 }
}'

# encoder force-intra
curl -XPOST 'http://localhost:9000/api/v1/enc/force-intra' -d '{
  "stream": { "stream_id": "0", "force_intra": 1 }
}'

# encoder bitrate
curl -XPOST 'http://localhost:9000/api/v1/enc/bitrate' -d '{
  "stream": { "stream_id": "0", "bitrate": 2000000 }
}'

# encoder iframeinterval
curl -XPOST 'http://localhost:9000/api/v1/enc/iframe-interval' -d '{
  "stream": { "stream_id": "0", "iframeinterval": 50 }
}'

# nvstreammux（舊版）batched-push-timeout（微秒）
curl -XPOST 'http://localhost:9000/api/v1/mux/batched-push-timeout' -d '{
  "stream": { "batched_push_timeout": 100000 }
}'

# nvvideoconvert src-crop / dest-crop（需在 dsserver_config.yml 設 disable-passthrough: 1）
curl -XPOST 'http://localhost:9000/api/v1/conv/srccrop' -d '{
  "stream": { "stream_id": "0", "src_crop": "200:200:400:500" }
}'
curl -XPOST 'http://localhost:9000/api/v1/conv/destcrop' -d '{
  "stream": { "stream_id": "0", "dest_crop": "100:200:400:500" }
}'

# nvvideoconvert flip-method（0~7，見下方對照）
curl -XPOST 'http://localhost:9000/api/v1/conv/flip-method' -d '{
  "stream": { "stream_id": "0", "flip_method": 2 }
}'

# nvvideoconvert interpolation-method（0~6）
curl -XPOST 'http://localhost:9000/api/v1/conv/interpolation-method' -d '{
  "stream": { "stream_id": "0", "interpolation_method": 2 }
}'

# OSD process-mode
curl -XPOST 'http://localhost:9000/api/v1/osd/process-mode' -d '{
  "stream": { "stream_id": "0", "process_mode": 0 }
}'

# 結束應用程式
curl -XPOST 'http://localhost:9000/api/v1/app/quit' -d '{
  "stream": { "app_quit": 1 }
}'

# GET 目前串流資訊（唯一的 GET 端點）
curl -XGET 'http://localhost:9000/api/v1/stream/get-stream-info'
```

### flip-method 對照表

| 值 | 說明 |
|----|------|
| 0 | none（不旋轉） |
| 1 | counterclockwise（逆時針 90°） |
| 2 | rotate-180（180°） |
| 3 | clockwise（順時針 90°） |
| 4 | horizontal-flip（水平翻轉） |
| 5 | upper-right-diagonal（右上/左下對角翻轉） |
| 6 | vertical-flip（垂直翻轉） |
| 7 | upper-left-diagonal（左上/右下對角翻轉） |

### interpolation-method 對照表

| 值 | 說明 |
|----|------|
| 0 | Nearest |
| 1 | Bilinear |
| 2 | Algo-1（GPU Cubic / VIC 5 Tap） |
| 3 | Algo-2（GPU Super / VIC 10 Tap） |
| 4 | Algo-3（GPU LanzoS / VIC Smart） |
| 5 | Algo-4（GPU Ignored / VIC Nicest） |
| 6 | Default（GPU/VIC Nearest） |

> `nvinfer`/`nvinferserver` 的 `interval` 與 `nvv4l2encoder` 系列端點，README 明確標註：`stream_id` 欄位目前不生效，設定會套用到所有啟用中的串流（encoder 則是套用到 mux 後的合併位元流）。

## 四、使用方式

| 應用 | 說明 |
|------|------|
| `deepstream-server-app`（`sources/apps/sample_apps/deepstream-server`） | 專門示範以 REST API 控制管線，`rest_server_callbacks.cpp` 內實作全部 callback |
| `deepstream-test5-app` | `[source-list] use-nvmultiurisrcbin=1` → 感測器佈建 |

## 五、自訂 REST API（`NvDsServerCallbacks` 完整結構，逐字核對 `nvds_rest_server.h`）

```cpp
typedef struct NvDsServerCallbacks
{
  std::function<void(NvDsServerRoiInfo *roi_info, void *ctx)> roi_cb;
  std::function<void(NvDsServerDecInfo *dec_info, void *ctx)> dec_cb;
  std::function<void(NvDsServerEncInfo *enc_info, void *ctx)> enc_cb;
  std::function<void(NvDsServerStreamInfo *stream_info, void *ctx)> stream_cb;
  std::function<void(NvDsServerInferInfo *infer_info, void *ctx)> infer_cb;
  std::function<void(NvDsServerConvInfo *conv_info, void *ctx)> conv_cb;
  std::function<void(NvDsServerMuxInfo *mux_info, void *ctx)> mux_cb;
  std::function<void(NvDsServerInferServerInfo *inferserver_info, void *ctx)> inferserver_cb;
  std::function<void(NvDsServerOsdInfo *osd_info, void *ctx)> osd_cb;
  std::function<void(NvDsServerAppInstanceInfo *appinstance_info, void *ctx)> appinstance_cb;
  std::function<void(NvDsServerGetRequestInfo *get_request_info, void *ctx)> get_request_cb;
  std::unordered_map<std::string, cb_func> custom_cb_endpt;  // 自訂端點：key 為路徑字串
} NvDsServerCallbacks;

class NvDsRestServer;
NvDsRestServer* nvds_rest_server_start(NvDsServerConfig *server_config, NvDsServerCallbacks *server_cb);
void nvds_rest_server_stop(NvDsRestServer *ctx);
```

- 標準端點（上表列出的 11 類）都各有對應的 `*_cb` 成員，由 Civetweb 收到請求、jsoncpp 解析後呼叫
- `custom_cb_endpt` 是 `unordered_map<string, cb_func>`，key 為自訂路徑，`cb_func` 簽名為：
  ```cpp
  using cb_func = std::function<NvDsServerStatusCode(
      const Json::Value &req_info, const Json::Value &in,
      Json::Value &out, struct mg_connection *conn, void *ctx)>;
  ```
  可用來掛載上述 11 類之外的自訂 REST 端點
- `NvDsServerConfig` 只有 `ip`、`port` 兩個欄位

## 相關筆記

- [[DS710-PG-Gst-nvmultiurisrcbin]]
- [[DS710-SA-04-test5]]
