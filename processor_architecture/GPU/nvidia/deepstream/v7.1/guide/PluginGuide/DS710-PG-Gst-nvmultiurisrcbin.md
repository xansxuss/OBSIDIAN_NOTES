---
title: DeepStream 7.1 Gst-nvmultiurisrcbin 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvmultiurisrcbin.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvmultiurisrcbin 多路動態來源 bin：REST API 執行期新增/移除串流、內建 nvurisrcbin + nvstreammux 架構與屬性設定建議。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvmultiurisrcbin
  - REST-API
  - 動態來源
---

# DeepStream 7.1 Gst-nvmultiurisrcbin 插件

## 一、功能概述

- DS 6.2 引入的來源 bin，可在**執行期透過 REST API 新增 / 移除影像感測器**
- 對外只有**一個 src pad**，輸出內部 nvstreammux 的批次 buffer
- 「感測器（sensor）」= 具唯一 Sensor ID 與 URI 的串流實體

## 二、架構

```
            ┌──────────────── nvmultiurisrcbin ────────────────┐
REST 請求 ─►│ nvds_rest_server (HTTP)                          │
            │        │ add / remove                             │
            │        ▼                                          │
            │ nvurisrcbin #0 ─┐                                 │
            │ nvurisrcbin #1 ─┼─► nvstreammux ─────────────────►│── src（批次）
            │ nvurisrcbin #N ─┘                                 │
            └───────────────────────────────────────────────────┘
```

相關元件：bin 操作輔助函式庫 `gstnvdscustomhelper`；`deepstream-test5-app` 示範搭配 nvmsgconv / nvmsgbroker 使用。

## 三、GObject 屬性

### Bin 層級

| 屬性 | 說明 | 預設 |
|------|------|------|
| `uri-list` | 初始來源 URI（逗號分隔） | — |
| `sensor-id-list` | 感測器 ID（與 uri-list 一一對應） | — |
| `sensor-name-list` | 感測器名稱（選填，一一對應） | — |
| `ip-address` | REST 伺服器 IP | `localhost` |
| `port` | REST 伺服器埠；**0 = 停用 REST** | `9000` |
| `max-batch-size` | 同時最多來源數 | 30 |
| `mode` | 0 僅影像、1 僅音訊 | 0 |

### 繼承 nvurisrcbin（套用到每個來源）

解碼（`num-extra-surfaces`、`gpu-id`、`cudadec-memtype`、`drop-frame-interval`、`dec-skip-frames`、`low-latency-mode`）、RTSP（`select-rtp-protocol`、`rtsp-reconnect-*`、`latency`、`udp-buffer-size`）、`file-loop`、Smart Record 全系列、IPC 與 `disable-passthrough`、`drop-pipeline-eos`、`async-handling`、`disable-audio`、`message-forward`。詳見 [[DS710-PG-Gst-nvurisrcbin]]。

### 繼承 nvstreammux

除 `batch-size` 外，大多數 streammux 屬性可直接以原名設定（例：`batched-push-timeout`、`width`、`height`、`live-source`）。

## 四、REST API

### 新增串流 `POST /api/v1/stream/add`

必要欄位：`camera_id`、`camera_url`、`change`（須含 "add"）；其餘欄位選填。

```json
{
  "key": "sensor",
  "value": {
    "camera_id": "uniqueSensorID1",
    "camera_name": "front_door",
    "camera_url": "file:///path/to/sample_1080p_h264.mp4",
    "change": "camera_add"
  },
  "headers": {
    "source": "vst",
    "created_at": "2021-06-01T14:34:13.417Z"
  }
}
```

```bash
curl -XPOST http://localhost:9000/api/v1/stream/add -d @add.json
```

### 移除串流 `POST /api/v1/stream/remove`

結構相同，`change` 須含 "remove"（例 `camera_remove`）；依 sensor ID 與 URI 找出並停止對應串流。

### 其他執行期更新（功能表列出）

| 對象 | 可更新項目 |
|------|-----------|
| nvdspreprocess | ROI |
| nvv4l2decoder | `drop-frame-interval`、skip-frame |
| nvinfer | `interval` |
| nvv4l2encoder | `bitrate`、`force-idr` |
| stream-info | GET 查詢（DS 7.0） |

> 官方頁面未列出上述端點路徑與 payload，需參考 `nvds_rest_server.h` 或範例原始碼。

## 五、範例

```bash
gst-launch-1.0 nvmultiurisrcbin port=9000 ip-address=localhost \
  batched-push-timeout=33333 max-batch-size=10 \
  drop-pipeline-eos=1 live-source=1 \
  uri-list=file:///path/a.mp4,file:///path/b.mp4 width=1920 height=1080 \
  ! nvmultistreamtiler ! nveglglessink
```

## 六、設定建議

| 設定 | 原因 |
|------|------|
| `live-source=1` | 來源數少於 `max-batch-size` 時批次仍能正常推出 |
| `drop-pipeline-eos=1` | 既有來源 EOS 後管線不結束，可繼續接新感測器 |
| `max-batch-size` | 限制同時串流數；串流移除或 EOS 後 pad ID 會被重複使用 |

## 七、限制

- 新版 nvstreammux 目前**不支援**影像 + 音訊混合場景，可能無法運作

## 相關筆記

- [[DS710-PG-Gst-nvurisrcbin]] — 單路來源 bin
- [[DS710-PG-Gst-nvstreammux]] — 內部 muxer
- [[DS800-PG-Gst-nvmultiurisrcbin]] — DS 8.0 版本（可對照）
