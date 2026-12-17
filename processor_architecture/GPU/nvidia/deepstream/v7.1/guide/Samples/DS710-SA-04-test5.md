---
title: DeepStream 7.1 Reference Application - deepstream-test5 app
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_ref_app_test5.html
author: NVIDIA
published:
created: 2026-11-23
description: deepstream-test5：送訊息到雲端、作為 message consumer、雲端觸發 Smart Record、OTA 模型更新與 REST API 感測器佈建（已對照本機 README 校正）。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/Samples
tags:
  - DeepStream
  - deepstream-7.1
  - deepstream-test5
  - IoT
  - SmartRecord
---

# DeepStream 7.1 Reference Application - deepstream-test5 app

> 本篇已依 `/opt/nvidia/deepstream/deepstream-7.1/sources/apps/sample_apps/deepstream-test5/README` 核對校正。

## 一、功能

除一般推論管線外，test5 支援：
1. **送訊息到後端伺服器**（`[sinkN] type=6` + msgconv / msgbroker）
2. **作為 consumer** 接收後端訊息
3. 依雲端訊息觸發**事件錄影（Smart Record）**
4. **OTA 模型更新**
5. **REST API 感測器佈建**（執行期增減感測器）

## 二、IoT 協定

支援協定（Kafka、Azure、AMQP、MQTT、Redis）見 [[DS710-PG-Gst-nvmsgbroker]]；`type=6` sink 的 msgconv / msgbroker 參數見 [[DS710-SA-03-deepstream-app]]。

若需多組 converter / broker，須正確設定 `msg-conv-comp-id` 與 `msg-broker-comp-id`，讓元件只處理對應 `componentId` 的訊息，避免重複推送；應用程式須自行填入 `NvDsEventMsgMeta` 的 `componentId` 欄位。

## 三、Message consumer

```ini
[message-consumer0]
enable=1
proto-lib=/opt/nvidia/deepstream/deepstream/lib/libnvds_kafka_proto.so
conn-str=<host>;<port>
config-file=<broker 設定檔，例 cfg_kafka.txt>
subscribe-topic-list=<topic1>;<topic2>;<topicN>
# 訊息用 sensor 名稱而非索引（0,1,2…）時使用
#sensor-list-file=dstest5_msgconv_sample_config.txt
```

- 收到訊息後解析內容觸發動作；格式解析實作見 `deepstream_c2d_msg_utils.c`
- `NvDsSrcParentBin*`（含 smart record context）傳入 `start_cloud_to_device_messaging()` 用來啟停錄影
- 預設範例僅示範事件錄影這一種動作，其他類型訊息需自行擴充邏輯

## 四、Smart Record（事件錄影）

- test5 **只對 RTSP 來源（source type=4）** 啟用
- 在 `[sourceX]` 設定 `smart-record`：

| `smart-record` | 觸發來源 |
|----------------|----------|
| 1 | 僅雲端訊息（需設定 `[message-consumerX]`） |
| 2 | 雲端訊息 + 本地事件（預設每 10 秒產生一次 start/stop 示範，間隔與其他參數可調） |

觸發用最小 JSON（與 README 一致）：

```json
{
  "command": "start-recording",
  "start": "2020-05-18T20:02:00.051Z",
  "end": "2020-05-18T20:02:02.851Z",
  "sensor": { "id": "<sensor id>" }
}
```

`command` 為 `start-recording` / `stop-recording`。

| 參數 | 說明 |
|------|------|
| `smart-rec-duration` | 錄影長度（秒） |
| `smart-rec-start-time` | 從觸發點往前幾秒開始錄（需 ≤ cache） |
| `smart-rec-cache` | 快取秒數 |
| `smart-rec-interval` | 本地事件產生間隔（秒） |

> README 明確標註：不支援重疊錄影，更多細節請參考 plugin manual 與 `gst-nvdssr.h`（見 [[DS710-KF-04-Smart-Video-Record]]）。

## 五、OTA 模型更新

執行中替換模型 engine / 設定檔，不中斷管線（nvinfer 支援 on-the-fly model update，觸發 `model-updated` 訊號）。

## 六、REST API 感測器佈建

`[source-list] use-nvmultiurisrcbin=1` 後以 REST API 新增 / 移除感測器，API 格式見 [[DS710-PG-Gst-nvmultiurisrcbin]]。

## 相關筆記

- [[DS710-SA-03-deepstream-app]]
- [[DS710-PG-Gst-nvurisrcbin]] — smart-rec 屬性
- [[DS710-KF-04-Smart-Video-Record]] — gst-nvdssr.h 完整 API
- [[DS710-TS-02-FAQ]] — Smart Record FAQ
