---
title: DeepStream 7.1 Gst-nvmsgconv 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvmsgconv.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvmsgconv 訊息轉換插件：將 metadata 轉成 DeepStream schema JSON payload，GObject 屬性、full/minimal/custom schema 與自訂物件擴充方式。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvmsgconv
  - IoT
  - payload
---

# DeepStream 7.1 Gst-nvmsgconv 插件

## 一、功能概述

- 將 metadata 轉換為**依 schema 定義的訊息 payload**，供 [[DS710-PG-Gst-nvmsgbroker]] 傳送至訊息代理
- 封裝底層 `nvmsgconv` 函式庫，由其產生 payload

| 方向 | 內容 |
|------|------|
| 輸入 | 帶 `NvDsEventMsgMeta`，或 `NvDsFrameMeta` + `NvDsObjectMeta` 的 buffer |
| 輸出 | 同一 buffer，附加 `NvDsPayload`（user meta type `NVDS_PAYLOAD_META`） |

## 二、GObject 屬性

| 屬性 | 說明 | 預設 / 範例 |
|------|------|-------------|
| `config` | 感測器、場所、模組等靜態屬性（key-value 文字檔或 CSV） | `msgconv_config.txt` |
| `msg2p-lib` | 自訂 `nvds_msg2p` 函式庫路徑 | `libnvds_msgconv_custom.so` |
| `payload-type` | schema 選擇：DeepStream full / minimal / custom | `0` 或 `257` |
| `comp-id` | 只處理指定元件 ID 的 metadata | 預設處理 NvDsEventMsgMeta |
| `frame-interval` | 每隔幾幀產生一次 payload | 30 |
| `msg2p-newapi` | 改用 frame/object metadata 產生 payload（不需 NvDsEventMsgMeta） | 0 |
| `multiple-payloads` | 產生多個 payload | 0 |
| `debug-payload-dir` | 除錯用 payload 傾印目錄 | NULL |
| `dummy-payload` | 即使沒有 NvDsEventMsgMeta 也產生 payload | false |

## 三、Payload 類型

| 類型 | 說明 |
|------|------|
| DeepStream full schema（預設） | 完整 JSON：物件偵測、分析、事件、位置、感測器、3D 追蹤；**每個 payload 一個物件** |
| DeepStream minimal schema | 精簡 JSON，**一個 payload 可含同幀多個物件** |
| Custom | `payload-type` 設為 PAYLOAD_CUSTOM，透過 `msg2p-lib` 提供自訂 schema |

## 四、兩種 Metadata 路徑

| 路徑 | 設定 | 說明 |
|------|------|------|
| NvDsEventMsgMeta（預設） | `msg2p-newapi=0` | 使用 `nvds_msg2p_generate` API；應用程式為每種物件（車、人…）建立 meta 並以 frame user meta 附加；以 `extMsg` 擴充時須提供 copy / free 函式 |
| New API | `msg2p-newapi=1` | 直接讀 frame / object metadata；自訂資料以 `NVDS_CUSTOM_MSG_BLOB` + `NvDsCustomMsgInfo { message, len }` 附加 |

## 五、Schema 客製化

1. **修改產生器函式庫**：編輯 `sources/libs/nvmsgconv`
   - NvDsEventMsgMeta 路徑 → `deepstream_schema/eventmsg_payload.cpp`
   - frame/object meta 路徑 → `deepstream_schema/dsmeta_payload.cpp`
2. **實作 `nvds_msg2p` 介面**：包裝自訂 schema 函式庫，設定 `msg2p-lib` 並將 `payload-type` 設為 custom；參考實作為 `nvmsgconv.cpp`

### 自訂物件加入 payload（NvDsEventMsgMeta 路徑）

```c
NvDsEventMsgMeta *msg = g_malloc0(sizeof(NvDsEventMsgMeta));
msg->objType = NVDS_OBJECT_TYPE_CUSTOM;
MyObject *obj = g_malloc0(sizeof(MyObject));
/* 填入自訂欄位 ... */
msg->extMsg = obj;
msg->extMsgSize = sizeof(MyObject);

NvDsUserMeta *um = nvds_acquire_user_meta_from_pool(batch_meta);
um->user_meta_data = msg;
um->base_meta.meta_type = NVDS_EVENT_MSG_META;
um->base_meta.copy_func = (NvDsMetaCopyFunc) meta_copy_func;     /* 須深拷貝 extMsg */
um->base_meta.release_func = (NvDsMetaReleaseFunc) meta_free_func; /* 須釋放 extMsg */
nvds_add_user_meta_to_frame(frame_meta, um);
```

再擴充 `nvmsgconv.cpp` 序列化該物件。完整範例見 `deepstream-test4`。

## 六、範例應用參數

| 應用 | 參數 |
|------|------|
| deepstream-test4-app | `--msg2p-meta 0`（NvDsEventMsgMeta，預設）/ `1`（frame/object meta） |
| deepstream-test5-app | 設定檔 `msg-conv-msg2p-new-api=0`（預設）/ `1` |

```bash
... ! nvmsgconv config=msgconv_config.txt payload-type=0 frame-interval=30 \
    ! nvmsgbroker proto-lib=libnvds_kafka_proto.so conn-str="localhost;9092" topic=ds-events
```

## 相關筆記

- [[DS710-PG-Gst-nvmsgbroker]] — 訊息傳送
- [[DS800-APIGuide]] — NvDsUserMeta / metadata API
