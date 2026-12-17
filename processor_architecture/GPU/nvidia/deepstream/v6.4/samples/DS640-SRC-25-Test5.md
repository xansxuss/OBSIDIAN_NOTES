---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-test5
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-test5/deepstream_test5_app_main.c
author: NVIDIA
published:
created: 2026-12-12
description: deepstream-test5-app 原始碼解析：nvmsgconv/nvmsgbroker雲端IoT訊息串接，NvDsEventMsgMeta/extMsg自訂欄位，從檔名解析UTC基準時間（PLAYBACK模式）。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - nvmsgconv
  - nvmsgbroker
  - IoT
  - EventMsgMeta
---

# deepstream-test5-app 原始碼解析

> 檔案：`deepstream_test5_app_main.c`（約 56KB）＋ `deepstream_utc.c`（約 4.7KB，UTC 時間解析工具）＋ `deepstream_test5_app.h`。在 [[DS640-SRC-24-DeepstreamApp]]（官方參考應用）的設定檔驅動架構基礎上，**加入 `nvmsgconv`／`nvmsgbroker` 兩個 IoT 雲端訊息外掛**，示範如何把推論結果轉換成標準 DeepStream Schema（JSON／Protobuf）並透過協定轉接器（Kafka／Azure IoT／AMQP 等）送往雲端。

相關筆記：[[DS640-SRC-24-DeepstreamApp]]、[[DS640-SRC-04-Test4]]、[[DS640-SRC-20-AudioApp]]

## 一、管線拓樸（在 deepstream-app 架構上附加訊息鏈）

```
...(pgie→tracker→sgie 等同 deepstream-app)... → [msg generation probe] → nvmsgconv → nvmsgbroker
```
`nvmsgconv` 讀取 buffer 中的 `NVDS_EVENT_MSG_META` 產生「DeepStream Schema」JSON/Protobuf payload，掛成 `NVDS_META_PAYLOAD` 型別附加到 buffer；`nvmsgbroker` 再從 buffer 取出該 payload，用對應協定轉接器 API 送到雲端伺服器——兩個外掛分工明確：**`nvmsgconv` 負責格式轉換，`nvmsgbroker` 負責實際傳輸**。

## 二、程式碼功能分類

### 1. 三種訊息負載格式（Schema 版本選擇）

由設定檔 `[sink]` 群組的 `msg-conv-payload-type` 控制：`PAYLOAD_DEEPSTREAM`（預設，每物件獨立 payload）、`PAYLOAD_DEEPSTREAM_MINIMAL`（多物件合併，降低訊息數量）、`PAYLOAD_DEEPSTREAM_PROTOBUF`（Protobuf 二進位編碼，體積更小）。

### 2. `extMsg`/`extMsgSize`——自訂物件欄位的擴充機制

```c
msg_meta->extMsg = custom_obj_ptr;
msg_meta->extMsgSize = sizeof(CustomObjStruct);
```
若自訂結構內含不能單純用 memcpy 複製的欄位，使用者必須額外提供 copy/free 函式對（與 [[DS640-SRC-20-AudioApp]]／[[DS640-SRC-04-Test4]] 的 `meta_copy_func`/`meta_free_func` 樣板相同），確保 meta 在 pipeline 元件間複製與釋放時能正確處理這些深層欄位。

### 3. `extract_utc_from_uri`——從檔名反解析 UTC 時間戳

```c
strptime((const char*)utc_string, "%m_%d_%Y_%I_%M_%S_%p", &utc_tmbroken);
utc_timespec.tv_sec = timegm(&utc_tmbroken);
```
這是 `-p 1`（PLAYBACK 模式）的核心：錄影裝置把拍攝時間（含時區偏移）編碼進檔名，程式解析出毫秒與時區偏移、疊加回 `timegm()` 算出的無時區時間戳，得出真正的 UTC 錄製時間。`timegm()`（而非 `mktime()`）的選用確保轉換過程完全不受執行環境本地時區影響。

### 4. `-p`（PLAYBACK）旗標的雙重語意

- `-p 0`：適用 RTSP 直播來源，UTC 基準時間來自 RTSP 串流的 RTCP Sender Report（與 [[DS640-SRC-20-AudioApp]] 的 `playback_utc=FALSE` 分支相同邏輯）。
- `-p 1`：適用錄影檔，UTC 基準時間改用檔名反解析機制；若檔名不含編碼時間戳，退回使用系統目前時間並印出警告。

### 5. IoT 協定轉接器的設定分工

`nvmsgbroker` 支援 Kafka、Azure IoT、AMQP 等協定，設定檔以 `msg-broker-conn-str` 指定實際伺服器端點，協定差異完全封裝在對應的 protocol adaptor 動態函式庫中。

## 三、與其他範例的關係

- `NvDsEventMsgMeta`/`extMsg` copy-free 樣板與 RFC 3339 時間字串格式化同 [[DS640-SRC-04-Test4]]、[[DS640-SRC-20-AudioApp]]。
- apps-common 完整元件組裝架構見 [[DS640-SRC-24-DeepstreamApp]]。

## 相關筆記

- [[DS640-SRC-24-DeepstreamApp]]
- [[DS640-SRC-04-Test4]]
- [[DS640-SRC-20-AudioApp]]
