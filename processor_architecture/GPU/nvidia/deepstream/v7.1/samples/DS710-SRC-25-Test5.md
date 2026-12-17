---
title: DeepStream 7.1 Sample App 原始碼解析 - deepstream-test5
source: /opt/nvidia/deepstream/deepstream-7.1/sources/apps/sample_apps/deepstream-test5/deepstream_test5_app_main.c
author: NVIDIA
published:
created: 2026-12-11
description: deepstream-test5-app 原始碼解析：nvmsgconv/nvmsgbroker雲端IoT訊息串接，NvDsEventMsgMeta/extMsg自訂欄位，從檔名解析UTC基準時間（PLAYBACK模式）
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/samples
tags:
  - DeepStream
  - deepstream-7.1
  - sample-code
  - nvmsgconv
  - nvmsgbroker
  - IoT
  - EventMsgMeta
---

# deepstream-test5-app 原始碼解析

> 檔案：`deepstream_test5_app_main.c`（約 56KB）＋ `deepstream_utc.c`（約 4.7KB，UTC 時間解析工具）＋ `deepstream_test5_app.h`。在 [[DS710-SRC-24-DeepstreamApp]]（官方參考應用）的設定檔驅動架構基礎上，**加入 `nvmsgconv`／`nvmsgbroker` 兩個 IoT 雲端訊息外掛**，示範如何把推論結果轉換成標準 DeepStream Schema（JSON／Protobuf）並透過協定轉接器（Kafka／Azure IoT／AMQP 等）送往雲端。

## 一、管線拓樸（在 deepstream-app 架構上附加訊息鏈）

```
...(pgie→tracker→sgie 等同 deepstream-app)... → [msg generation probe] → nvmsgconv → nvmsgbroker
```
`nvmsgconv` 讀取 buffer 中的 `NVDS_EVENT_MSG_META`（或退而求其次直接讀 `NvDsFrameMeta`/`NvDsObjectMeta`）產生「DeepStream Schema」JSON/Protobuf payload，掛成 `NVDS_META_PAYLOAD` 型別附加到 buffer；`nvmsgbroker` 再從 buffer 取出該 payload，用對應協定轉接器 API 送到雲端伺服器——兩個外掛分工明確：**`nvmsgconv` 負責格式轉換，`nvmsgbroker` 負責實際傳輸**，兩者透過標準 Meta 型別解耦，彼此互不知道對方的實作。

## 二、程式碼功能分類

### 1. 三種訊息負載格式（Schema 版本選擇）

README 列出三種 payload 類型，由設定檔 `[sink]` 群組的 `msg-conv-payload-type` 控制：
- `PAYLOAD_DEEPSTREAM`（預設）：完整 schema，**每個物件各自一份獨立 payload**。
- `PAYLOAD_DEEPSTREAM_MINIMAL`：精簡訊息，**多個物件合併在單一 payload** 內，降低訊息數量。
- `PAYLOAD_DEEPSTREAM_PROTOBUF`：Protobuf 二進位編碼版本，多物件合併，體積比 JSON 更小，適合頻寬受限場景。

### 2. `extMsg`/`extMsgSize`——自訂物件欄位的擴充機制

```c
/* NvDsEventMsgMeta 的標準欄位（如 bbox、confidence、objectId）之外，
 * 若需要附加車輛/人員專屬的自訂結構（如車牌號碼、安全帽偵測結果），
 * 可用 extMsg 指向自訂結構，extMsgSize 標示其大小 */
msg_meta->extMsg = custom_obj_ptr;
msg_meta->extMsgSize = sizeof(CustomObjStruct);
```
README 特別強調：若自訂結構內含**不能單純用 memcpy 複製**的欄位（例如內部有指標、動態配置的字串），使用者必須額外提供 copy/free 函式對（與 [[DS710-SRC-20-AudioApp]]／[[DS710-SRC-04-Test4]] 的 `meta_copy_func`/`meta_free_func` 樣板相同），確保 meta 在 pipeline 元件間（尤其是跨執行緒的 `tee`/`queue`）複製與釋放時能正確處理這些深層欄位，避免 memory leak 或 double-free。

### 3. `extract_utc_from_uri`——從檔名反解析 UTC 時間戳（`deepstream_utc.c`）

```c
/* URI 範例: HWY_20_AND_BRYANT__WB__4_11_2018_4_59_59_485_AM_UTC-07_00.mp4
 *           格式: __M_DD_YYYY_H_MIN_SEC_MSEC_AM/PM_UTC<Offset>.mp4 */
strptime((const char*)utc_string, "%m_%d_%Y_%I_%M_%S_%p", &utc_tmbroken);
utc_timespec.tv_sec = timegm(&utc_tmbroken);     // 以 UTC 無時區偏移的方式轉換
time_ns = GST_TIMESPEC_TO_TIME(utc_timespec) + offset_nsec;  // 再加回 <Offset> 校正真正 UTC
```
這是 `-p 1`（PLAYBACK 模式）的核心：當輸入是錄影檔而非即時 RTSP 串流時，沒有 RTCP Sender Report 可用來推算畫面實際錄製時間，因此設計了一套**檔名編碼慣例**——錄影裝置把拍攝時間（含時區偏移）編碼進檔名，程式用 `strstr` 找到 `__`（起始定界）與 `_UTC`（結束定界）之間的子字串，先用 `extract_ms_from_utc` 挖出毫秒部分並從字串中移除（因為 `strptime` 的 `%S` 格式不支援毫秒），再用 `strptime` 搭配 `%m_%d_%Y_%I_%M_%S_%p`（12 小時制含 AM/PM）解析主體時間，最後用 `extract_offset_from_utc` 解析 `_UTC<±HH_MM>` 後綴並換算成奈秒級偏移量、疊加回 `timegm()` 算出的無時區時間戳，得出真正的 UTC 錄製時間。`timegm()`（而非 `mktime()`）的選用確保轉換過程完全不受執行環境本地時區影響。

### 4. `-p`（PLAYBACK）旗標的雙重語意

- `-p 0`：適用 RTSP 直播來源（設定檔 `type=4`），UTC 基準時間來自 RTSP 串流的 **RTCP Sender Report**（與 [[DS710-SRC-20-AudioApp]] 的 `playback_utc=FALSE` 分支相同邏輯）；若攝影機未送出 RTCP SR，時間戳會以 0 為起點。
- `-p 1`：適用錄影檔／非即時來源，UTC 基準時間改用上述「檔名反解析」機制；若檔名不含編碼時間戳，則退回使用系統目前時間並印出警告。

這兩種模式對應兩種完全不同的「如何得知這支串流真實世界時間」策略，共同點是最終都要填入 `NvDsEventMsgMeta.ts`（RFC 3339 字串，解析樣板同 [[DS710-SRC-20-AudioApp]] 的 `generate_ts_rfc3339_from_ts`）。

### 5. IoT 協定轉接器的設定分工

README 指向 DeepStream Plugin Manual 說明 `nvmsgbroker` 支援的協定清單（Kafka、Azure IoT、AMQP 等），設定檔 `[sink]` 群組以 `type=6` 標記為訊息類型 sink，並透過 `msg-broker-conn-str`（連線字串）指定實際伺服器端點，協定差異完全封裝在對應的 protocol adaptor 動態函式庫中，應用程式本身的程式碼不需因協定不同而改動。

## 三、與其他範例的關係

- `NvDsEventMsgMeta`/`extMsg` copy-free 樣板與 RFC 3339 時間字串格式化同 [[DS710-SRC-04-Test4]]、[[DS710-SRC-20-AudioApp]]。
- apps-common 完整元件組裝架構見 [[DS710-SRC-24-DeepstreamApp]]。
- RTCP Sender Report 時間戳處理分支對照 [[DS710-SRC-20-AudioApp]]。

## 相關筆記

- [[DS710-SRC-24-DeepstreamApp]]
- [[DS710-SRC-04-Test4]]
- [[DS710-SRC-20-AudioApp]]
