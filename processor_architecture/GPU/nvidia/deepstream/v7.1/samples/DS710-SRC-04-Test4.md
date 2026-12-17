---
title: DeepStream 7.1 Sample App 原始碼解析 - deepstream-test4
source: /opt/nvidia/deepstream/deepstream-7.1/sources/apps/sample_apps/deepstream-test4/deepstream_test4_app.c
author: NVIDIA
published:
created: 2026-12-11
description: deepstream-test4 原始碼解析：nvmsgconv/nvmsgbroker 雲端訊息發送、tee 分流、自訂 EventMsgMeta/NvDsObjEncCtx 物件截圖編碼與 copy/free 回呼機制。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/samples
tags:
  - DeepStream
  - deepstream-7.1
  - sample-code
  - IoT
  - nvmsgbroker
  - test4
---

# deepstream-test4 原始碼解析

> 檔案：`deepstream_test4_app.c` + `deepstream_test4_yml_parse.cpp/.h`（約 1020 行）。示範 DeepStream 的 **IoT / 雲端訊息發送**（Smart Record 之外的另一條雲端整合路徑）：如何自訂 Metadata、產生 JSON/Protobuf payload 並透過訊息代理（Kafka/MQTT/AMQP/Azure 等）送出，並額外示範物件截圖 Base64 編碼。

## 一、管線拓樸

```
filesrc → h264parse → nvv4l2decoder → nvstreammux(batch=1) → pgie → nvvideoconvert → nvdsosd → tee ──┐
                                                                                                        ├→ queue2 → sink（畫面渲染）
                                                                                                        └→ queue1 → nvmsgconv → nvmsgbroker（雲端發送）
```

`tee` 元件將單一串流分流成兩條平行路徑：一條照常渲染顯示，另一條走 `nvmsgconv`（Metadata → JSON/Protobuf payload）→ `nvmsgbroker`（透過 adaptor `.so` 送到 Kafka 等後端）。

## 二、程式碼功能分類

### 1. 命令列參數：`GOptionEntry` 取代單純 argv

與 test1~3 不同，test4 使用 GLib 的 `GOptionContext`/`GOptionGroup` 解析具名參數（`--cfg-file`、`-i/--input-file`、`-t/--topic`、`--conn-str`、`-p/--proto-lib`、`-s/--schema`、`--msg2p-meta`、`--frame-interval`、`--no-display`），同時仍支援「直接丟一個 `.yml`」的簡化模式（`IS_YAML(argv[1])`）。

### 2. `NvDsEventMsgMeta` 的建立與生命週期管理（copy/free 回呼）

這是本篇**最核心**的機制——DeepStream 的 Metadata 系統要求任何掛在 Buffer 上的自訂 User Meta，都必須提供 **深拷貝（copy_func）** 與 **釋放（release_func）** 兩個回呼，因為同一份 Metadata 可能在 batch 處理過程中被複製到多個下游分支（這裡就是 `tee` 分流後，`msgconv` 與渲染路徑各自需要一份）：

```c
static gpointer meta_copy_func (gpointer data, gpointer user_data) {
  NvDsEventMsgMeta *dstMeta = g_memdup2(srcMeta, sizeof(NvDsEventMsgMeta));
  if (srcMeta->ts) dstMeta->ts = g_strdup(srcMeta->ts);          // 字串欄位需各自深拷貝
  if (srcMeta->sensorStr) dstMeta->sensorStr = g_strdup(srcMeta->sensorStr);
  if (srcMeta->objectId) dstMeta->objectId = g_strdup(srcMeta->objectId);
  if (srcMeta->extMsgSize > 0) {                                  // extMsg 是 void*，依 objType 轉型深拷貝
    if (srcMeta->objType == NVDS_OBJECT_TYPE_VEHICLE) { ... }
    else if (srcMeta->objType == NVDS_OBJECT_TYPE_PERSON) { ... }
  }
  return dstMeta;
}
static void meta_free_func (gpointer data, gpointer user_data) {
  g_free(srcMeta->ts); g_free(srcMeta->sensorStr); ...
  // 依 objType 釋放 extMsg 內每個 g_strdup 出來的欄位，最後釋放 extMsg 本身與 user_meta_data
}
```
`g_memdup2` 先做淺拷貝（結構體本身），再對結構體內每個指標欄位（字串、`objSignature.signature`、`extMsg`）手動 `g_strdup`/`g_memdup2` 做深拷貝；`meta_free_func` 則是鏡像地逐欄位釋放，**順序與配對必須與 copy 完全對稱**，否則會記憶體洩漏或 double-free。

### 3. `generate_event_msg_meta` + `generate_vehicle_meta`/`generate_person_meta`：假資料產生器

```c
if (class_id == PGIE_CLASS_ID_VEHICLE) {
  meta->objType = NVDS_OBJECT_TYPE_VEHICLE;
  NvDsVehicleObject *obj = g_malloc0(sizeof(NvDsVehicleObject));
  generate_vehicle_meta(obj);   // 寫死 "sedan"/"blue"/"Bugatti"/"XX1234" 等範例值
  meta->extMsg = obj;
}
```
範例註解明確說明：**真實專案中這些欄位應該由實際的車牌辨識 / 分類模型產生**，這裡只是示範「如何把自訂結構掛進 `NvDsEventMsgMeta.extMsg`，並在 `nvmsgconv.cpp` 對應解析」的資料流，`objType` 是 payload library 判斷要用哪個 struct 反序列化的依據。

### 4. 兩種 OSD-sink-pad 探針（兩種訊息產生策略互斥）

- **`osd_sink_pad_buffer_metadata_probe`**（`msg2p_meta == 0`，預設）：走「結構化 `NvDsEventMsgMeta`」路徑——每 `frame_interval`（預設 30）幀對第一個物件產生一筆事件，掛 `meta_type = NVDS_EVENT_MSG_META`，交給 `nvmsgconv` 轉成 Full/Minimal/Protobuf schema。
- **`osd_sink_pad_buffer_image_probe`**（`msg2p_meta == 1`）：走「自訂二進位 Blob」路徑——從 `obj_meta->obj_user_meta_list` 找出 `NVDS_CROP_IMAGE_META`（即下方 `pgie_src_pad_buffer_probe` 編碼出的 JPEG），用 `g_base64_encode()` 轉成字串，拼成固定格式 `"image;jpg;<width>x<height>;<timestamp>;<base64>;"`，掛成 `NVDS_CUSTOM_MSG_BLOB` 交給對應的 `meta_copy_func_custom`/`meta_free_func_custom`。
  `#ifdef ENABLE_DUMP_FILE` 區塊示範如何反解 Base64 並寫檔驗證編碼正確性（預設關閉）。

### 5. `pgie_src_pad_buffer_probe`：物件裁切 JPEG 編碼（NvDsObjEncCtx API）

掛在 **pgie 的 src pad**（比 OSD 探針更早，拿到的是原始 `NvBufSurface`）：

```c
gst_buffer_map(buf, &inmap, GST_MAP_READ);
NvBufSurface *ip_surf = (NvBufSurface *) inmap.data;
...
if ((class_id == PERSON || class_id == VEHICLE) && num_rects == 1) {  // 只處理每幀第一個物件
  NvDsObjEncUsrArgs objData = {0};
  objData.saveImg = FALSE;        // 不落地存檔
  objData.attachUsrMeta = TRUE;   // 編碼結果以 User Meta 掛回 obj_meta
  objData.quality = 80;           // JPEG 品質
  nvds_obj_enc_process((NvDsObjEncCtxHandle)ctx, &objData, ip_surf, obj_meta, frame_meta);
}
nvds_obj_enc_finish((NvDsObjEncCtxHandle)ctx);  // 每幀結束必須呼叫，才會把非同步編碼結果真正附加上去
```
`NvDsObjEncCtxHandle` 在 `main()` 用 `nvds_obj_enc_create_context(0)`（GPU 0）建立一次、程式結束 `nvds_obj_enc_destroy_context()` 釋放，是一個跨 buffer 共用、非同步批次提交的 GPU JPEG 編碼器 context（內部用 nvJPEG），`nvds_obj_enc_finish()` 類似 flush，確保編碼結果在該 buffer 處理完前就緒。

### 6. `tee` 分流與 Request Pad 管理

```c
tee_msg_pad = gst_element_request_pad_simple(tee, "src_%u");
tee_render_pad = gst_element_request_pad_simple(tee, "src_%u");
gst_pad_link(tee_msg_pad, sink_pad_of_queue1);     // → msgconv → msgbroker
gst_pad_link(tee_render_pad, sink_pad_of_queue2);  // → sink
...
// 程式結束清理：
gst_element_release_request_pad(tee, tee_msg_pad);
gst_element_release_request_pad(tee, tee_render_pad);
```
`tee` 的 `src_%u` 是 **Request Pad**（需動態要求/釋放，不同於 `nvstreammux` 的固定命名規則但原理相同），兩條下游各自接一個 `queue` 做緩衝解耦，避免訊息發送的網路延遲回壓影響畫面渲染。

### 7. YAML 模式的額外欄位：`ds_test4_parse_meta_type`

`deepstream_test4_yml_parse.cpp` 額外定義 `ds_test4_parse_meta_type()`，從 YAML 的 `msgconv` 群組讀出自訂欄位決定 `msg2p_meta`（走 EventMsgMeta 還是 Custom Blob 分支），是官方 `nvds_yml_parser` 標準欄位之外、此範例自行擴充的解析函式。

## 三、與其他範例的關係

- `nvmsgconv`/`nvmsgbroker` 的 schema 與 adaptor 細節見 [[DS710-PG-Gst-nvmsgconv]]、[[DS710-PG-Gst-nvmsgbroker]]。
- 物件截圖編碼（`NvDsObjEncCtx`）也是 [[DS710-SRC-05-Test5]]（Smart Record）與 `deepstream-image-meta-test` 會用到的共用 API。

## 相關筆記

- [[DS710-SRC-03-Test3]] / [[DS710-SA-04-test5]]
- [[DS710-PG-Gst-nvmsgconv]] / [[DS710-PG-Gst-nvmsgbroker]]
