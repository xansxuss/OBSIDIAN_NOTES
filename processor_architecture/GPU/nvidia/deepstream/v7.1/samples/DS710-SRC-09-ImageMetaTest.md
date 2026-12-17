---
title: DeepStream 7.1 Sample App 原始碼解析 - deepstream-image-meta-test
source: /opt/nvidia/deepstream/deepstream-7.1/sources/apps/sample_apps/deepstream-image-meta-test/deepstream_image_meta_test.c
author: NVIDIA
published:
created: 2026-12-11
description: deepstream-image-meta-test 原始碼解析：NvDsObjEncCtx 完整示範，整幀與單一物件裁切 JPEG 編碼、NVDS_CROP_IMAGE_META 讀取落地寫檔、多 GPU gpu-id 傳遞鏈。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/samples
tags:
  - DeepStream
  - deepstream-7.1
  - sample-code
  - NvDsObjEncCtx
  - image-meta
  - multi-gpu
---

# deepstream-image-meta-test 原始碼解析

> 檔案：`deepstream_image_meta_test.c`（約 697 行）。本篇是 **`nvds_obj_enc_process`（物件/整幀 JPEG 編碼）API 最完整的教學範例**——涵蓋「整幀編碼」與「單一物件裁切編碼」兩種用法，並示範如何從 `NVDS_CROP_IMAGE_META` 讀出編碼結果落地寫檔，另外示範多 GPU 指定（`gpu-id`）如何沿著動態建立的子元件鏈傳遞下去。

## 一、管線拓樸

```
source-bin-00..0N (uridecodebin) → nvstreammux → pgie(src pad 探針: 編碼) → nvmultistreamtiler
  → nvvideoconvert → nvdsosd(sink pad 探針: 讀取編碼結果寫檔) → sink
```

## 二、程式碼功能分類

### 1. `pgie_src_pad_buffer_probe`：整幀 + 單物件兩種編碼路徑

```c
if (frame_count <= 10) {                         // 只示範前 10 幀的「整幀」編碼
  NvDsObjEncUsrArgs frameData = {0};
  frameData.isFrame = 1;                         // 關鍵旗標：編碼整張畫面而非裁切框
  frameData.saveImg = save_img;                  // TRUE：同時落地存檔
  frameData.attachUsrMeta = attach_user_meta;    // TRUE：編碼結果另外掛成 User Meta
  frameData.quality = 80;
  if (calc_enc) frameData.calcEncodeTime = 1;    // 由環境變數 CALCULATE_ENCODE_TIME 控制是否量測編碼耗時
  nvds_obj_enc_process(ctx, &frameData, ip_surf, NULL, frame_meta);  // obj_meta=NULL → 整幀模式
}

for (每個物件) {
  if ((class==PERSON || class==VEHICLE) && num_rects == 1) {  // 示範只編碼每幀第一個物件
    NvDsObjEncUsrArgs objData = {0};
    objData.saveImg = save_img;
    objData.attachUsrMeta = attach_user_meta;
    objData.objNum = num_rects;
    objData.quality = 80;
    nvds_obj_enc_process(ctx, &objData, ip_surf, obj_meta, frame_meta); // obj_meta 非空 → 裁切模式
  }
}
nvds_obj_enc_finish(ctx);   // 每幀結束務必呼叫，flush 非同步編碼佇列
```
`isFrame=1` 與傳入 `obj_meta=NULL` 是「整幀編碼」與「物件裁切編碼」唯一的程式碼差異——同一個 API 透過參數決定輸出整張畫面還是依 `obj_meta->rect_params` 裁切後的子圖。

### 2. `osd_sink_pad_buffer_probe`：讀出 `NVDS_CROP_IMAGE_META` 並寫檔

```c
// 整幀編碼結果：掛在 frame_meta->frame_user_meta_list
NvDsUserMetaList *usrMetaList = frame_meta->frame_user_meta_list;
while (usrMetaList != NULL) {
  if (usrMetaData->base_meta.meta_type == NVDS_CROP_IMAGE_META) {
    NvDsObjEncOutParams *enc_jpeg_image = (NvDsObjEncOutParams*) usrMetaData->user_meta_data;
    file = fopen(fileFrameNameString, "wb");
    fwrite(enc_jpeg_image->outBuffer, sizeof(uint8_t), enc_jpeg_image->outLen, file);  // outBuffer 即編碼好的 JPEG bytes
  }
}

// 物件裁切編碼結果：掛在 obj_meta->obj_user_meta_list（同樣類型 NVDS_CROP_IMAGE_META）
NvDsUserMetaList *usrMetaList = obj_meta->obj_user_meta_list;
...（同樣邏輯，檔名含 frame_number/batch_id/num_rects/obj_label）
```
`NvDsObjEncOutParams` 結構的 `outBuffer`/`outLen` 就是編碼完成的 JPEG 原始 bytes，可直接 `fwrite` 存檔或（如 [[DS710-SRC-04-Test4]]）`g_base64_encode` 後塞進訊息。本範例刻意限制「整幀只存前 10 幀、物件只存前 100 幀」避免範例執行時產生過多檔案。

### 3. 多 GPU：`gpu-id` 沿動態子元件鏈傳遞

```c
static void decodebin_child_added (GstChildProxy *child_proxy, GObject *object, gchar *name, gpointer user_data) {
  if (g_strrstr(name, "decodebin") == name) {
    g_signal_connect(object, "child-added", decodebin_child_added, user_data);  // 遞迴監聽巢狀 decodebin（同 test3）
  }
  if (g_object_class_find_property(G_OBJECT_GET_CLASS(object), "gpu-id")) {
    guint *gpu_id = (guint *) user_data;
    g_object_set(object, "gpu-id", *gpu_id, NULL);   // 只對「真的有 gpu-id 屬性」的子元件設定（如內部的 nvv4l2decoder）
  }
}
```
`g_object_class_find_property()` 先檢查該 GObject 類別是否真的定義了 `"gpu-id"` 屬性才呼叫 `g_object_set()`，避免對不支援的元件（如一般 `qtdemux`）呼叫時產生 GLib 警告；`gpu_id` 以指標形式透過 `user_data` 傳入 signal 回呼，讓整條 `uridecodebin` 內部動態展開的巢狀元件都能統一指定同一張 GPU。管線上其餘固定元件（`nvvidconv`、`nvosd`、`tiler`、`pgie`、`streammux`）也都個別 `g_object_set(..., "gpu-id", gpu_id, NULL)`，確保多 GPU 主機上整條管線跑在使用者指定的那張卡。

### 4. `NvDsObjEncCtxHandle` 的建立與跨 Buffer 共用

```c
NvDsObjEncCtxHandle obj_ctx_handle = nvds_obj_enc_create_context(gpu_id);  // 用指定 GPU 建立一次
gst_pad_add_probe(pgie_src_pad, ..., pgie_src_pad_buffer_probe, (gpointer)obj_ctx_handle, NULL);
gst_pad_add_probe(osd_sink_pad, ..., osd_sink_pad_buffer_probe, (gpointer)obj_ctx_handle, NULL);  // 同一個 ctx 傳給兩個 probe 共用
...
nvds_obj_enc_destroy_context(obj_ctx_handle);  // 程式結束統一釋放
```
與 [[DS710-SRC-04-Test4]] 相同的 context 生命週期模式，但這裡額外示範**同一個 context 控制代碼被傳給兩個不同 pad 的 probe 函式**（一個負責送進編碼佇列，一個負責讀結果），因為 `nvds_obj_enc_process`/`finish` 與讀取 `NVDS_CROP_IMAGE_META` 本質上是非同步生產者/消費者關係，必須共用同一個 context 才能正確對應。

### 5. `CALCULATE_ENCODE_TIME` 環境變數開關

```c
const gchar *calc_enc_str = g_getenv("CALCULATE_ENCODE_TIME");
gboolean calc_enc = !g_strcmp0(calc_enc_str, "yes");
if (calc_enc) frameData.calcEncodeTime = 1;
```
`NvDsObjEncUsrArgs.calcEncodeTime` 開啟後，`nvds_obj_enc_process` 內部會量測並印出該次編碼的耗時，用於效能調校（設定 `CALCULATE_ENCODE_TIME=yes` 即可開啟，不需重新編譯）。

## 三、與其他範例的關係

- `NvDsObjEncCtx` API 的另一個使用範例見 [[DS710-SRC-04-Test4]]（搭配 Base64 編碼送上雲端）。
- 多路來源的 Ghost Pad 樣板與 [[DS710-SRC-03-Test3]] 相同（`cb_newpad` + `decodebin_child_added` 遞迴監聽）。

## 相關筆記

- [[DS710-SRC-04-Test4]] / [[DS710-SRC-08-ImageDecodeTest]] / [[DS710-SRC-03-Test3]]
