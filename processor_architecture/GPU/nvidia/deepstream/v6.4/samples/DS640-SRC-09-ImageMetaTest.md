---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-image-meta-test
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-image-meta-test/deepstream_image_meta_test.c
author: NVIDIA
published:
created: 2026-12-12
description: deepstream-image-meta-test 原始碼解析：NvDsObjEncCtx完整示範，整幀與單一物件裁切JPEG編碼、NVDS_CROP_IMAGE_META讀取落地寫檔、多GPU gpu-id傳遞鏈。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - NvDsObjEncCtx
  - image-meta
  - multi-gpu
---

# deepstream-image-meta-test 原始碼解析

> 檔案：`deepstream_image_meta_test.c`（約 697 行）。本篇是 **`nvds_obj_enc_process`（物件/整幀 JPEG 編碼）API 最完整的教學範例**——涵蓋「整幀編碼」與「單一物件裁切編碼」兩種用法，並示範如何從 `NVDS_CROP_IMAGE_META` 讀出編碼結果落地寫檔，另外示範多 GPU 指定如何沿動態建立的子元件鏈傳遞下去。

相關筆記：[[DS640-SRC-04-Test4]]、[[DS640-SRC-08-ImageDecodeTest]]、[[DS640-SRC-03-Test3]]

## 一、管線拓樸

```
source-bin-00..0N (uridecodebin) → nvstreammux → pgie(src pad 探針: 編碼) → nvmultistreamtiler
  → nvvideoconvert → nvdsosd(sink pad 探針: 讀取編碼結果寫檔) → sink
```

## 二、程式碼功能分類

### 1. `pgie_src_pad_buffer_probe`：整幀 + 單物件兩種編碼路徑

```c
if (frame_count <= 10) {
  NvDsObjEncUsrArgs frameData = {0};
  frameData.isFrame = 1;                         // 關鍵旗標：編碼整張畫面
  frameData.saveImg = save_img;
  frameData.attachUsrMeta = attach_user_meta;
  frameData.quality = 80;
  nvds_obj_enc_process(ctx, &frameData, ip_surf, NULL, frame_meta);  // obj_meta=NULL → 整幀模式
}
for (每個物件) {
  if ((class==PERSON || class==VEHICLE) && num_rects == 1) {
    objData.objNum = num_rects;
    nvds_obj_enc_process(ctx, &objData, ip_surf, obj_meta, frame_meta); // obj_meta 非空 → 裁切模式
  }
}
nvds_obj_enc_finish(ctx);
```
`isFrame=1` 與傳入 `obj_meta=NULL` 是「整幀編碼」與「物件裁切編碼」唯一的程式碼差異。

### 2. `osd_sink_pad_buffer_probe`：讀出 `NVDS_CROP_IMAGE_META` 並寫檔

整幀結果掛在 `frame_meta->frame_user_meta_list`，物件結果掛在 `obj_meta->obj_user_meta_list`，同樣類型 `NVDS_CROP_IMAGE_META`；`NvDsObjEncOutParams` 的 `outBuffer`/`outLen` 即編碼好的 JPEG bytes，可 `fwrite` 存檔或如 [[DS640-SRC-04-Test4]] `g_base64_encode` 後塞進訊息。

### 3. 多 GPU：`gpu-id` 沿動態子元件鏈傳遞

```c
if (g_object_class_find_property(G_OBJECT_GET_CLASS(object), "gpu-id")) {
  g_object_set(object, "gpu-id", *gpu_id, NULL);
}
```
先檢查該 GObject 類別是否真的定義 `"gpu-id"` 屬性才設定，避免對不支援的元件呼叫產生警告；管線上其餘固定元件也都個別設定 `gpu-id`，確保多 GPU 主機上整條管線跑在指定的那張卡。

### 4. `NvDsObjEncCtxHandle` 的建立與跨 Buffer 共用

同一個 context 控制代碼被傳給兩個不同 pad 的 probe 函式（一個負責送進編碼佇列，一個負責讀結果），因為兩者本質是非同步生產者/消費者關係。

### 5. `CALCULATE_ENCODE_TIME` 環境變數開關

開啟後 `nvds_obj_enc_process` 內部會量測並印出編碼耗時，用於效能調校。

## 三、與其他範例的關係

- `NvDsObjEncCtx` API 的另一個使用範例見 [[DS640-SRC-04-Test4]]（搭配 Base64 編碼送上雲端）。
- 多路來源的 Ghost Pad 樣板與 [[DS640-SRC-03-Test3]] 相同。

## 相關筆記

- [[DS640-SRC-04-Test4]] / [[DS640-SRC-08-ImageDecodeTest]] / [[DS640-SRC-03-Test3]]
