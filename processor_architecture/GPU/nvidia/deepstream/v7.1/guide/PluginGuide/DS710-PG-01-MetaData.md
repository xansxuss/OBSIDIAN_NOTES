---
title: DeepStream 7.1 MetaData in the DeepStream SDK
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_metadata.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream 7.1 metadata 章節：NvDsBatchMeta 階層、存取方式、加入自訂 user meta、在 nvstreammux 上游加入 GstMeta 與 NvDsObjectMeta BBox 欄位差異。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - NvDsBatchMeta
  - metadata
---

# DeepStream 7.1 MetaData in the DeepStream SDK

## 一、NvDsBatchMeta 階層

- 每個 Gst Buffer 的批次 metadata 由 **Gst-nvstreammux 建立**
- 結構：批次 → 幀 → 物件 → 分類器 → 標籤；各層皆可掛 user meta

```
NvDsBatchMeta                     ← nvstreammux 建立
├─ batch_user_meta_list
└─ frame_meta_list ─► NvDsFrameMeta
     ├─ frame_user_meta_list
     ├─ display_meta_list
     └─ obj_meta_list ─► NvDsObjectMeta
          ├─ obj_user_meta_list
          └─ classifier_meta_list ─► NvDsClassifierMeta
               └─ label_info_list ─► NvDsLabelInfo
```

> 影像與音訊共用 `NvDsBatchMeta` 型別；音訊批次 meta 在 nvinferaudio 內形成。

## 二、存取 NvDsBatchMeta

- 遍歷 buffer metadata 找 `NVDS_BATCH_GST_META` 類型，或
- 直接呼叫 `gst_buffer_get_nvds_batch_meta()`（宣告於 `gstnvdsmeta.h`；範例：deepstream-test1）

```c
NvDsBatchMeta *bm = gst_buffer_get_nvds_batch_meta(buf);
for (NvDsMetaList *l = bm->frame_meta_list; l; l = l->next) {
    NvDsFrameMeta *fm = (NvDsFrameMeta *) l->data;
    ...
}
```

## 三、加入 User / Custom Meta（批次 / 幀 / 物件層）

1. `nvds_acquire_user_meta_from_pool()` 取得 `NvDsUserMeta`
2. 設定必要成員：`user_meta_data`、`meta_type`、`copy_func`、`release_func`
3. 以 `nvds_add_user_meta_to_batch` / `_to_frame` / `_to_obj` 掛上

```c
typedef struct { gint count; gchar tag[32]; } MyMeta;

static gpointer my_copy(gpointer data, gpointer user_data) {
    NvDsUserMeta *um = (NvDsUserMeta *) data;
    MyMeta *dst = g_malloc0(sizeof(MyMeta));
    memcpy(dst, um->user_meta_data, sizeof(MyMeta));
    return dst;
}
static void my_release(gpointer data, gpointer user_data) {
    NvDsUserMeta *um = (NvDsUserMeta *) data;
    g_free(um->user_meta_data);
    um->user_meta_data = NULL;
}

NvDsMetaType MY_META = nvds_get_user_meta_type("MYCOMPANY.MYMETA.V1");
NvDsUserMeta *um = nvds_acquire_user_meta_from_pool(batch_meta);
um->user_meta_data = g_malloc0(sizeof(MyMeta));
um->base_meta.meta_type   = MY_META;
um->base_meta.copy_func   = (NvDsMetaCopyFunc) my_copy;
um->base_meta.release_func = (NvDsMetaReleaseFunc) my_release;
nvds_add_user_meta_to_frame(frame_meta, um);
```

範例：`sources/apps/sample_apps/deepstream-user-metadata-test/deepstream_user_metadata_app.c`

## 四、在 nvstreammux 上游加入自訂 Meta

1. 設定 `NvDsMeta` 成員：`copy_func`、`free_func`、`meta_type`、`gst_to_nvds_meta_transform_func`、`gst_to_nvds_meta_release_func`
2. 以 `gst_buffer_add_nvds_meta()` 附加，並設定回傳實例的 `meta_type`
3. nvstreammux 會把它轉成對應 `NvDsFrameMeta` 上的 `NvDsUserMeta`
4. 下游在 `frame_user_meta_list` 中依 `meta_type` 尋找

- **未經 `gst_buffer_add_nvds_meta()` 附加的 GstMeta 不會被轉換**，但仍留在 Gst Buffer 上
- 範例：`sources/apps/sample_apps/deepstream-gst-metadata-test/deepstream_gst_metadata.c`

## 五、NvDsObjectMeta BBox 相關欄位（DS 5.0 GA 起）

| 欄位 | 內容 |
|------|------|
| `detector_bbox_info` | 偵測器輸出的 BBox |
| `tracker_bbox_info` | 追蹤器處理後的 BBox |
| `rect_params` | **最後一個更新它的模組**的 BBox（裁切至幀邊界）；為相容保留，**未來版本將棄用**；OSD 疊加使用 |
| `confidence` | 偵測信心（推論模組設定） |
| `tracker_confidence` | 追蹤信心；無視覺追蹤的追蹤器（IOU、NvSORT、NvDeepSORT）固定 1.0 |

> 實務：要拿「原始偵測框」用 `detector_bbox_info`，要拿「追蹤平滑後框」用 `tracker_bbox_info`，不要只看 `rect_params`。

## 相關筆記

- [[DS710-PG-00-Plugin-Overview]] — 插件總覽
- [[DS800-APIGuide]] — Metadata API 函式詳解
