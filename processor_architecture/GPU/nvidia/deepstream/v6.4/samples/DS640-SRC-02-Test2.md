---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-test2
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-test2/deepstream_test2_app.c
author: NVIDIA
published:
created: 2026-12-12
description: deepstream-test2 原始碼解析：在 test1 基礎上串接 nvtracker 與兩個 SGIE（次級分類器），並手動以 GKeyFile 解析 tracker 設定檔。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - GStreamer
  - nvtracker
  - test2
---

# deepstream-test2 原始碼解析

> 檔案：`deepstream_test2_app.c`（約 530 行，已核對實際 6.4 原始碼，與 7.1 版本邏輯一致）。在 [[DS640-SRC-01-Test1]] 的基礎上加入 **nvtracker** 物件追蹤與 **兩層次級推論（SGIE）**，示範多模型串接分類的管線寫法。

相關筆記：[[DS640-SRC-01-Test1]]、[[DS640-PG-Gst-nvtracker]]、[[DS640-PG-Gst-nvinfer]]

## 一、管線拓樸

```
filesrc → h264parse → nvv4l2decoder → nvstreammux(batch=1)
  → nvinfer(pgie, 4類偵測) → nvtracker → nvinfer(sgie1, 車廠20類)
  → nvinfer(sgie2, 車型6類) → nvvideoconvert → nvdsosd → sink
```

`pgie` 偵測出 Vehicle/TwoWheeler/Person/RoadSign 後，`nvtracker` 賦予追蹤 ID，再由 `sgie1`（車廠：Acura/Audi/BMW...20 種）、`sgie2`（車型：coupe/sedan/suv...6 種）依序對已偵測的物件做二次分類推論（Secondary GIE 只對 `pgie` 框出的 ROI 做推論，不重新偵測整張畫面）。

## 二、程式碼功能分類

### 1. `CREATE_GIE_INSTANCE` 巨集：三組推論元件共用的建立邏輯

```c
#define CREATE_GIE_INSTANCE(element, type, name) \
  if ((type) == NVDS_GIE_PLUGIN_INFER_SERVER) { \
    element = gst_element_factory_make ("nvinferserver", name); \
  } else { \
    element = gst_element_factory_make ("nvinfer", name); \
  }
```
`pgie`、`sgie1`、`sgie2` 各自有獨立的 `NvDsGieType`（分別由 YAML 的 `primary-gie`、`secondary-gie1`、`secondary-gie2` 群組解析），允許每一層推論各自選擇用 `nvinfer` 或 `nvinferserver`（例如 PGIE 走 TensorRT 本地、SGIE 走 Triton，混合部署）。

### 2. `set_tracker_properties` + `get_absolute_file_path`：手動 Key-Value 設定檔解析

這是本範例與 test1 最大的架構差異——**tracker 設定不是走 `nvds_yml_parser`，而是手寫 GLib `GKeyFile` INI 解析**（僅限 `.h264` 模式）：

1. `g_key_file_load_from_file()` 載入 `dstest2_tracker_config.txt`（INI 格式，`[tracker]` 群組）。
2. `g_key_file_get_keys()` 取出所有 key，逐一比對：
   - `tracker-width` / `tracker-height`：整數，直接 `g_object_set()`。
   - `gpu-id`：整數。
   - `ll-config-file` / `ll-lib-file`（低階追蹤演算法的設定檔與 `.so` 路徑）：呼叫 `get_absolute_file_path()` 轉絕對路徑。
3. `get_absolute_file_path()` 邏輯：若 `file_path` 已是絕對路徑（開頭 `/`）直接回傳；否則以 `realpath()` 解出設定檔本身所在目錄，用 `g_strrstr()` 找最後一個 `/` 截斷，再 `g_strconcat()` 拼出「設定檔目錄 + 相對路徑」的絕對路徑——因為 tracker 的底層 `.so`（如 NvDCF/NvDeepSORT）與其設定檔必須用絕對路徑載入，不能依賴執行時的工作目錄。
4. `CHECK_ERROR` 巨集搭配 `goto done`，統一處理 `GError` 並在失敗時提早跳出但仍釋放資源（`g_strfreev(keys)`）。

> YAML 模式則簡化為一行：`nvds_parse_tracker(nvtracker, argv[1], "tracker")`，由官方 parser 內建完成上述絕對路徑轉換，手動解析僅用於 `.h264` 直接命令列模式。

### 3. `osd_sink_pad_buffer_probe`

與 test1 完全相同的邏輯（統計 vehicle/person 數量、疊加文字），因為本範例的重點在管線串接而非 Metadata 加工；SGIE 分類結果（車廠、車型字串）本範例**未在畫面疊字顯示**，僅附加在 `NvDsClassifierMeta` 中，供下游（如訊息轉送）使用。

### 4. 管線建立與連結

```c
gst_bin_add_many(..., source, h264parser, decoder, streammux, pgie, nvtracker,
                  sgie1, sgie2, nvvidconv, nvosd, sink, NULL);
...
gst_element_link_many(streammux, pgie, nvtracker, sgie1, sgie2, nvvidconv, nvosd, sink, NULL);
```
`nvstreammux` 的 sink pad 仍需 `gst_element_request_pad_simple()` 動態要求，與 `decoder` 的 `src` 手動 `gst_pad_link()`，其餘走 `gst_element_link_many()`。

## 三、與其他範例的關係

- 承接 [[DS640-SRC-01-Test1]] 的基本骨架。
- `nvtracker` 的追蹤 ID 機制、低階演算法插件（NvDCF 等）細節請見 [[DS640-PG-Gst-nvtracker]]。

## 相關筆記

- [[DS640-SRC-01-Test1]] / [[DS640-SRC-03-Test3]]
- [[DS640-PG-Gst-nvtracker]] / [[DS640-PG-Gst-nvinfer]]
