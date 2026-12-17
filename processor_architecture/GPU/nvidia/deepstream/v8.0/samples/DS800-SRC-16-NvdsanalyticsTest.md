---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-nvdsanalytics-test
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-nvdsanalytics-test/deepstream_nvdsanalytics_test.cpp
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-nvdsanalytics-test 原始碼解析：nvdsanalytics 插件的 ROI/LineCrossing/Overcrowding/方向偵測 frame 與 object 層級 metadata 讀取，含可編譯進 deepstream-app 的獨立 meta 解析檔
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - NvDsAnalytics
---

# deepstream-nvdsanalytics-test 原始碼解析

> 檔案：`deepstream_nvdsanalytics_test.cpp`（主程式，約 551 行）＋ `deepstream_nvdsanalytics_meta.cpp`（獨立 meta 解析函式，約 103 行）。在 [[DS800-SRC-03-Test3]] 多路管線基礎上加入 `nvtracker` 與 `nvdsanalytics`，示範 ROI 進出、越線計數、方向偵測、擁擠偵測四類影像分析 metadata 的讀取方式。

## 一、管線拓樸

```
(多路 uridecodebin) → nvstreammux → queue1 → pgie/nvinferserver → queue2
  → nvtracker → queue3 → nvdsanalytics(探針) → queue4 → nvmultistreamtiler
  → queue5 → nvvideoconvert → queue6 → nvdsosd → queue7 → sink
```

每兩個元件之間都插入一個 `queue`（queue1~7），讓各階段可以在獨立執行緒中運作、增加管線吞吐量，這是官方多元件管線（尤其含 tracker/analytics）的標準寫法，與 [[DS800-SRC-01-Test1]]~[[DS800-SRC-03-Test3]] 幾乎不用 queue 的簡化寫法不同。

## 二、程式碼功能分類

### 1. `nvtracker` 設定——指定低階函式庫與設定檔

```c
g_object_set (G_OBJECT (nvtracker),
    "ll-lib-file", "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so",
    "ll-config-file", "../../../../samples/configs/deepstream-app/config_tracker_NvDCF_perf.yml",
    "tracker-width", 640, "tracker-height", 480, NULL);
```
`nvdsanalytics` 的越線計數、方向偵測都仰賴「同一物件跨 frame 的穩定 ID」，因此 `nvtracker` 必須接在 `pgie` 之後、`nvdsanalytics` 之前；本例採用 NvDCF 追蹤演算法（`libnvds_nvmultiobjecttracker.so` + `config_tracker_NvDCF_perf.yml`）。詳見 [[DS800-EXT-34-NvDsTracker]]。

### 2. `nvdsanalytics` 設定檔驅動

```c
g_object_set (G_OBJECT (nvdsanalytics), "config-file", "config_nvdsanalytics.txt", NULL);
```
ROI、越線方向、擁擠人數門檻等規則全部定義在 `config_nvdsanalytics.txt`，程式碼本身不寫死任何分析邏輯，只負責載入設定檔與讀取結果 metadata。

### 3. 探針讀取：Frame 層級與 Object 層級兩種 Analytics Meta

```c
// Frame 層級：NvDsAnalyticsFrameMeta（meta_type == NVDS_USER_FRAME_META_NVDSANALYTICS）
for (status : meta->objInROIcnt)   // 各 ROI 內物件數
for (status : meta->objLCCumCnt)   // 各越線方向累計計數
for (status : meta->objLCCurrCnt)  // 本幀越線計數
for (status : meta->ocStatus)      // 各 ROI 是否發生擁擠（bool）

// Object 層級：NvDsAnalyticsObjInfo（meta_type == NVDS_USER_OBJ_META_NVDSANALYTICS）
if (user_meta_data->dirStatus.length())
  g_print ("object %lu moving in %s\n", obj_meta->object_id, user_meta_data->dirStatus.c_str());
```
Frame 層級 meta 掛在 `frame_meta->frame_user_meta_list`，內容是 `std::unordered_map`（`objInROIcnt`/`objLCCumCnt`/`objLCCurrCnt`/`ocStatus`，key 為設定檔中定義的 ROI/Line 名稱）；Object 層級 meta 掛在 `obj_meta->obj_user_meta_list`，記錄該物件目前的移動方向字串（如 `"Up"`/`"Down"`）。兩者都用 `meta_type` 欄位辨識，讀取樣板與 [[DS800-SRC-14-UserMetadataTest]] 的 frame user meta 遍歷方式一致。

### 4. `deepstream_nvdsanalytics_meta.cpp`——可獨立編譯進 deepstream-app 的 meta 解析函式

```cpp
extern "C" void parse_nvdsanalytics_meta_data (NvDsBatchMeta *batch_meta) { ... }
```
把探針內的 metadata 解析邏輯抽成一個 `extern "C"` 獨立函式，供官方參考應用 `deepstream-app`（透過 `Makefile.ds` 重新編譯）直接呼叫，而不需要重寫整支 app——這是「開發一支小範例、再整合進主力應用」的常見模式，與本範例 README 中 `make -f Makefile.ds` 的说明對應。

### 5. `-t inferserver` 下的多來源參數位移

```c
if (is_nvinfer_server) { num_sources = argc - 3; } else { num_sources = argc - 1; }
...
source_bin = create_source_bin (i, argv[i + 3]);  // inferserver 模式：URI 從 argv[3] 開始
```
與單一來源範例（[[DS800-SRC-01-Test1]]）的 `argv[3]` 位移同理，差別在於這裡要處理**多個** URI，因此用 `num_sources = argc - 3` 先扣掉 `-t inferserver` 兩個 token。

## 三、與其他範例的關係

- Tracker 參數詳見 [[DS800-EXT-34-NvDsTracker]]。
- Frame/Object User Meta 的掛載／讀取機制對照 [[DS800-SRC-14-UserMetadataTest]]。
- 多路來源與 tiler 排列樣板同 [[DS800-SRC-03-Test3]]。

## 相關筆記

- [[DS800-SRC-03-Test3]]
- [[DS800-SRC-14-UserMetadataTest]]
- [[DS800-EXT-34-NvDsTracker]]
- [[DS800-EXT-19-NvDsAnalytics]]
