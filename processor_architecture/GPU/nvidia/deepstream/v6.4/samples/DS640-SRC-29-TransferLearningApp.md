---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-transfer-learning-app
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-transfer-learning-app/deepstream_transfer_learning_app_main.cpp
author: NVIDIA
published:
created: 2026-12-12
description: deepstream-transfer-learning-app 原始碼解析：依信心值區間/框尺寸篩選偵測結果，Producer/Consumer+ConcurrentQueue非同步落盤影像與CSV/JSON/KITTI標註，capture_time_rules時段限流做再訓練資料蒐集。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - ActiveLearning
  - ProducerConsumer
  - DataCollection
---

# deepstream-transfer-learning-app 原始碼解析

> 檔案：`deepstream_transfer_learning_app_main.cpp`（約 38.4KB）＋ `image_meta_producer.cpp/h`＋ `image_meta_consumer.cpp/h`＋ `capture_time_rules.cpp/h`＋ `concurrent_queue.h`。目的明確：**蒐集落在特定信心值區間的偵測結果（影像＋標註），供日後重新訓練模型使用**——這是一支「主動學習／資料蒐集」範例，刻意挑選**模型最不確定**的樣本（既非高信心的簡單樣本，也非低信心的雜訊，而是中間模糊地帶）存檔，是機器學習 pipeline 中常見的 hard-example mining 策略。

相關筆記：[[DS640-SRC-18-InferTensorMetaTest]]

## 一、Producer/Consumer 非同步架構——避免落盤 I/O 阻塞 GStreamer 主執行緒

```cpp
template <typename T>
class ConcurrentQueue {              // mutex 保護的簡易執行緒安全佇列
  void push(const T &elm);
  T pop();
  bool is_empty();
};
class ImageMetaProducer {            // 在 GStreamer buffer probe（主執行緒）中呼叫
  bool stack_obj_data(IPData &data);
  void send_and_flush_obj_data();
  std::string make_csv_data/make_json_data/make_kitti_data(const IPData&);
};
```
`ImageMetaProducer` 運作在 GStreamer buffer probe 的呼叫路徑上（必須快速返回，不能阻塞管線），只負責「篩選＋格式化成字串」；真正的檔案寫入交給 `ImageMetaConsumer`，兩者之間用 `ConcurrentQueue` 傳遞資料——這是標準的 **Producer-Consumer 模式**，避免檔案寫入延遲拖慢即時視訊處理的主路徑。

## 二、程式碼功能分類

### 1. 信心值區間與框尺寸雙重篩選（`min/max-confidence`、`min-box-width/height`）

```ini
min-confidence=0.9
max-confidence=1.0
min-box-width=5
min-box-height=5
```
信心值邊界為**不包含**（non-inclusive），即只挑選 `min-confidence < confidence < max-confidence` 區間的偵測框，搭配 `min-box-width`/`min-box-height`（**包含**）排除過小、可能是雜訊的框。

### 2. `frame-to-skip-rules-path`（`capture_time_rules.cpp`）——依時段動態調整存檔頻率的 CSV 規則表

```
<a_hour>:<a_minute>,<b_hour>:<b_minute>,<c_hour>:<c_minute>:<c_second>
9:00,13:00,0:12:00
11:00,14:00,2:00:00
```
每行規則定義「時段 a→b 之間，兩次存檔的最短間隔為 c」，規則**由上而下依序比對，第一個命中的規則生效**；若當下時間不落在任何規則區間，則退回用設定檔的 `second-to-skip-interval` 全域預設值，讓使用者可依「尖峰時段多蒐集樣本、離峰時段降低存檔頻率」的策略自訂資料蒐集節奏。

### 3. 三種輸出格式並行——CSV／JSON／KITTI

`make_csv_data`／`make_json_data`／`make_kitti_data` 三個函式各自把同一份 `IPData` 轉換成不同標註格式字串，**KITTI 格式**是電腦視覺界物件偵測資料集的標準標註格式之一，讓蒐集到的樣本可以直接匯入慣用 KITTI 格式的訓練框架。

### 4. 三個輸出目錄的職責分工（`images`/`images_cropped`/`labels`）

`output-folder-path` 下會自動建立 `images`（存整張畫面）、`images_cropped`（只存裁切出的物件框區域）、`labels`（對應標註檔）三個子目錄，以及合併索引用的 `metadata.{json,csv}` 檔案。

## 三、與其他範例的關係

- 信心值篩選所依據的 `NvDsObjectMeta.confidence` 欄位來源與 [[DS640-SRC-18-InferTensorMetaTest]] 的後處理分類邏輯同屬 `nvinfer` 推論結果的標準輸出。

## 相關筆記

- [[DS640-SRC-18-InferTensorMetaTest]]
