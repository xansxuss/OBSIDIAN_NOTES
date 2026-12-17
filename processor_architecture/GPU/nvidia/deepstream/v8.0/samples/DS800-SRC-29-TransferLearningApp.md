---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-transfer-learning-app
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-transfer-learning-app/deepstream_transfer_learning_app_main.cpp
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-transfer-learning-app 原始碼解析：依信心值區間/框尺寸篩選偵測結果，Producer/Consumer+ConcurrentQueue非同步落盤影像與CSV/JSON/KITTI標註，capture_time_rules時段限流做再訓練資料蒐集
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - ActiveLearning
  - ProducerConsumer
  - DataCollection
---

# deepstream-transfer-learning-app 原始碼解析

> 檔案：`deepstream_transfer_learning_app_main.cpp`（約 38.4KB）＋ `image_meta_producer.cpp/h`（約 6.6KB/2.8KB）＋ `image_meta_consumer.cpp/h`（約 12.5KB/9KB）＋ `capture_time_rules.cpp/h`（約 10KB/2.9KB）＋ `concurrent_queue.h`（約 1.4KB）。目的明確寫在 README 第 2 節：**蒐集落在特定信心值區間的偵測結果（影像＋標註），供日後重新訓練模型使用**——這是一支「主動學習／資料蒐集」範例，刻意挑選**模型最不確定**的樣本（既非高信心的簡單樣本，也非低信心的雜訊，而是中間模糊地帶，例如 `min-confidence=0.9 max-confidence=1.0` 以外的區段）存檔，是機器學習 pipeline 中常見的 hard-example mining 策略。

## 一、Producer/Consumer 非同步架構——避免落盤 I/O 阻塞 GStreamer 主執行緒

```cpp
template <typename T>
class ConcurrentQueue {              // mutex 保護的簡易執行緒安全佇列
  void push(const T &elm);
  T pop();
  bool is_empty();
private:
  std::queue<T> queue_;
  std::mutex mutex_;
};
```
```cpp
class ImageMetaProducer {            // 在 GStreamer buffer probe（主執行緒）中呼叫
  bool stack_obj_data(IPData &data);           // 篩選後的物件資料先暫存在記憶體向量
  void send_and_flush_obj_data();              // 轉成 CSV/JSON/KITTI 字串後送給 consumer
  std::string make_csv_data/make_json_data/make_kitti_data(const IPData&);
};
```
`ImageMetaProducer` 運作在 GStreamer buffer probe 的呼叫路徑上（必須快速返回，不能阻塞管線），只負責「篩選＋格式化成字串」；真正的檔案寫入（存圖、存 CSV/JSON/KITTI 標註檔）交給 `ImageMetaConsumer`，兩者之間用 `ConcurrentQueue` 傳遞資料——這是標準的 **Producer-Consumer 模式**：Producer（GStreamer 回呼執行緒）把資料丟進執行緒安全佇列就立刻返回，Consumer（獨立背景執行緒）慢慢從佇列取出資料執行真正耗時的磁碟 I/O，避免檔案寫入延遲拖慢即時視訊處理的主路徑。`IPData` 結構（`confidence`/`class_id`/`video_stream_nb`/`img_height`/`img_width`/`img_top`/`img_left` 等）正是要被序列化成三種輸出格式的資料載體。

## 二、程式碼功能分類

### 1. 信心值區間與框尺寸雙重篩選（`min/max-confidence`、`min-box-width/height`）

```ini
min-confidence=0.9
max-confidence=1.0
min-box-width=5
min-box-height=5
```
README 明確標註信心值邊界為**不包含**（non-inclusive），即只挑選 `min-confidence < confidence < max-confidence` 區間（嚴格介於兩者之間）的偵測框，搭配 `min-box-width`/`min-box-height`（**包含**，inclusive）排除過小、可能是雜訊的框。這組篩選條件讓使用者可以精確鎖定「模型不太確定」的樣本範圍（例如 0.4~0.6 這種模稜兩可的信心值），用於後續人工標註確認或重新訓練，而非無差別存下所有偵測結果。

### 2. `frame-to-skip-rules-path`（`capture_time_rules.cpp`）——依時段動態調整存檔頻率的 CSV 規則表

```
<a_hour>:<a_minute>,<b_hour>:<b_minute>,<c_hour>:<c_minute>:<c_second>
9:00,13:00,0:12:00
11:00,14:00,2:00:00
```
每行規則定義「時段 a→b 之間，兩次存檔的最短間隔為 c」，規則**由上而下依序比對，第一個命中的規則生效**；若當下時間不落在任何規則區間，則退回用設定檔的 `second-to-skip-interval` 全域預設值。README 用具體時間點舉例說明重疊規則的比對結果（例如 11:01 同時落在兩條規則的時間窗內，仍以先比對到的規則為準），這套機制讓使用者可以依「尖峰時段多蒐集樣本、離峰時段降低存檔頻率以節省儲存空間」的策略自訂資料蒐集節奏，且規則以 24 小時為一週期循環套用於多日執行。

### 3. 三種輸出格式並行——CSV／JSON／KITTI

`make_csv_data`／`make_json_data`／`make_kitti_data` 三個函式各自把同一份 `IPData` 轉換成不同標註格式字串：CSV/JSON 供通用資料處理工具讀取，**KITTI 格式**（`make_kitti_save_path()` 另外產生對應路徑）則是電腦視覺界物件偵測資料集的標準標註格式之一（每個物件一行，含類別、2D bbox 座標等欄位），讓蒐集到的樣本可以直接匯入慣用 KITTI 格式的訓練框架或標註校對工具，不需要額外轉檔。

### 4. 三個輸出目錄的職責分工（`images`/`images_cropped`/`labels`）

README 說明 `output-folder-path` 下會自動建立 `images`（`save-img-full-frame=1` 控制，存整張畫面）、`images_cropped`（`save-img-cropped-obj=1` 控制，只存裁切出的物件框區域）、`labels`（對應的標註檔）三個子目錄，以及合併索引用的 `metadata.{json,csv}` 檔案——使用者可依訓練需求選擇只存整幀、只存裁切物件，或兩者都存。

## 三、與其他範例的關係

- Producer/Consumer＋執行緒安全佇列的非同步落盤設計，與 [[DS800-EXT-30-NvDsSample]] 提及的 smart-record（C2D smart record）在「避免耗時 I/O 阻塞管線」的設計精神一致，但本範例針對的是逐幀影像+標註檔案，而非事件觸發的影片片段錄製。
- 信心值篩選所依據的 `NvDsObjectMeta.confidence` 欄位來源與 [[DS800-SRC-18-InferTensorMetaTest]] 的後處理分類邏輯同屬 `nvinfer` 推論結果的標準輸出。

## 相關筆記

- [[DS800-SRC-18-InferTensorMetaTest]]
- [[DS800-EXT-30-NvDsSample]]
