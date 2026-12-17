---
title: DeepStream 7.1 Service Maker 插件原始碼解析 - resnet_tensor_parser
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/modules/resnet_tensor_parser/resnet_tensor_parser.cpp
author: NVIDIA
published:
created: 2026-12-11
description: resnet_tensor_parser 原始碼解析：自訂Tensor後處理probe，呼叫NvDsInferParseCustomResnet解析輸出張量並用DBSCAN分群產生物件框
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/modules
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - BufferProbe
  - TensorRT
  - DBSCAN
---

# resnet_tensor_parser 原始碼解析

> 檔案：`resnet_tensor_parser.cpp`＋`resnet_tensor_parser.hpp`。本系列中邏輯最複雜的模組：當 `nvinfer` 設定為「只輸出原始張量、不做內建後處理」（`output-tensor-meta=1`）時，需要一個自訂的 `BufferProbe` 來解析張量並自行產生物件框——這正是此模組示範的 Resnet 物件偵測器後處理流程，與傳統 DeepStream `nvdsinfer_custom_impl` 外掛（如 [[DS710-SRC-05-FasterRCNN]] 系列使用的 custom parser `.so`）在概念上對應，只是改用 Service Maker 的 probe 機制掛載，而不是透過 `nvinfer` 設定檔的 `parse-bbox-func-name` 指定。

## 一、屬性：模型與串流的尺寸/類別數設定

```cpp
DS_CUSTOM_FACTORY_DEFINE_PARAM(network-width, integer, ..., 960)
DS_CUSTOM_FACTORY_DEFINE_PARAM(network-height, integer, ..., 544)
DS_CUSTOM_FACTORY_DEFINE_PARAM(stream-width, integer, ..., 960)
DS_CUSTOM_FACTORY_DEFINE_PARAM(stream-height, integer, ..., 544)
DS_CUSTOM_FACTORY_DEFINE_PARAM(num-classes, integer, ..., 4)
```
五個整數屬性：神經網路輸入解析度（`network-width/height`）與 `nvstreammux` 輸出解析度（`stream-width/height`）分開設定，是因為推論模型的輸入尺寸與顯示串流尺寸通常不同，偵測框座標需要依兩者比例縮放回顯示座標（見下方 `scalers`）；`num-classes` 決定後續依類別分組的容器大小。

## 二、`TensorMetaParser`——解析＋分群＋產生物件框的三段式流程

```cpp
class TensorMetaParser : public BufferProbe::IBatchMetadataOperator {
 public:
  TensorMetaParser() { dbscan_ = NvDsInferDBScanCreate(); }
  virtual ~TensorMetaParser() { NvDsInferDBScanDestroy(dbscan_); }
  virtual probeReturn handleData(BufferProbe &probe, BatchMetadata &data) {
    ...
    frame_meta.iterate([&](const UserMetadata& user_meta) {
      UserMetadataTemplate<NvDsInferTensorMeta, NVDSINFER_TENSOR_OUTPUT_META> tensor_meta = user_meta;
      ...
      NvDsInferParseCustomResnet(outputLayersInfo, networkInfo, detectionParams, objectList);
      ...
      NvDsInferDBScanCluster(dbscan_, &clusteringParams, objArray, &numObjects);
      ...
      ObjectMetadata object_meta;
      if (data.acquire(object_meta)) { ... frame_meta.append(object_meta); }
    }, NVDSINFER_TENSOR_OUTPUT_META);
  }
 protected:
  NvDsInferDBScan* dbscan_;
};
```

### 1. 建構子/解構子管理 DBSCAN 狀態

`NvDsInferDBScanCreate()`/`NvDsInferDBScanDestroy()` 在物件生命週期內配對呼叫一次，避免每幀重複配置分群演算法的內部狀態——這是 Service Maker 把「跨多次 `handleData()` 呼叫持續存在的資源」交給 C++ 物件生命週期管理（RAII 風格）的典型做法，而非像傳統 C API 寫法般把狀態塞進全域變數或 `AppCtx`。

### 2. `UserMetadataTemplate<T, meta_type>`——型別安全的 user meta 轉型

```cpp
frame_meta.iterate([&](const UserMetadata& user_meta) {
  UserMetadataTemplate<NvDsInferTensorMeta, NVDSINFER_TENSOR_OUTPUT_META> tensor_meta = user_meta;
  NvDsInferTensorMeta& output_tensor = tensor_meta.get();
  ...
}, NVDSINFER_TENSOR_OUTPUT_META);
```
`FrameMetadata::iterate()` 帶入一個 lambda 搭配 `meta_type` 篩選條件（`NVDSINFER_TENSOR_OUTPUT_META`），只走訪該幀上型別符合的 user meta（對應傳統 API 手動比對 `user_meta->base_meta.meta_type == NVDSINFER_TENSOR_OUTPUT_META` 再 `static_cast` 的樣板程式碼），`UserMetadataTemplate<T, meta_type>` 把「型別標籤比對＋底層資料轉型」兩步驟合併成一個泛型包裝類別，取出後即為原始的 `NvDsInferTensorMeta`（與 `nvinfer` 設定 `output-tensor-meta=1` 時附掛在幀上的張量結構完全相同）。

### 3. `NvDsInferParseCustomResnet`——與傳統 custom parser `.so` 相同的函式簽名

```cpp
extern "C" bool NvDsInferParseCustomResnet(
    std::vector<NvDsInferLayerInfo> const &outputLayersInfo,
    NvDsInferNetworkInfo const &networkInfo,
    NvDsInferParseDetectionParams const &detectionParams,
    std::vector<NvDsInferObjectDetectionInfo> &objectList);
```
這個函式簽名與傳統 `nvdsinfer_custom_impl.h` 定義的 `NvDsInferParseCustomFunc` 完全相同（即 `nvinfer` 設定檔 `parse-bbox-func-name` 所指定的外部解析函式類型），代表 Service Maker 的 `resnet_tensor_parser` 模組其實是把一個傳統 custom-parser `.so` 包裝進了 `BufferProbe` 的 `handleData()` 呼叫路徑中，讓使用者可以直接在 Service Maker Pipeline 裡掛載解析邏輯，而不需要額外設定 `nvinfer` 的 `parse-bbox-func-name`/`custom-lib-path`。

### 4. DBSCAN 依類別分群去除重複框

```cpp
std::vector<std::vector<NvDsInferObjectDetectionInfo>> perClassObjectList(n_classes);
for (auto & obj : objectList) perClassObjectList[obj.classId].emplace_back(obj);
for (unsigned int c = 0; c < perClassObjectList.size(); c++) {
  NvDsInferDBScanCluster(dbscan_, &clusteringParams, objArray, &numObjects);
  perClassObjectList[c].resize(numObjects);
  ...
}
```
先把原始解析出的候選框依 `classId` 分組，再對每一組**各自**呼叫 `NvDsInferDBScanCluster()`（一次只分群同類別的框，避免不同類別的框被誤合併），`clusteringParams`（`enableATHRFilter`/`thresholdATHR`/`eps`/`minBoxes`/`minScore`）控制群集合併的距離門檻與最小信心值，概念與傳統 Resnet 偵測器（如 TrafficCamNet）常用的 DBSCAN 後處理完全一致。

### 5. 座標縮放：模型輸入解析度 → 顯示串流解析度

```cpp
float scalers[] = {(float)stream_width/network_width, (float)stream_height/network_height};
...
object_meta.setRectParams(
  NvOSD_RectParams{objArray[i].left*scalers[0], objArray[i].top*scalers[1],
                   objArray[i].width*scalers[0], objArray[i].height*scalers[1], 1, ...});
```
推論模型輸出的偵測框座標是以 `network-width`×`network-height`（例如 960×544）為基準，若 `nvstreammux` 輸出解析度（`stream-width`×`stream-height`）與模型輸入解析度不同，需要依比例縮放回顯示座標——這正是 `network-*`/`stream-*` 兩組屬性分開設計的原因。

## 三、與其他模組/範例的關係

- custom parser 函式簽名與目的對照傳統 `nvdsinfer_custom_impl` 外掛機制（[[DS710-SRC-05-FasterRCNN]] 一類範例）。
- `UserMetadataTemplate<T, meta_type>` 的型別安全 user meta 存取模式，與 [[DS710-SM-MOD-01-AddMessageMetaProbe]] 的 `EventMessageUserMetadata`、[[DS710-SM-MOD-02-KittiDumpProbe]] 的物件 metadata 存取同屬 Service Maker Metadata API 家族。

## 相關筆記

- [[DS710-SM-MOD-01-AddMessageMetaProbe]]
- [[DS710-SM-MOD-02-KittiDumpProbe]]
