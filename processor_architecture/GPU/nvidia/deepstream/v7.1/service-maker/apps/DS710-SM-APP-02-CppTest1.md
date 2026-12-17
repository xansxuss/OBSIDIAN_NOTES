---
title: DeepStream 7.1 Service Maker 應用範例解析 - cpp/deepstream_test1_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/cpp/deepstream_test1_app/deepstream_test1.cpp
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker C++ Pipeline API範例，示範兩種建構方式(YAML設定檔 vs 程式化add/link)與inline BufferProbe/具名factory掛載的物件計數
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - PipelineAPI
  - YAML
---

# cpp/deepstream_test1_app 原始碼解析

> 檔案：`deepstream_test1.cpp`。對應傳統 Test1（單一 `nvinfer` 物件偵測＋計數）範例，但本篇的重點不在偵測邏輯本身，而在示範 Service Maker `Pipeline` API 的**兩種建構方式**：直接讀取 YAML 設定檔，或是用程式碼 `.add()`/`.link()` 逐一建構——兩者可在同一支程式中依命令列參數擇一執行。

## 一、依副檔名分流：YAML 建構 vs 程式化建構

```cpp
std::string file = argv[1];
std::string suffix = "yaml";
if (std::equal(suffix.rbegin(), suffix.rend(), file.rbegin())) {
  Pipeline pipeline("deepstream-test1", file);   // 從 YAML 檔建構整條管線
  ...
} else {
  Pipeline pipeline("deepstream-test1");         // 傳入 H264 檔名，程式化逐一 .add()/.link()
  pipeline.add("filesrc", "src", "location", file)
      ...
}
```
`std::equal(suffix.rbegin(), suffix.rend(), file.rbegin())` 是一種從字串**尾端**比較的慣用寫法（反向迭代器比對後綴，等同檢查 `file` 是否以 `"yaml"` 結尾，但不需要額外呼叫 `substr()`），依此判斷命令列參數是 YAML 設定檔路徑還是原始 H264 檔案路徑——`Pipeline("deepstream-test1", file)` 這個建構子多載直接讀取 YAML 檔案內容，依其描述的元件/連接關係建構整條管線，相當於把 `.add()`/`.link()` 一長串呼叫外部化成一份宣告式設定檔（與傳統 DeepStream `deepstream-app` 讀取 `.txt`/`.yml` 設定檔啟動整個應用程式的精神相同，但範圍限於 Service Maker 自己的 `Pipeline` 描述格式）。

## 二、`pipeline["名稱"]`——YAML 建構後依名稱取出元件並讀寫屬性

```cpp
Pipeline pipeline("deepstream-test1", file);
bool output_tensor_meta = false;
pipeline["infer"].getProperty("output-tensor-meta", output_tensor_meta);
if (output_tensor_meta) {
  unsigned int stream_width = 0, stream_height = 0;
  pipeline["nvstreammux"].getProperty("width", stream_width).getProperty("height", stream_height);
  pipeline["infer"].set("filter-out-class-ids", "0;1;2;3");
  pipeline.attach("infer", "resnet_tensor_parser", "tensor parser", "", "stream-width", (int)stream_width, "stream-height", (int)stream_height);
} else {
  pipeline.attach("infer", new BufferProbe("counter", new ObjectCounter));
}
```
`pipeline["infer"]` 多載了 `operator[]`，依元件名稱（YAML 設定檔中宣告的 `name`）取出該元件的控制代理（`Element` 物件），可用 `.getProperty()`/`.set()` **在管線建構完成之後**動態讀取或覆寫屬性——本例用它判斷 YAML 設定檔是否已把 `nvinfer` 設為「只輸出原始張量不做內建後處理」（`output-tensor-meta=true`），若是，則額外呼叫 `pipeline["infer"].set("filter-out-class-ids", "0;1;2;3")` 關閉內建後處理產生的物件 Metadata（避免與自訂解析器重複產生框），並掛上 [[DS710-SM-MOD-05-ResnetTensorParser]] 模組做張量解析；若否，則退回掛載一個**行內定義**的 `ObjectCounter` probe（見下）。

## 三、`new BufferProbe("counter", new ObjectCounter)`——行內 C++ 類別 vs 具名外掛模組

```cpp
class ObjectCounter : public BufferProbe::IBatchMetadataObserver {
  virtual probeReturn handleData(BufferProbe &probe, const BatchMetadata &data) {
    data.iterate([](const FrameMetadata &frame_data) {
      ... 統計 vehicle_count/person_count 並印出 ...
    });
    return probeReturn::Probe_Ok;
  }
};
...
pipeline.attach("infer", new BufferProbe("counter", new ObjectCounter));
```
與前述 13 個模組（透過 `DS_CUSTOM_PLUGIN_DEFINE`/`DS_CUSTOM_FACTORY_DEFINE_*` 巨集註冊成**具名、可在 YAML 設定檔或字串中引用**的外掛）不同，這裡直接在應用程式原始碼中定義 `ObjectCounter` 類別，用 `new BufferProbe("實例名稱", new 實作物件)` **就地建構並掛載**，不需要先編譯成獨立 `.so` 外掛再依名稱查找——兩種掛載方式（`.attach("元件", "外掛名稱字串", ...)` vs `.attach("元件", new BufferProbe(...))`）在同一支程式中併用，顯示 Service Maker 設計上同時支援「可重用、跨專案共享的外掛模組」與「一次性、只在本應用程式內使用的行內邏輯」兩種場景。

## 四、程式化建構路徑：與傳統 `apps-common` 架構的直接對照

```cpp
Pipeline pipeline("deepstream-test1");
pipeline.add("filesrc", "src", "location", file)
    .add("h264parse", "parser")
    .add("nvv4l2decoder", "decoder")
    .add("nvstreammux", "mux", "batch-size", 1, "width", 1280, "height", 720)
    .add("nvinfer", "infer", "config-file-path", CONFIG_FILE_PATH)
    .add("nvvideoconvert", "converter")
    .add("nvdsosd", "osd")
    .add(sink, "sink")
    .link("src", "parser", "decoder")
    .link({"decoder", "mux"}, {"", "sink_%u"})
    .link("mux", "infer", "converter", "osd", "sink")
    .attach("infer", new BufferProbe("counter", new ObjectCounter))
    .attach("infer", "sample_video_probe", "my probe", "src", "font-size", 20)
    .start().wait();
```
元件序列（`filesrc`→`h264parse`→`nvv4l2decoder`→`nvstreammux`→`nvinfer`→`nvvideoconvert`→`nvdsosd`→顯示 sink）與傳統 Test1 範例（[[DS710-SRC-01-AppsrcTest]] 系列）完全一致，只是改用鏈式 API 描述；同時在 `infer` 上**同時掛載兩個 probe**：行內的 `ObjectCounter`（純統計印出）與具名的 `sample_video_probe`（[[DS710-SM-MOD-08-SampleVideoProbe]]，統計並疊字顯示），示範一個元件的同一個 pad 可以掛載多個獨立的 probe，各自完成不同職責，互不干擾。

## 五、與其他模組/範例的關係

- `output-tensor-meta` 分支的自訂解析器掛載見 [[DS710-SM-MOD-05-ResnetTensorParser]]。
- `sample_video_probe` 疊字 probe 見 [[DS710-SM-MOD-08-SampleVideoProbe]]。
- `Pipeline` Fluent API 基礎用法見 [[DS710-SM-APP-01-CppAppsrcTest]]。

## 相關筆記

- [[DS710-SM-MOD-05-ResnetTensorParser]]
- [[DS710-SM-MOD-08-SampleVideoProbe]]
- [[DS710-SM-APP-01-CppAppsrcTest]]
