---
title: DeepStream 7.1 Service Maker 應用範例解析 - cpp/deepstream_appsrc_test_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/cpp/deepstream_appsrc_test_app/deepstream_appsrc_test.cpp
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker C++ Pipeline API範例，appsrc手動餵原始影像經nvinfer/OSD後tee分流至顯示與appsink，示範attach()掛載sample_video_feeder/receiver模組
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - PipelineAPI
  - appsrc
---

# cpp/deepstream_appsrc_test_app 原始碼解析

> 檔案：`deepstream_appsrc_test.cpp`。本篇是 Service Maker **C++ Pipeline API**（物件導向的管線建構介面，`Pipeline` 類別搭配鏈式 `.add()`/`.link()`/`.attach()`）系列範例的第一篇，示範「以 `appsrc` 手動餵入原始（raw）影像檔案 → `nvinfer` 推論 → `nvdsosd` 疊字 → `tee` 分流到畫面顯示與 `appsink`」的完整管線，並把 [[DS710-SM-MOD-07-SampleVideoFeeder]]／`sample_video_receiver`（[[DS710-SM-MOD-09-SampleVideoReceiver]]）兩個模組接到 `appsrc`/`appsink` 上——是理解前述模組**如何實際被使用**的範例起點。

## 一、`Pipeline` 類別——鏈式建構 GStreamer 管線的 C++ Fluent API

```cpp
Pipeline pipeline("deepstream-appsrc-test-app");

pipeline.add("appsrc", "appsrc", "do-timestamp", true, "caps", appsrcCaps, "blocksize", blockSize)
    .add("nvvideoconvert", "converter1", "nvbuf-memory-type", nvbufMemoryType, "compute-hw", 1)
    .add("capsfilter", "capsfilter1", "caps", capsfilterCaps)
    .add("nvstreammux", "mux", "width", width, "height", height, "batch-size", 1, ...)
    .add("nvinfer", "infer", "config-file-path", CONFIG_FILE_PATH)
    .add("nvvideoconvert", "converter2", ...)
    .add("nvdsosd", "osd", "process-mode", 1, "display-text", 1)
    .add("tee", "tee")
    .add(sink, "sink", "sync", false)
    .add("appsink", "appsink", "emit-signals", true, "async", false)
    .link("appsrc", "converter1", "capsfilter1")
    .link({"capsfilter1", "mux"}, {"", "sink_%u"})
    .link("mux", "infer", "converter2", "tee")
    .link("tee", "osd", "sink")
    .link("tee", "appsink")
    .attach("appsrc", "sample_video_feeder", "feeder", "need-data/enough-data",
            "location", argv[1], "frame-width", width, ...)
    .attach("appsink", "sample_video_receiver", "receiver", "new-sample")
    .start()
    .wait();
```
`Pipeline` 類別把傳統 `gst_element_factory_make()`＋`g_object_set()`＋`gst_bin_add()`＋`gst_element_link()` 一長串樣板程式碼（見 [[DS710-SRC-01-AppsrcTest]] 傳統範例的 `main()`）濃縮成一條鏈式呼叫：

- **`.add(元件類型, 元件名稱, 屬性鍵, 屬性值, ...)`**：建立並命名一個元件，屬性以「鍵值對可變參數列表」一次設定完畢（取代傳統逐一呼叫 `g_object_set()`）。
- **`.link(...)`**：依名稱序列連接元件；`.link({"capsfilter1", "mux"}, {"", "sink_%u"})` 這種「兩個陣列」的重載形式用於連接到**動態請求 pad**（`nvstreammux` 的 `sink_%u`），第一個陣列是來源元件序列，第二個陣列是對應的 pad 名稱樣板（空字串代表用預設 pad）。
- **`.attach(元件名稱, 模組名稱, 實例名稱, 訊號名稱, 屬性..)`**：把一個具名的自訂模組（本例中就是前面讀過的 `sample_video_feeder`/`sample_video_receiver` 外掛）掛載到指定元件上，等同傳統寫法中 `g_signal_connect()` 搭配 `gst_pad_add_probe()` 的精簡版。
- **`.start().wait()`**：啟動管線並阻塞等待結束，取代手動建立 `GMainLoop` 並處理 bus message（EOS/ERROR）的樣板程式碼。

## 二、命令列參數決定 caps 字串與記憶體型態

```cpp
if (use_gpu_memory) {
  snprintf(appsrcCaps, 100, "video/x-raw(memory:NVMM), framerate=%s/1, format=%s, width=%s, height=%s", ...);
} else {
  snprintf(appsrcCaps, 100, "video/x-raw, framerate=%s/1, format=%s, width=%s, height=%s", ...);
}
```
程式依命令列第 6 個參數（`"gpu"`）決定 `appsrc` 的 caps 是否含 `(memory:NVMM)`（NVIDIA 專用的 GPU 記憶體標記）——這與 [[DS710-SM-MOD-07-SampleVideoFeeder]] 的 `use-gpu-memory` 屬性互相呼應：caps 宣告「這個 pad 流通的 buffer 型態為何」，而 `sample_video_feeder` 的 `read()` 實作則依同一個旗標決定實際配置 CPU 還是 GPU 記憶體，兩者必須一致才能讓下游元件正確解讀收到的 buffer。

## 三、Jetson（`__aarch64__`）平台分支

```cpp
std::string sink = "nveglglessink";
int nvbufMemoryType = 2;
#if defined(__aarch64__)
sink = "nv3dsink";
nvbufMemoryType = 4;
#endif
```
與傳統 DeepStream 範例相同的平台判斷慣例：x86 dGPU 平台用 `nveglglessink`＋`nvbuf-memory-type=2`（NVBUF_MEM_CUDA_DEVICE），Jetson（aarch64）平台用 `nv3dsink`＋`nvbuf-memory-type=4`（NVBUF_MEM_SURFACE_ARRAY），這組平台差異在幾乎所有 DeepStream 範例（傳統與 Service Maker）中都會出現。

## 四、`tee` 分流——顯示與 `appsink` 並行

```cpp
.link("mux", "infer", "converter2", "tee")
.link("tee", "osd", "sink")
.link("tee", "appsink")
```
`tee` 元件把單一輸入流複製成多路輸出：一路經 `nvdsosd` 疊字後送往畫面顯示（`sink`），另一路直接送往 `appsink` 讓 `sample_video_receiver` 讀取並統計（不經過 OSD 疊字，只拿原始推論結果的 Metadata 做文字統計輸出，與畫面顯示互不干擾）——這是「邊顯示邊用程式碼後處理」的常見管線拓撲。

## 五、與其他模組/範例的關係

- `sample_video_feeder`/`sample_video_receiver` 模組實作見 [[DS710-SM-MOD-07-SampleVideoFeeder]]／[[DS710-SM-MOD-09-SampleVideoReceiver]]，本篇是其 `.attach()` 掛載用法範例。
- 傳統對應範例（手動 `gst_app_src_push_buffer()`）見 [[DS710-SRC-01-AppsrcTest]]。
- `Pipeline` Fluent API 的更多用法（YAML 建構、`pipeline["名稱"]` 索引存取）見 [[DS710-SM-APP-02-CppTest1]]。

## 相關筆記

- [[DS710-SM-MOD-07-SampleVideoFeeder]]
- [[DS710-SM-MOD-09-SampleVideoReceiver]]
- [[DS710-SRC-01-AppsrcTest]]
- [[DS710-SM-APP-02-CppTest1]]
