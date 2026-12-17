---
title: "DeepStream 8.0 Extensions 總覽"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/Extensionmanual_toc.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 8.0 Extensions Manual 總覽，39 個 GXF/DeepStream extension 的分類索引表
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - GXF
  - NVIDIA
---

本章為 GXF／DeepStream 各 extension 的元件參考手冊，每個 extension 一頁。每個元件條目通常含：Component ID、基底型別（Base Type）、定義的標頭檔，以及參數（旗標、型別、預設值）。

## 各 extension 一覽

| 分類 | Extension | 內容 | 筆記 |
|---|---|---|---|
| CUDA | CudaExtension | CUDA stream、event、stream pool、allocator | [[DS800-EXT-02-Cuda]] |
| CUDA | GXF Stream Sync | 兩個 CUDA codelet 之間不需 CPU 等待的同步 | [[DS800-EXT-03-StreamSync]] |
| 核心 | StandardExtension | Clock、排程器、scheduling term、佇列、記憶體池、Tensor 等標準元件 | [[DS800-EXT-04-Standard]] |
| 核心 | Python Codelets | 以 Python 實作 codelet | [[DS800-EXT-05-PythonCodelets]] |
| 通訊 | NetworkExtension | TCP codelet、時鐘同步 | [[DS800-EXT-06-Network]] |
| 推論 | NvTritonExt | Triton 推論 | [[DS800-EXT-07-NvTriton]] |
| 資料 | SerializationExtension | 序列化與檔案讀寫 | [[DS800-EXT-08-Serialization]] |
| 影音 | MultimediaExtension | 多媒體（影音）元件 | [[DS800-EXT-09-Multimedia]] |
| 影音 | VideoEncoderExtension | 影片編碼 | [[DS800-EXT-10-VideoEncoder]] |
| 影音 | VideoDecoderExtension | 影片解碼 | [[DS800-EXT-11-VideoDecoder]] |
| 核心 | BehaviorTrees | 行為樹 | [[DS800-EXT-12-BehaviorTrees]] |
| 通訊 | UCXExtension | UCX 傳輸 | [[DS800-EXT-13-UCX]] |
| 通訊 | HttpExtension | HTTP server／client | [[DS800-EXT-14-Http]] |
| 通訊 | GrpcExtension | gRPC server／client | [[DS800-EXT-15-Grpc]] |
| 推論 | TensorRTExtension | TensorRT 推論 | [[DS800-EXT-16-TensorRT]]；背景見 [[tensorRT]] |
| DeepStream | NvDs3dProcessingExt | 3D 處理 | [[DS800-EXT-17-NvDs3dProcessing]] |
| DeepStream | NvDsActionRecognitionExt | 動作辨識 | [[DS800-EXT-18-NvDsActionRecognition]] |
| DeepStream | NvDsAnalyticsExt | 分析 | [[DS800-EXT-19-NvDsAnalytics]] |
| DeepStream | NvDsBaseExt | 基本元件（I/O、連線、probe、排程器） | [[DS800-EXT-20-NvDsBase]] |
| DeepStream | NvDsCloudMsgExt | 雲端訊息 | [[DS800-EXT-21-NvDsCloudMsg]] |
| DeepStream | NvDsConverterExt | 轉換 | [[DS800-EXT-22-NvDsConverter]] |
| DeepStream | NvDsDewarperExt | 去魚眼（dewarp） | [[DS800-EXT-23-NvDsDewarper]] |
| DeepStream | NvDsInferenceExt | 推論 | [[DS800-EXT-24-NvDsInference]] |
| DeepStream | NvDsInferenceUtilsExt | 推論輔助 | [[DS800-EXT-25-NvDsInferenceUtils]] |
| DeepStream | NvDsInterfaceExt | 介面定義 | [[DS800-EXT-26-NvDsInterface]] |
| DeepStream | NvDsMuxDemuxExt | 多工／解多工 | [[DS800-EXT-27-NvDsMuxDemux]] |
| DeepStream | NvDsOpticalFlowExt | 光流 | [[DS800-EXT-28-NvDsOpticalFlow]] |
| DeepStream | NvDsOutputSinkExt | 輸出 sink | [[DS800-EXT-29-NvDsOutputSink]] |
| DeepStream | NvDsSampleExt | 範例元件 | [[DS800-EXT-30-NvDsSample]] |
| DeepStream | NvDsSampleModelsExt | 範例模型設定 | [[DS800-EXT-31-NvDsSampleModels]] |
| DeepStream | NvDsSourceExt | 輸入來源 | [[DS800-EXT-32-NvDsSource]] |
| DeepStream | NvDsTemplateExt | 自訂函式庫樣板 | [[DS800-EXT-33-NvDsTemplate]] |
| DeepStream | NvDsTrackerExt | 追蹤器 | [[DS800-EXT-34-NvDsTracker]] |
| DeepStream | NvDsTranscodeExt | 轉碼 | [[DS800-EXT-35-NvDsTranscode]] |
| DeepStream | NvDsTritonExt | Triton 推論 | [[DS800-EXT-36-NvDsTriton]] |
| DeepStream | NvDsUcxExt | UCX 傳輸 | [[DS800-EXT-37-NvDsUcx]] |
| DeepStream | NvDsUdpExt | UDP 傳輸 | [[DS800-EXT-38-NvDsUdp]] |
| DeepStream | NvDsVisualizationExt | 視覺化（OSD、tiler 等） | [[DS800-EXT-39-NvDsVisualization]] |

## 使用方式

- 以 `registry extn list`、`registry comp info -t <型別>` 可在命令列查詢元件（見 [[DS800-TL-02-Registry-CLI]]）；Composer 的元件清單亦顯示同樣資訊。
- 開發自訂元件請參考 [[DS800-GC-06-Ext-Dev-Workflow]] 與 [[DS800-GC-07-Developing-DS-Extensions]]。
