---
title: "DeepStream 8.0 Graph Composer 參考圖"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_Zero_Coding_Sample_Graphs.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 隨附的 Reference Graphs 範例清單（test1~5、runtime-src-add-del、triton、camera、action-recognition、subgraph、3d-camera、ucx）與執行方式
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - ReferenceGraph
  - NVIDIA
---

本頁介紹 DeepStream extension 的範例圖（reference graphs）。多數是 DeepStream SDK 範例應用的等價版本，示範如何把 C/C++ 應用的各部分移植成 Graph Composer 的圖。

## 安裝

從 NGC（`catalog.ngc.nvidia.com/orgs/nvidia/resources/gxf_and_gc`）下載後安裝：`sudo dpkg -i deepstream-reference-graphs-7.1.deb`（官方原文套件名稱仍沿用 7.1 標示），圖安裝到 `/opt/nvidia/deepstream/deepstream/reference_graphs`。

## 執行方式（各範例共通）

```bash
# x86
/opt/nvidia/graph-composer/execute_graph.sh deepstream-test1.yaml parameters.yaml -d ../common/target_x86_64.yaml
# Jetson
/opt/nvidia/graph-composer/execute_graph.sh deepstream-test1.yaml parameters.yaml -d ../common/target_aarch64.yaml
```

每個範例目錄一般包含：主圖檔（`*.yaml`）、`parameters.yaml`（各元件參數）、`README`（圖說明與執行方式）、`ds_*_container_builder_dgpu.yaml` 與 `ds_*_container_builder_jetson.yaml`（為 dGPU／Jetson 建置應用專屬容器的設定檔）。遠端目標執行時，需再加上 `--resources resources.yaml`（列出執行圖所需資源）。

## 範例一覽

| 範例 | 說明 | 備註 |
| --- | --- | --- |
| `deepstream-test1` | 最簡單的物件偵測：解碼檔案影片、偵測、在影格上疊加邊界框 | |
| `deepstream-test2` | 延伸 test1：物件追蹤與串接式推論 | |
| `deepstream-test3` | 延伸 test1：管線中使用多個來源 | |
| `deepstream-test4` | 延伸 test1：用訊息元件把 DeepStream 元件產生的 metadata 送到雲端 | 預設用 Kafka，需要在 `localhost:9092` 執行的 broker，伺服器與 topic 可修改參數；訊息可用 Kafka 的 console consumer 檢視 |
| `deepstream-test5` | 參考應用：裝置到雲端與雲端到裝置的訊息、Smart Record、模型即時更新 | 另含 `test_sr_message_generator.yaml`（產生 Smart Record 開始／停止訊息）、`dstest5_msgconv_sample_config.txt`、`resources.yaml` |
| `deepstream-runtime-src-add-del` | 執行期動態新增／移除來源，並示範 action／signal 元件；以 `NvDsMultiSrcInput` 元件的 `NvDsSourceManipulationAction` 增減來源 | 另有 `...-as-a-service.yaml`（帶串流管理服務的主圖） |
| `deepstream-template-plugin` | 示範用設定元件作為其他元件的設定提供者（`deepstream-videotemplate.yaml`：DS video template 外掛與其設定提供者） | 只能在 dGPU 執行（template 外掛僅 dGPU 提供）；輸出影片依 `NvDsSampleVideoTemplateLib` 元件的 `scale-factor` 縮放 |
| `deepstream-app` | 參考應用：KITTI 傾印、效能量測、tiler 事件處理等；提供兩張圖，對應 SDK 的兩份範例設定：`source30_1080p_dec_infer-resnet_tiled_display.yaml`（30 路檔案 + 主偵測器 + 平鋪輸出）、`source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display.yaml`（4 路 + 主偵測器 + 追蹤器 + 3 個二級分類器 + 平鋪輸出） | |
| `deepstream-triton` | 在簡單 DeepStream 管線中使用 Triton server，並示範用 Graph Container Builder 建立用途專屬容器；以 Triton 執行 SSD Inception V2 TensorFlow 模型偵測 | dGPU 必須在以 Triton 為基底建置的容器內執行（參數檔 `...parameters.dgpu_container.yaml`）；Jetson 可原生或在容器內執行（`...parameters.jetson.yaml`） |
| `deepstream-camera` | 在簡單管線中使用相機來源 | `v4l2-usb-camera.parameters.yaml`（V4L2 USB 相機，x86 與 Jetson 皆可）、`argus-csi-camera.parameters.yaml`（NVIDIA Argus API 的 CSI 相機，僅 Jetson） |
| `deepstream-action-recognition` | 示範在 `NvDsInferVideo` 之外使用 `NvDsPreProcess` 元件做前處理，包含 NVIDIA TAO 動作辨識模型所需的時間批次化（temporal batching）與前處理 | 設定檔 `config_preprocess_3d_custom.txt`／`config_preprocess_2d_custom.txt` |
| `deepstream-subgraph` | 示範搭配 DS 元件使用子圖 | `main_graph.yaml` 與 `inference_subgraph.yaml` |
| `deepstream-3d-camera` | 擷取、處理並顯示 3D 相機的 3D 資料 | |
| `deepstream-ucx-test1` | 用 DeepStream UCX 通訊元件傳輸資料 | server（傳送端）與 client（接收端）兩張圖與各自參數檔；需把 `server-parameters.yaml` 的 `addr` 改成 Mellanox 網卡位址，`client-parameters.yaml` 的 `addr` 改成對應位址 |
| `deepstream-ucx-test2` | 用 UCX 元件傳輸資料，包含 DS metadata | 同樣有 server／client 兩張圖 |

相關：[[DS800-GC-04-Create-AI-App]]、[[DS800-GC-08-DS-Components]]。
