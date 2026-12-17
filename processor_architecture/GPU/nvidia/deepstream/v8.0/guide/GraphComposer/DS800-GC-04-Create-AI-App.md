---
title: "DeepStream 8.0 用 Composer 建立 AI 應用"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_GraphComposer_Create_Graph.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: 用 Composer 從零建立 deepstream-test1 圖：元件選擇、參數設定、連線規則、GStreamer Scheduler、人數計數 probe 與多路輸入兩種作法
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - deepstream-test1
  - NVIDIA
---

前一節說明如何執行預先建立的 DeepStream test1 應用；本節說明如何用 Composer **從頭建立** DeepStream test1 應用（以 peoplenet 偵測單一批次影片來源中的人，並以邊界框顯示）。

1. **啟動 Composer**：執行 `composer`。
2. **拖放元件**：DeepStream 管線主要依賴 GStreamer 外掛，在 Graph Composer 中以基底型別 `INvDsElement` 表示。用 `GroupBy` 按鈕依基底型別列出元件，`INvDsElement` 底下的都是 GStreamer 外掛。test1 需要：輸入來源元件、mux 元件（推論元件前面需要 mux）、搭配 peoplenet 模型的影像推論元件、畫邊界框的 OSD 元件、顯示輸出的 render 元件。這些元件都在 NVIDIA 雲端儲存庫發布的 extension 中，可在 Composer 的元件清單視窗瀏覽並拖到畫布。各元件見 [[DS800-GC-08-DS-Components]]。
3. **設定元件**：選取畫布上的元件設定屬性；沒更新的屬性使用預設值，不需全部設定。例如來源元件的輸入檔路徑 `/opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4`、mux 的 batch size 與 GPU ID（如 0）、影像推論元件的模型（如 `nvidia::deepstream::NvDsResnet18_4ClassDetectorModel`）。`INvDsElement` 元件的屬性與 GStreamer 外掛的屬性一對一對應。`NvDsInferVideo` 與 `NvInferAudio` 元件有特殊連接器 `infer-model-config`，可連接 `INvDsInferModelConfigComponent` 元件，把推論設定檔與其他模型檔一起封裝（選用）。
4. **連接元件**：必須連接元件的輸入／輸出埠才能建立資料傳遞；`INvDsElement` 的輸入／輸出埠與 GStreamer 外掛的 pad 一對一對應。目前版本的 Composer 不驗證輸入輸出資料型別，只檢查輸入輸出 handle 是否相容。
5. **加入 GStreamer Scheduler**：DeepStream 元件使用 DeepStream 與 GStreamer 外掛，需要 GStreamer runtime 執行管線；GStreamer scheduler 元件負責背景的 GStreamer 功能，從圖建立並執行管線。
6. **計算人數**：要增加功能（如量測 FPS、計數物件），可加入**人數計數元件**，它以 probe handler 方式加在輸出影像埠。Probe handler 元件註冊回呼，連接埠有資料時就會被呼叫，可處理資料，並新增資料到 GstBuffer 或修改其內容。
7. **儲存圖**：在畫布按右鍵儲存成 `.yaml`；執行方式見 [[DS800-GC-10-Graph-Execution-Engine]]；建置容器的設定檔範例在 `reference_graphs/deepstream-test1` 目錄（見 [[DS800-GC-05-Reference-Graphs]]）。
8. **多個輸入**：可加入多個 `NvDsSingleSrcInput` 元件並連到 `NvDsStreamMux`，但不允許執行期新增／移除輸入。
9. **執行期新增／移除輸入**：使用 `NvDsMultiSrcInput` 元件（以 GStreamer bin 為基礎），輸入清單是屬性，可透過 runtime manipulator 元件在執行期改變清單，也支援 Smart Record 開始／停止；執行期增減與 Smart Record 的信號可由其他元件觸發。
