---
title: DeepStream 6.4 Reference Graphs
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_Zero_Coding_Sample_Graphs.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DeepStream參考圖安裝與各範例(test1~5、runtime-src-add-del、template、deepstream-app、triton、camera、action-recognition、subgraph、3d-camera、ucx)的檔案與執行指令。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - ReferenceGraph
---

# DeepStream 6.4 Reference Graphs

## 一、安裝

```bash
# 下載：https://catalog.ngc.nvidia.com/orgs/nvidia/resources/gxf_and_gc
sudo dpkg -i deepstream-reference-graphs-6.4.deb
# 安裝到 /opt/nvidia/deepstream/deepstream/reference_graphs
```

多數參考圖對應 SDK 的 C/C++ 範例（見 [[DS640-SA-01-C-Sample-Apps]]），示範如何把程式移植成圖與自訂元件。

## 二、共通執行格式

```bash
cd /opt/nvidia/deepstream/deepstream/reference_graphs/<graph>
/opt/nvidia/graph-composer/execute_graph.sh <main>.yaml [parameters.yaml] -d ../common/target_x86_64.yaml   # x86
/opt/nvidia/graph-composer/execute_graph.sh <main>.yaml [parameters.yaml] -d ../common/target_aarch64.yaml  # Jetson
```

## 三、參考圖一覽

| 圖 | 內容 | 對應筆記 |
|----|------|---------|
| deepstream-test1 | 檔案解碼 → 偵測 → 繪框 | [[DS640-GC-04-Create-AI-App]] |
| deepstream-test2 | + 追蹤、串接推論 | [[DS640-PG-Gst-nvtracker]] |
| deepstream-test3 | 多來源 | [[DS640-PG-Gst-nvstreammux]] |
| deepstream-test4 | 以訊息元件送 metadata 到雲端 | [[DS640-PG-Gst-nvmsgbroker]] |
| deepstream-test5 | D2C/C2D 訊息、Smart Record、OTA 模型更新 | [[DS640-SA-04-test5]] |
| deepstream-runtime-src-add-del | 執行期增刪來源；示範 action/signal | — |
| deepstream-template-plugin | 設定提供者元件；**僅 dGPU** | [[DS640-PG-Gst-nvdsvideotemplate]] |
| deepstream-app | KITTI dump、效能量測、tiler 事件 | [[DS640-SA-03-deepstream-app]] |
| deepstream-triton | Triton（SSD Inception V2 TF）+ Container Builder | [[DS640-PG-Gst-nvinferserver]] |
| deepstream-camera | 攝影機來源 | — |
| deepstream-action-recognition | NvDsPreProcess 時間批次 + TAO 動作辨識 | [[DS640-KF-07-3D-Action-Recognition]] |
| deepstream-subgraph | 子圖 | — |
| deepstream-3d-camera | 3D 相機擷取/處理/渲染 | [[DS640-KF-08-3D-Depth-Camera]] |
| deepstream-ucx-test1 / test2 | UCX 傳輸；**僅 x86** | [[DS640-PG-Gst-nvdsucx]] |

## 四、特殊指令範例

### deepstream-app
```bash
/opt/nvidia/graph-composer/execute_graph.sh \
  source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display.yaml \
  source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display.parameters.yaml \
  -d ../common/target_x86_64.yaml
```

### deepstream-triton（dGPU，須先建容器）
```bash
container_builder build -c ds_triton_container_builder_cfg_dgpu.yaml \
  -d target_triton_x86_64.yaml -wd $(pwd)
docker run -it --rm -e DISPLAY=:0 -v /tmp/.X11-unix/:/tmp/.X11-unix --gpus all deepstream_triton_dgpu
```

### deepstream-subgraph
```bash
/opt/nvidia/graph-composer/execute_graph.sh main_graph.yaml \
  -s inference_subgraph.yaml -d ../common/target_x86_64.yaml
```

## 相關筆記

- [[DS640-GC-03-App-Dev-Workflow]] — `execute_graph.sh` 選項
- [[DS640-SA-01-C-Sample-Apps]] — 對應 C 範例
