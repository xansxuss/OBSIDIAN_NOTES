---
title: DeepStream 7.1 Reference graphs
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Zero_Coding_Sample_Graphs.html
author: NVIDIA
published:
created: 2026-11-28
description: DeepStream 參考圖安裝與各範例（test1~5、runtime-src-add-del、template、deepstream-app、triton、camera、action-recognition、subgraph、3d-camera、ucx）的檔案與執行指令。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - ReferenceGraph
---

# DeepStream 7.1 Reference Graphs

> ⚠️ 7.1 本頁拒絕自動擷取，依 8.0 同章節整理（8.0 頁面安裝的就是 `deepstream-reference-graphs-7.1.deb`）。

## 一、安裝

```bash
# 下載：https://catalog.ngc.nvidia.com/orgs/nvidia/resources/gxf_and_gc
sudo dpkg -i deepstream-reference-graphs-7.1.deb
# 安裝到 /opt/nvidia/deepstream/deepstream/reference_graphs
```

多數參考圖對應 SDK 的 C/C++ 範例，示範如何把程式移植成圖與自訂元件。

## 二、共通執行格式

```bash
cd /opt/nvidia/deepstream/deepstream/reference_graphs/<graph>
/opt/nvidia/graph-composer/execute_graph.sh <main>.yaml [parameters.yaml] -d ../common/target_x86_64.yaml   # x86
/opt/nvidia/graph-composer/execute_graph.sh <main>.yaml [parameters.yaml] -d ../common/target_aarch64.yaml  # Jetson
```

每個目錄通常含：主圖 YAML、`parameters.yaml`、`README`、`ds_*_container_builder_dgpu.yaml` / `_jetson.yaml`。

## 三、參考圖一覽

| 圖 | 內容 | 主要檔案 / 備註 |
|----|------|----------------|
| deepstream-test1 | 檔案解碼 → 偵測 → 繪框 | `deepstream-test1.yaml` + `parameters.yaml` |
| deepstream-test2 | + 追蹤、串接推論 | `deepstream-test2.yaml` |
| deepstream-test3 | 多來源 | `deepstream-test3.yaml` |
| deepstream-test4 | 以訊息元件送 metadata 到雲端 | 預設 Kafka `localhost:9092`；改 `parameters.yaml` 的 `msg-broker-conn-str`、`topic` |
| deepstream-test5 | D2C / C2D 訊息、Smart Record、OTA 模型更新 | 頁面未列路徑與指令 |
| deepstream-runtime-src-add-del | 執行期增刪來源；示範 action / signal | 兩個主圖（一般版 / 以 HTTP `NvDsStreamManager` 服務） |
| deepstream-template-plugin | 設定提供者元件 | **僅 dGPU**；`deepstream-videotemplate.yaml`，不需 parameters |
| deepstream-app | KITTI dump、效能量測、tiler 事件 | `source30_..._tiled_display`（30 路）、`source4_..._tracker_sgie_tiled_display`（4 路 + tracker + 3 SGIE） |
| deepstream-triton | Triton（SSD Inception V2 TF）+ Container Builder | dGPU 只能在 CB 建的容器內 |
| deepstream-camera | 攝影機來源 | `v4l2-usb-camera.parameters.yaml`、`argus-csi-camera.parameters.yaml`（Jetson） |
| deepstream-action-recognition | NvDsPreProcess 時間批次 + TAO 動作辨識 | `config_preprocess_{3d,2d}_custom.txt`；遠端加 `--resources resources.yaml` |
| deepstream-subgraph | 子圖 | `main_graph.yaml` + `-s inference_subgraph.yaml` |
| deepstream-3d-camera | 3D 相機擷取 / 處理 / 渲染 | 加 `parameters-2drender.yaml` 改 2D；3D 可滑鼠互動 |
| deepstream-ucx-test1 / test2 | UCX 傳輸（test2 另傳 metadata） | **僅 x86**；先起 server |

## 四、特殊指令

### runtime-src-add-del（服務版）

```bash
/opt/nvidia/graph-composer/execute_graph.sh deepstream-runtime-src-add-del-as-a-service.yaml \
  -d ../common/target_x86_64.yaml

curl -X POST "http://localhost:8082/AddStream/stream" \
  -d "{\"sensor\":{\"id\": \"1\", \"uri\": \"file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h265.mp4\"}}"
curl -X POST "http://localhost:8082/RemoveStream/stream" -d "{\"sensor\":{\"id\": \"1\"}}"
```

### deepstream-app

```bash
/opt/nvidia/graph-composer/execute_graph.sh \
  source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display.yaml \
  source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display.parameters.yaml \
  -d ../common/target_x86_64.yaml
```

### deepstream-triton

```bash
# dGPU：建容器再執行
container_builder build -c ds_triton_container_builder_cfg_dgpu.yaml \
  -d target_triton_x86_64.yaml -wd $(pwd)
docker run -it --rm -e DISPLAY=:0 -v /tmp/.X11-unix/:/tmp/.X11-unix --gpus all deepstream_triton_dgpu

# Jetson 原生
cd /opt/nvidia/deepstream/deepstream/samples
sudo ./triton_backend_setup.sh
./prepare_ds_triton_model_repo.sh
/opt/nvidia/graph-composer/execute_graph.sh deepstream-triton.yaml \
  deepstream-triton.parameters.jetson.yaml -d target_triton_aarch64.yaml
# 若出現 "cannot allocate memory in static TLS block"
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1:$LD_PRELOAD
```

### deepstream-subgraph

```bash
/opt/nvidia/graph-composer/execute_graph.sh main_graph.yaml \
  -s inference_subgraph.yaml -d ../common/target_x86_64.yaml
```

### deepstream-ucx

- `server-parameters.yaml` 的 `addr` 設為 server 監聽的 Mellanox NIC 位址；client 的 `addr` 設為 server 位址

```bash
/opt/nvidia/graph-composer/execute_graph.sh deepstream-ucx-test1-server.yaml \
  server-parameters.yaml -d ../common/target_x86_64.yaml
/opt/nvidia/graph-composer/execute_graph.sh deepstream-ucx-test1-client.yaml \
  client-parameters.yaml -d ../common/target_x86_64.yaml
```

## 相關筆記

- [[DS710-GC-03-App-Dev-Workflow]] — `execute_graph.sh` 選項
- [[DS710-SA-01-C-Sample-Apps]] — 對應 C 範例
