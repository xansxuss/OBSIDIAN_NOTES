---
title: DeepStream 6.4 Graph Composer Application Development Workflow
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/GraphComposer_Getting_Started.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: GXF應用開發流程：安裝extension與Python環境、同步NGC registry、啟動Composer、建立Ping範例圖、本機/遠端執行(execute_graph.sh)與Container Builder部署。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF
  - 工作流程
---

# DeepStream 6.4 GXF 應用開發流程

GXF 應用（圖）可用 Python / C++ 程式撰寫，或在 Composer 無程式碼建立。

## 一、安裝與環境

```bash
registry --help
container_builder --help

# 安裝常用 extension
registry extn install -e StandardExtension
registry extn install -e PythonCodeletExtension
registry extn install -e MultimediaExtension
registry extn install -e SampleExtension
```

預設 workspace：`/var/tmp/gxf/.cache/gxf_workspace`

把 workspace 加入 Python 路徑：
```bash
export PYTHONPATH=$PYTHONPATH:/var/tmp/gxf/.cache/gxf_workspace
```

## 二、同步 Registry（從 NGC 取 extension）

```bash
systemctl --user status gxf_server      # 應為 Active: active (running)
systemctl --user start gxf_server
```

Composer 操作：
1. Preferences → Server 分頁確認/修改 port
2. 先關閉開啟中的圖（開著圖時 Registry 選單無法使用）
3. Registry → **Sync Repo** → 選 `ngc-public` → Sync
4. 等進度條完成，按 OK 刷新元件清單

## 三、啟動 Composer

```bash
composer        # 原生工作站（Ubuntu 22.04 x86_64）
```

搭配 [[DS640-GC-02-Platforms]] 所述的 `6.4-gc-triton-devel` 容器執行時：
```bash
docker run -it --entrypoint /bin/bash --gpus all --rm --network=host \
  -e DISPLAY=${DISPLAY} -v /tmp/.X11-unix/:/tmp/.X11-unix --privileged \
  -v /var/run/docker.sock:/var/run/docker.sock \
  nvcr.io/nvidia/deepstream:6.4-gc-triton-devel
composer
```

- **圖開發僅支援 x86**；arm64（Jetson）版只能用於部署/執行

## 四、建立 Ping 範例圖

| 側 | 元件 |
|----|------|
| 傳送 | `PingTx`、`DoubleBufferTransmitter`、`PeriodicSchedulingTerm`、`CountSchedulingTerm` |
| 接收 | `PingRx`、`DoubleBufferReceiver`、`MessageAvailableSchedulingTerm` |
| 排程 | `GreedyScheduler`、`RealtimeClock` |

設定參數範例：`PingRx/MessageAvailableSchedulingTerm.min_size=1`、`PingTx/CountSchedulingTerm.count=5`、`PingTx/PeriodicSchedulingTerm.recess_period=5`。存檔後產生含相依 extension 版本的 YAML。

## 五、命令列執行：`execute_graph.sh`

```bash
/opt/nvidia/graph-composer/execute_graph.sh [options] <graph-file> [additional graph files]
```

| 選項 | 說明 |
|------|------|
| `-d, --graph-target "<file>"` | **必填**，目標平台設定檔 |
| `-s, --subgraphs <s1>,<s2>` | 子圖路徑（逗號分隔） |
| `--resources <file>` | 圖資源檔 |
| `-t, --target <user@host>` | 透過 SSH 在遠端執行 |

```bash
# 本機 x86
/opt/nvidia/graph-composer/execute_graph.sh <graph-file> \
  -d /opt/nvidia/graph-composer/config/target_x86_64.yaml

# 遠端 Jetson
/opt/nvidia/graph-composer/execute_graph.sh <graph-file> \
  -d /opt/nvidia/graph-composer/config/target_aarch64.yaml \
  -t <username@host> --target-env-vars "DISPLAY=:0"
```

## 六、Container Builder 部署

建容器**只支援 Ubuntu 22.04 x86_64**，但映像可針對 x86_64 或 Jetson。

```bash
container_builder build      # 由設定檔建映像
container_builder push       # 推送本機映像到遠端 repo
```

## 相關筆記

- [[DS640-GC-01-Overview]]
- [[DS640-GC-04-Create-AI-App]]
