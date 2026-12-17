---
title: DeepStream 7.1 Graph Composer Application Development Workflow
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/GraphComposer_Getting_Started.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF 應用開發流程：安裝 extension 與 Python 環境、同步 NGC registry、啟動 Composer、建立 Ping 範例圖、本機 / 遠端執行（execute_graph.sh）與 Container Builder 部署。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF
  - 工作流程
---

# DeepStream 7.1 GXF 應用開發流程

GXF 應用（圖）可用 Python / C++ 程式撰寫，或在 Composer 無程式碼建立。

## 一、安裝與環境

runtime deb 會把 GXF Python core API 裝在 `/opt/nvidia/graph-composer/core`。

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

```
gxf_workspace/gxf/
├── core -> /opt/nvidia/graph-composer/core
├── multimedia
├── python_codelet
├── sample
└── std
```

把 workspace 加入 Python 路徑（二擇一）：

```bash
# 方法 1：在 ~/.local/lib/python3.10/site-packages/gxf.pth 寫入 workspace 路徑
# 方法 2：
export PYTHONPATH=$PYTHONPATH:/var/tmp/gxf/.cache/gxf_workspace
```

> 官方範例腳本呼叫 `get_default_extensions_path()` 但沒定義或匯入，需自行補上。

## 二、同步 Registry（從 NGC 取 extension）

```bash
systemctl --user status gxf_server      # 應為 Active: active (running)
systemctl --user start gxf_server

# 改 port：安裝前
export GXF_SERVER_PORT=<port>
# 安裝後
sudo systemctl set-environment GXF_SERVER_PORT=<port>
systemctl --user restart gxf_server
```

Composer 操作：
1. Preferences → Server 分頁改 port（若有變更）
2. **先關閉開啟中的圖**（開著圖時 Registry 選單無法使用）
3. Registry → **Sync Repo** → 選 `ngc-public` → Sync
4. 等進度條完成，按 OK 刷新元件清單

## 三、啟動 Composer

```bash
composer        # 原生工作站
```

```bash
# DeepStream devel 容器
docker pull nvcr.io/nvidia/deepstream:7.1-gc-triton-devel
xhost +
docker run -it --entrypoint /bin/bash --gpus all --rm --network=host \
  -e DISPLAY=${DISPLAY} -v /tmp/.X11-unix/:/tmp/.X11-unix --privileged \
  -v /var/run/docker.sock:/var/run/docker.sock \
  nvcr.io/nvidia/deepstream:7.1-gc-triton-devel
composer
```

- 容器內檔案瀏覽器可能看不到 `/`，直接輸入路徑
- **圖開發僅支援 x86**；arm64 版只能在 Jetson 部署 / 執行

## 四、建立 Ping 範例圖

| 側 | 元件 |
|----|------|
| 傳送 | `PingTx`、`DoubleBufferTransmitter`、`PeriodicSchedulingTerm`、`CountSchedulingTerm` |
| 接收 | `PingRx`、`DoubleBufferReceiver`、`MessageAvailableSchedulingTerm` |
| 排程 | `GreedyScheduler`、`RealtimeClock` |

1. 拖入 `PingTx`、`PingRx`、`GreedyScheduler`
2. 把 `CountSchedulingTerm`、`PeriodicSchedulingTerm` 拖進 PingTx entity；`MessageAvailableSchedulingTerm` 拖進 PingRx entity
3. 在 PingTx `signal` 右鍵 → Create DoubleBufferTransmitter；PingRx `signal` → DoubleBufferReceiver；GreedyScheduler `clock` → RealtimeClock
4. 連線：transmitter → receiver；PingTx clock → RealtimeClock
5. 參數：

| 元件 | 參數 | 值 |
|------|------|----|
| PingRx / MessageAvailableSchedulingTerm | `min_size` | 1 |
| PingTx / CountSchedulingTerm | `count` | 5 |
| PingTx / PeriodicSchedulingTerm | `recess_period` | 5 |

6. File → Save Graph (as) → 產生 YAML（含相依 SampleExtension 1.5.0、StandardExtension 2.5.0、元件、參數、連線）

## 五、從 Composer 執行

左側工具列 **Run Graph**：

| 目標 | 步驟 |
|------|------|
| 本機 | 確認本機 `gxf_server` 執行中、Preferences IP 為 localhost → 選平台設定檔 → Run |
| 遠端（Jetson 等） | 遠端 `gxf_server` 執行中、Preferences 設遠端 IP → 選對應 aarch64 / x86_64 設定檔 → Run；遠端需裝 Graph Composer 套件 |

Windows 遠端執行步驟相同。

## 六、命令列執行：`execute_graph.sh`

```bash
/opt/nvidia/graph-composer/execute_graph.sh [options] <graph-file> [additional graph files]
```

| 選項 | 說明 |
|------|------|
| `-d, --graph-target "<file>"` | **必填**，目標平台設定檔 |
| `-s, --subgraphs <s1>,<s2>` | 子圖路徑（逗號分隔） |
| `--resources <file>` | 圖資源檔（會複製到遠端） |
| `-f, --fresh-manifest` | 重新安裝圖並產生新 manifest |
| `-g, --with-gdb` | 在 gdb 下執行 |
| `-m, --use-manifest <manifest>` | 使用既有 manifest |
| `-r, --remove-install-dir` | 結束時刪除安裝目錄 |
| `-t, --target <user@host>` | 透過 SSH 在遠端執行 |
| `--target-env-vars "<vars>"` | 遠端環境變數 |
| `-a, --app-root <path>` | gxe 搜尋子圖的根目錄 |

```bash
# 本機 x86
/opt/nvidia/graph-composer/execute_graph.sh <graph-file> \
  -d /opt/nvidia/graph-composer/config/target_x86_64.yaml

# 遠端 Jetson
/opt/nvidia/graph-composer/execute_graph.sh <graph-file> \
  -d /opt/nvidia/graph-composer/config/target_aarch64.yaml \
  -t <username@host> --target-env-vars "DISPLAY=:0"
```

- 子圖**必須**用 `-s`，不可當一般圖檔參數
- 圖用到資源 YAML 時加 `--resources <resources.yaml>`
- 遠端執行：目標需 Graph Composer 套件；主機需 `openssh-client`、`sshfs`；建議免密碼登入：

```bash
ssh-keygen
ssh-copy-id ${TARGET}
```

## 七、Container Builder 部署

建容器**只支援 Ubuntu 22.04 x86_64**，但映像可針對 x86_64 或 Jetson。

**GUI**：確認 `gxf_server` 與 IP → 上方工具列 **Build Container** → 選 CB 設定檔 → 選平台設定檔 → Build

**CLI**：

```bash
container_builder build      # 由設定檔建映像
container_builder push       # 推送本機映像到遠端 repo
# 全域選項：-v/--version、--log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}（預設 INFO）、--log-file <file>
```

## 相關筆記

- [[DS710-GC-01-Overview]]
- [[DS710-GC-04-Create-AI-App]]
- [[DS710-GC-10-Graph-Execution-Engine]]
