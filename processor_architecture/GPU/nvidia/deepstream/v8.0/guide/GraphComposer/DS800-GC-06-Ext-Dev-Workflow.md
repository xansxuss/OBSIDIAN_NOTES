---
title: "DeepStream 8.0 Extension 開發流程"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/GraphComposer_Dev_Workflow.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: 自訂 extension 的開發環境、codelet 樣板產生（generate_codelet.py）、bazel 建置流程與為 GstElement 產生 GXF 包裝 extension
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - Extension
  - bazel
  - NVIDIA
---

Graph Composer 可用 GXF 標準或公開的 extension 建立應用，但常常需要依特定需求開發自訂 codelet。本流程給自訂 extension 開發者。

## 開發環境（二選一）

1. **原生工作站**：先安裝 extension 產生與建置所需的前置套件：

```bash
/opt/nvidia/graph-composer/extension-dev/install_dependencies.sh
sudo apt-get update && sudo apt-get -y install libtool autoconf gtk-doc-tools
```

2. **DeepStream SDK devel 容器映像**（相依套件都已安裝）：

```bash
docker pull nvcr.io/nvidia/deepstream:8.0-gc-triton-devel
xhost +
docker run -it --entrypoint /bin/bash --gpus all --rm --network=host -e DISPLAY=${DISPLAY} \
  -v /tmp/.X11-unix/:/tmp/.X11-unix --privileged -v /var/run/docker.sock:/var/run/docker.sock \
  nvcr.io/nvidia/deepstream:8.0-gc-triton-devel
```

兩者都可使用命令列或 Composer UI（執行 `composer`）。在 devel 容器中，檔案瀏覽器可能無法瀏覽 `/` 目錄，可直接輸入或貼上路徑。

## 同步 Extension

在建置 extension 或建立圖之前，必須先從 NGC public repo 同步。

- 命令列：`registry repo sync -n ngc-public`；檢查：`registry extn list`、`registry comp list`。
- Composer UI：`Registry` → `Sync Repo` → 選 `ngc-public` → `Sync`；完成後元件清單自動更新。

## 開發新的 Extension（命令列）

Graph Composer 套件在 `/opt/nvidia/graph-composer/extension-dev/` 提供 extension-dev 專案，可產生自訂 extension 的樣板程式碼。下列腳本會產生一個含 codelet 的範例 extension，以及測試用的圖：

```bash
python3 /opt/nvidia/graph-composer/extension-dev/generate_codelet.py \
  --output_dir /tmp/ --extn_name test --codelet_name HelloWorld
cd /tmp/test
```

目標目錄會自動產生：codelet（元件）、extension、應用，以及用 bazel 建置 extension 函式庫所需的 `BUILD` 檔（`WORKSPACE`、`.bazelrc`、`apps/app.yaml`、`extensions/test/{BUILD, HelloWorld.hpp, HelloWorld.cpp, test.cpp}`）。

```cpp
// HelloWorld.hpp：codelet 標頭
#pragma once
#include "gxf/std/codelet.hpp"
namespace sample { namespace test {
class HelloWorld : public nvidia::gxf::Codelet {     // 繼承 Codelet
 public:
  gxf_result_t start() override;   // 啟動時呼叫一次
  gxf_result_t tick() override;    // 排程器每次觸發時呼叫
  gxf_result_t stop() override { return GXF_SUCCESS; }
};
}}  // namespace

// HelloWorld.cpp：在 start() 與 tick() 各記錄一則訊息
gxf_result_t HelloWorld::start() { GXF_LOG_INFO("HelloWorld::start"); return GXF_SUCCESS; }
gxf_result_t HelloWorld::tick()  { GXF_LOG_INFO("HelloWorld::tick");  return GXF_SUCCESS; }

// test.cpp：extension 工廠，登錄 extension 資訊與 codelet 型別
GXF_EXT_FACTORY_BEGIN()
GXF_EXT_FACTORY_SET_INFO(0xd8629d822909316d, 0xa9ee7410c8c1a7b6, "test", "A Dummy Example", "", "1.0.0", "NVIDIA");
GXF_EXT_FACTORY_ADD(0xd39d70014cab3ecf, 0xb397c9d200cf9e8d, sample::test::HelloWorld,
                    nvidia::gxf::Codelet, "Dummy example source codelet.");
GXF_EXT_FACTORY_END()
```

建置 x86（預設）與 aarch64（Jetson）版本：

```bash
cd <extension_path>
bazel build ...                    # x86 版本
bazel build ... --config=jetson    # Jetson（aarch64）版本
```

工具也會產生 bazel workspace，包含把 extension 註冊到本機工作區的目標。

### 範例應用（`apps/app.yaml`）

執行 `HelloWorld` codelet 10 次後結束：

```yaml
%YAML 1.2
---
dependencies:                       # 依賴的 extension（含 uuid 與版本）
- extension: test
  uuid: d8629d82-2909-316d-a9ee-7410c8c1a7b6
  version: 1.0.0
---
name: source                        # entity：含 codelet 與排程條件
components:
- name: signal
  type: sample::test::HelloWorld
- type: nvidia::gxf::CountSchedulingTerm
  parameters:
    count: 10                       # 執行 10 次
---
components:                         # 排程器：yaml 中的每個 entity 都要由排程器排程
- type: nvidia::gxf::GreedyScheduler
  parameters:
    realtime: false
    max_duration_ms: 1000000
```

執行：`/opt/nvidia/graph-composer/execute_graph.sh -d /opt/nvidia/graph-composer/config/target_x86_64.yaml apps/app.yaml`（可先用 `--help` 看用法）。會印出 `HelloWorld::start`、`HelloWorld::tick` 等日誌。之後把 `start()` 與 `tick()` 換成自己的實作。

### 為 GstElement 產生 GXF 包裝 extension

需要 DeepStream 8.0 SDK 與 Reference Graphs 套件（或使用 DeepStream 8.0 devel 容器）：

1. 建立文字檔，每行一個要產生 extension 的 GStreamer 元素名稱（元素必須已安裝，例如 `timeoverlay`、`filesrc`、`filesink`；用 `gst-inspect-1.0` 列出系統所有元素）。
2. 產生 extension 原始碼：`python3 /opt/nvidia/deepstream/deepstream/tools/graph_extension_generator/generate_extensions.py <element_list.txt> <output-directory>`。
3. 進入輸出目錄，`bazel build ...`（x86_64）或 `bazel build ... --config=jetson`（Jetson）建置並註冊。

> 若建置因從 freedesktop gitlab 複製儲存庫失敗（`server certificate verification failed`），官方給的繞過做法是 `export GIT_SSL_NO_VERIFY=true` 或 `git config --global http.sslVerify false`（事後用 `true` 還原）。這會關閉 git 的 TLS 憑證驗證，有安全風險；建議優先修正憑證／CA 設定，非不得已才暫時使用，並在用完後立即還原。

## 用 Composer UI 開發

Composer UI 目前只支援產生以 DeepStream（GStreamer）為基礎的 extension；未安裝 DeepStream SDK 時 `Generate Extension` 按鈕會停用。

1. 選單 `Tools` → `Generate Extension`，開啟 `Extension Generator` 對話框。
2. 首次使用先按 `Install Dependencies` 安裝相依套件（每台機器一次；devel 容器不需要）。
3. 輸入以逗號分隔的 GStreamer 元素清單，用檔案瀏覽器選輸出目錄。
4. 先按 `Generate` 產生原始碼，再按 `Build` 建置並註冊，進度顯示在主控台日誌；完成後新 extension 出現在元件清單。

## 建立並測試圖

把新建立的元件從元件清單拖到圖視窗，連接其他元件組成完整應用，再儲存並執行（見 [[DS800-GC-03-App-Dev-Workflow]]）。相關：[[DS800-GC-07-Developing-DS-Extensions]]。
