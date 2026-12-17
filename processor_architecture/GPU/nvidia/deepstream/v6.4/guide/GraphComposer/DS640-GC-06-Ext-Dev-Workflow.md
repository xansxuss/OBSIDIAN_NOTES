---
title: DeepStream 6.4 Extension Development Workflow
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/GraphComposer_Dev_Workflow.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: 自訂GXF extension開發流程：環境準備、同步registry、generate_codelet.py產生範例、檔案結構、Bazel建置、執行範例app與GStreamer元素包裝器產生。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-6.4
  - GXF
  - Extension
  - Bazel
---

# DeepStream 6.4 Extension 開發流程

## 一、環境

```bash
# 原生工作站
/opt/nvidia/graph-composer/extension-dev/install_dependencies.sh
sudo apt-get update && sudo apt-get -y install libtool autoconf gtk-doc-tools

# 或 devel 容器（相依已裝好）
docker pull nvcr.io/nvidia/deepstream:6.4-gc-triton-devel
```

## 二、同步 extension

```bash
registry repo sync -n ngc-public
registry extn list
registry comp list
```

## 三、產生範例 extension

```bash
python3 /opt/nvidia/graph-composer/extension-dev/generate_codelet.py \
    --output_dir /tmp/ --extn_name test --codelet_name HelloWorld
cd /tmp/test
```

產生的檔案結構包含 `WORKSPACE`、`.bazelrc`、`apps/app.yaml`、`extensions/test/{BUILD,HelloWorld.hpp,HelloWorld.cpp,test.cpp}`。

核心類別繼承 `nvidia::gxf::Codelet`，實作 `start()` / `tick()` / `stop()` 生命週期方法；`test.cpp` 用 `GXF_EXT_FACTORY_BEGIN/SET_INFO/ADD/END` 巨集註冊 extension 與其 component，需提供 128-bit UUID（兩個64-bit值，**extension與component間須全域唯一**）。

## 四、建置

```bash
cd <extension_path>
bazel build ...                    # x86（預設）
bazel build ... --config=jetson    # Jetson aarch64
```

## 五、執行範例 app

```bash
/opt/nvidia/graph-composer/execute_graph.sh \
  -d /opt/nvidia/graph-composer/config/target_x86_64.yaml apps/app.yaml
# 輸出含 HelloWorld::start、HelloWorld::tick
```

## 六、為 GStreamer 元素產生 GXF 包裝

需 DeepStream SDK + [[DS640-GC-05-Reference-Graphs]] 套件，或 devel 容器：

```bash
# element_list.txt，每行一個已安裝元素（gst-inspect-1.0 查詢）
python3 /opt/nvidia/deepstream/deepstream/tools/graph_extension_generator/generate_extensions.py \
    element_list.txt <output-directory>
cd <output-directory>
bazel build ...                    # x86_64
bazel build ... --config=jetson    # Jetson
```

**Composer UI**：Tools → **Generate Extension** → Install Dependencies（每台一次，容器不需）→ 輸入逗號分隔元素清單、選輸出目錄 → Generate → Build

## 相關筆記

- [[DS640-GC-07-Developing-DS-Extensions]]
- [[DS640-GC-01-Overview]]
