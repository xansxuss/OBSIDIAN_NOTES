---
title: "DeepStream 8.0 Graph Composer 支援平台"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/GraphComposer_Platforms.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: Graph Composer 5.1.0 支援平台（Ubuntu 24.04 x86_64／Jetson ARM64／WSL）、套件版本與安裝指令
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - 安裝
  - NVIDIA
---

## Ubuntu 24.04 LTS（x86_64）

### Graph Composer（`graph_composer-5.1.0_x86_64.deb`）

- 模組：Composer 5.1.0；功能：友善的編輯器檢視、檢視中的 Registry 清單、多種選項的圖編輯、圖開啟／儲存、屬性編輯器、Graph Launcher、Container Builder Launcher、Registry 選項、Extension Generator。
- 系統需求：x86_64、Ubuntu 24.04、Python 3.12、CUDA 12.8、支援 CUDA 的 GPU（如 RTX 2080／RTX 3080／T4／A100；Alpha 階段需 Vulkan 支援，如 Intel Iris Graphics 540 以上）、DeepStream SDK 8.0（使用 DeepStream extension 時）、Docker ≥ 19.03.3。
- 相依：Graph Composer Runtime。安裝：`sudo dpkg -i graph_composer-5.1.0_x86_64.deb`。

### Graph Composer Runtime（`graph_composer-runtime-5.1.0_x86_64.deb`）

| 模組 | 版本 | 功能 |
| --- | --- | --- |
| Graph execution engine | 5.1.0 | 載入並執行圖檔 |
| Registry | 1.1.0 | 本地與 NVIDIA 雲端儲存庫、CUDA 12.8（x86_64）變體、依語意化版本管理、命令列工具、為部署安裝圖 |
| Container Builder | 1.2.0 | 命令列工具、為圖建立容器映像、支援 .deb／PyPi／.tgz 套件 |

系統需求同上（不含 DeepStream SDK）。安裝：`sudo dpkg -i graph_composer-runtime-5.1.0_x86_64.deb`。

## Ubuntu 24.04 LTS（ARM64 Jetson）

只提供 Runtime（`graph_composer-runtime-5.1.0_arm64.deb`）：Graph execution engine 5.1.0、Registry 1.1.0（NVIDIA 雲端儲存庫、CUDA 13.0（aarch64）變體）、Container Builder 1.2.0。系統需求：Jetson、Ubuntu 24.04、Python 3.12、JetPack 7.0、CUDA 13.0、iGPU、DeepStream SDK 8.0（使用 DeepStream extension 時）。安裝：`sudo dpkg -i graph_composer-runtime-5.1.0_arm64.deb`。

## WSL Ubuntu 24.04 LTS（x86_64）

安裝方式與原生 Ubuntu 24.04 相同。

> 注意：**WSL 不支援 Composer UI**。

> 與 DeepStream 7.1 的差異：作業系統由 Ubuntu 22.04 升級為 24.04，Python 3.10→3.12，CUDA 12.6→12.8／13.0，Graph Composer 版本由 4.1.0 升級為 5.1.0；7.1 另提供 Windows 10 版 Composer 安裝程式，8.0 官方頁面未再列出。
