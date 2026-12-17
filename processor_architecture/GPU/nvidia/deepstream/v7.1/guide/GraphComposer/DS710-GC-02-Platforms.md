---
title: DeepStream 7.1 Graph Composer Supported Platforms
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/GraphComposer_Platforms.html
author: NVIDIA
published:
created: 2026-11-28
description: Graph Composer 4.1.0 支援平台（x86 / Jetson / Windows / WSL）、套件內容版本（GXE、Registry、Container Builder）與安裝指令。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - 安裝
---

# DeepStream 7.1 Graph Composer 支援平台

## 一、平台與版本

| 目標 | OS | Python | CUDA | 其他需求 | GPU | Docker |
|------|----|-------|------|---------|-----|--------|
| x86_64 | Ubuntu 22.04 LTS | 3.10 | 12.6 | DeepStream 7.1（只有 DS extension 需要） | CUDA GPU（RTX2080/3080、T4、A100）；Alpha：Vulkan（Intel Iris 540+） | 19.03.3+ |
| Jetson | Ubuntu 22.04 | 3.10 | 12.6 | JetPack 6.1、DeepStream 7.1 | iGPU | — |
| Windows 10 | — | — | — | 只有 Composer；**Alpha、僅遠端執行** | CUDA GPU 或 iGPU；Alpha Vulkan | — |
| WSL Ubuntu 22.04 | Ubuntu 22.04 | — | — | 與原生相同的 deb 安裝流程 | — | — |

- Docker 需 **NVIDIA Container Toolkit**
- **WSL 不支援 Composer UI**

## 二、套件

| 套件 | 目標 | 內容 | 備註 |
|------|------|------|------|
| `graph_composer-4.1.0_x86_64.deb` | x86_64 | Composer 4.1.0 | 依賴 runtime 套件 |
| `graph_composer-runtime-4.1.0_x86_64.deb` | x86_64 | GXE 4.1.0、Registry 1.1.0、Container Builder 1.2.0 | Registry 支援本地 + NVIDIA Cloud（CUDA 12.6 變體） |
| `graph_composer-runtime-4.1.0_arm64.deb` | Jetson | GXE 4.1.0、Registry 1.1.0、Container Builder 1.2.0 | 僅 NVIDIA Cloud（CUDA 12.6 aarch64） |
| `graph_composer_installer_4.1.0.exe` | Windows 10 | Composer 4.1.0 | 安裝程式 |

- **Composer 4.1.0 功能**：編輯器、registry 清單、開啟 / 儲存圖、屬性編輯器、Graph Launcher、Container Builder Launcher、registry 選項、Extension Generator
- **Runtime 功能**：載入 / 執行圖、registry CLI 與 graph install、CB CLI（支援 .deb、PyPI、.tgz 套件）

## 三、安裝

```bash
# x86_64：先 runtime（Composer 的前提）
sudo dpkg -i graph_composer-runtime-4.1.0_x86_64.deb
# x86_64：Composer
sudo dpkg -i graph_composer-4.1.0_x86_64.deb
# Jetson：只有 runtime
sudo dpkg -i graph_composer-runtime-4.1.0_arm64.deb
```

- Windows：執行 `graph_composer_installer_4.1.0.exe`
- WSL：同原生 x86_64 步驟
- 下載位置：NGC `gxf_and_gc` 資源頁（官方頁面連結為佔位文字）

## 相關筆記

- [[DS710-GC-03-App-Dev-Workflow]]
- [[DS710-GC-11-Containers]]
