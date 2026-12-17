---
title: "DeepStream 8.0 Inference Builder 概覽"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_Inference_Builder.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: Inference Builder 以單一 YAML 自動產生跨框架端到端推論管線／微服務的工具概覽、環境設定與範例
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/InferenceBuilder
tags:
  - DeepStream
  - InferenceBuilder
  - NVIDIA
---

Inference Builder 是開源工具，可自動產生跨多種 AI 框架的**端到端推論管線**，支援無縫整合自訂邏輯，並能把整條管線封裝成可部署的容器映像檔。

使用者只需提供**單一 YAML 設定檔**，定義管線：模型選擇、輸入輸出格式、後端推論引擎，以及自訂的前處理／後處理程式。輸出可以是獨立的 Python 應用程式；若指定了伺服器類型並提供 OpenAPI 規格，則輸出為微服務（microservice）。

> 本頁只是快速概覽；詳細用法與運作方式請見 Inference Builder 的 README。

## 環境設定

建議使用 Ubuntu Desktop 24.04 與 Python 3.12。

```bash
git clone https://github.com/NVIDIA-AI-IOT/inference_builder
cd inference_builder
git submodule update --init --recursive          # 取得子模組

sudo apt update
sudo apt install -y protobuf-compiler python3.12-dev python3.12-venv
python -m venv .venv                              # 建立虛擬環境
source .venv/bin/activate
pip3 install -r requirements.txt
```

## 範例入門

範例在 `builder/samples/` 目錄，各子目錄的 `README.md` 有詳細步驟。先備妥 Docker 環境，需要 Docker、Docker Compose 與 NVIDIA Container Toolkit：

- 確認 `/etc/docker/daemon.json` 已加入 `nvidia` runtime（`"runtimes": {"nvidia": {"args": [], "path": "nvidia-container-runtime"}}`），才能執行 GPU 容器。
- 系統要有 `docker` 群組（`getent group docker` 檢查）；目前使用者要屬於該群組，否則執行 `sudo usermod -aG docker $USER`，再登出登入。
- 部分範例模型來自 NGC，其中有些需要有效訂閱；請安裝 NGC CLI 並依其指南設定。

> 雖然 Inference Builder 可搭配 Ampere、Hopper、Blackwell 架構，但實際硬體需求由範例的模型與後端決定；例如 Qwen2.5-7B-Instruct 搭配 TensorRT-LLM 後端需要極大的 GPU 記憶體，只能跑在 H100 與 B200。

## 範例（依後端分類）

| 後端 | 名稱 | 說明 | 模型 | 輸出 |
| --- | --- | --- | --- | --- |
| DeepStream | `ds_app` | 以 Inference Builder 建出的 DeepStream 應用程式 | TAO 電腦視覺模型 | 命令列應用程式 |
| DeepStream | `tao` | NVIDIA TAO 電腦視覺的推論微服務 | TAO 電腦視覺模型 | 微服務 |
| Triton／TensorRT | `changenet` | 使用 TAO Visual-ChangeNet 做分割的推論微服務 | Visual ChangeNet | 微服務 |
| TensorRT | `nvclip` | 提供影像與文字嵌入的微服務 | NVCLIP | 微服務 |

相關：[[DS800-SM-01-Intro]]、[[DS800-GC-01-Overview]]。
