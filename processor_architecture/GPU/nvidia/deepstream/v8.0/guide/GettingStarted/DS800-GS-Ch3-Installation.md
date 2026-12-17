---
title: "DeepStream 8.0 — Getting Started Ch3：Installation"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_Installation.html
author:
published:
created: 2026-11-20
description: DeepStream 8.0 在 dGPU（x86/Ubuntu）與 Jetson 平台的安裝方式與前置需求
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GettingStarted
tags:
  - DeepStream
  - NVIDIA
  - 安裝
  - Jetson
  - dGPU
  - Ubuntu
---

## 支援平台

| 平台 | 硬體 |
|------|------|
| dGPU x86 | T4、Ampere、Hopper、Ada、Blackwell |
| dGPU ARM SBSA | GH200、GB200 |
| Jetson | AGX Thor（JetPack 7.0 GA） |

> 生產環境建議使用企業級 GPU，消費級（GeForce）不適合 24/7 連續部署。

---

## Jetson 安裝

### 前置需求
安裝 **JetPack 7.0 GA**（包含最新 BSP 套件）：
```bash
sudo apt-get install librdkafka-dev
```

### 方式一：SDK Manager
在 SDK Manager 的「Additional SDKs」選取 DeepStreamSDK，與 JP 7.0 GA 一同安裝。

### 方式二：tar 套件
```bash
# 下載：https://catalog.ngc.nvidia.com/orgs/nvidia/resources/deepstream
sudo tar -xvf deepstream_sdk_v8.0.0_jetson.tbz2 -C /
cd /opt/nvidia/deepstream/deepstream-8.0
sudo ./install.sh
sudo ldconfig
```

### 方式三：Debian 套件
```bash
# 下載 deepstream-8.0_8.0.0-1_arm64.deb
sudo apt-get install ./deepstream-8.0_8.0.0-1_arm64.deb
```

### 方式四：Docker 容器
見 [[Ch5-Docker-Containers]]

---

## dGPU（x86 Ubuntu）安裝

### 前置需求
- CUDA 12.8
- Ubuntu 24.04 LTS（DS 8.0 新增支援）

### 安裝 Debian 套件
```bash
# 下載 deepstream-8.0_8.0.0-1_amd64.deb
# https://catalog.ngc.nvidia.com/orgs/nvidia/resources/deepstream
sudo apt-get install ./deepstream-8.0_8.0.0-1_amd64.deb
```

### RTP Manager 修正
安裝相依套件後，執行一次修正腳本：
```bash
/opt/nvidia/deepstream/deepstream/update_rtpmanager.sh
```

---

## 安裝後驗證

參考 [[Ch4-Quickstart]] 的 `deepstream-app` 執行步驟，確認輸出正常。

## 相關筆記

- [[Ch2-Migration-Guide]] — 從 7.1 升級
- [[Ch4-Quickstart]] — 快速驗證
- [[Ch5-Docker-Containers]] — 容器部署
