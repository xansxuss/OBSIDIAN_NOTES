---
title: DeepStream 6.4 入門指南 Ch3 - Quickstart Guide
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_Quickstart.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DeepStream 6.4 Jetson/x86平台安裝流程：JetPack 6.0 DP前置需求、librdkafka編譯、四種SDK安裝方式。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/GettingStarted
tags:
  - DeepStream
  - deepstream-6.4
  - GettingStarted
  - Installation
  - nvidia
---

# DeepStream 6.4 入門指南 Ch3 - Quickstart Guide

## Jetson 平台安裝前置準備

### 安裝 Jetson SDK 元件
透過 **NVIDIA SDK Manager**（下載自 developer.nvidia.com/embedded/jetpack）安裝 **JetPack 6.0 DP**（對應 L4T r36.2 release）；若使用 Jetson Orin Nano 開發套件，也可直接下載已內含 CUDA/TensorRT/cuDNN 的 SD 卡映像檔。安裝 JetPack 6.0 DP 會一併確保最新的 NVIDIA BSP（Board Support Package）套件已安裝。

### 安裝相依套件：librdkafka
DeepStream 的 Kafka 訊息代理（message broker）功能相依於 `librdkafka`，需手動編譯安裝：

```bash
cd librdkafka
git checkout tags/v2.2.0
./configure --enable-ssl
make
sudo make install
```
編譯完成後，將產生的函式庫複製到 DeepStream 安裝目錄：

```bash
sudo mkdir -p /opt/nvidia/deepstream/deepstream-6.4/lib
sudo cp /usr/local/lib/librdkafka* /opt/nvidia/deepstream/deepstream-6.4/lib
sudo ldconfig
```

## 安裝 DeepStream SDK（四種方式）

| 方式 | 說明 |
|------|------|
| 方式一：SDK Manager | 在「Additional SDKs」區段勾選 DeepStreamSDK，連同 JetPack 6.0 DP 軟體元件一併安裝 |
| 方式二：DeepStream tar 套件 | 從 NGC（`catalog.ngc.nvidia.com/orgs/nvidia/resources/deepstream`）下載 `deepstream_sdk_v6.4.0_jetson.tbz2`，於 Jetson 裝置上以 `sudo tar -xvf deepstream_sdk_v6.4.0_jetson.tbz2 -C /` 解壓，再進入 `/opt/nvidia/deepstream/deepstream-6.4` 執行 `sudo ./install.sh` |
| 方式三：Debian 套件 | 下載對應架構（x86/arm64）的 `.deb` 套件，以 `sudo apt-get install ./deepstream-6.4_6.4.0-1_<arch>.deb` 安裝 |
| 方式四：Docker 容器 | 直接使用官方容器映像，省去本機安裝步驟，詳見 [[DS640-GS-Ch4-Docker-Containers]] |

> 本機環境對照：使用者機器上 `/mnt/storage_1/deepstream_sdk_v6.4.0_x86_64.tbz2` 與 `deepstream-6.4_6.4.0-1_amd64.deb` 對應方式二、方式三；已解壓於 `/mnt/storage_1/extracted/deepstream-6.4/opt/nvidia/deepstream/deepstream-6.4/`，結構為標準的 `bin/lib/samples/sources/` 佈局。

## 相關筆記

- [[DS640-GS-Ch2-ReadmeFirst]] — 安裝前的必讀注意事項
- [[DS640-GS-Ch4-Docker-Containers]] — Docker 容器安裝方式
- [[DS640-RN]] — DS 6.4 Release Notes
