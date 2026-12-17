---
title: DeepStream 7.1 Ch3 安裝指南
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Installation.html
author: NVIDIA
published: 2024-10-22
created: 2026-11-23
description: DeepStream 7.1 在 Jetson、x86 dGPU、ARM SBSA 平台的前置需求、安裝步驟與 Docker 部署方式。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GettingStarted
tags:
  - DeepStream
  - deepstream-7.1
  - Installation
  - Jetson
  - x86
  - Docker
  - nvidia
---

# DeepStream 7.1 Ch3 安裝指南

## 支援平台總覽

| 平台 | 支援硬體 | 作業系統 |
|------|----------|----------|
| Jetson | AGX Orin、Orin NX、Orin Nano | L4T Ubuntu 22.04（JetPack 6.1 GA / L4T 36.4） |
| x86 dGPU | T4、A2、A10、A30、A100、RTX Ampere、Hopper、ADA（不含 V100） | Ubuntu 22.04 |
| ARM SBSA（Alpha） | IGX/dGPU、GH100、GH200 | 不支援 RHEL |

> 官方建議：24x7 全天候運行場景，建議使用 Enterprise GPU。

---

## 一、Jetson 安裝

### 前置需求

1. 透過 NVIDIA SDK Manager 安裝 **JetPack 6.1 GA**（Orin Nano 開發套件的 SD 卡映像檔已內建 CUDA、TensorRT、cuDNN）
2. **升級 glib 至 2.76.6 以上** — Ubuntu 22.04 預設的 glib 2.0～2.72 有已知 bug，可能導致程式異常中止
3. 安裝必要 apt 套件：`libssl`、GStreamer 插件、`libgstrtspserver`、`libjansson4`、`libyaml-cpp-dev`
4. 自行編譯安裝 **librdkafka v2.2.0**（Kafka adaptor 用），並將函式庫複製至 `/opt/nvidia/deepstream/deepstream/lib`
5. 執行 `update_rtpmanager.sh`，避免 RTSP 串流發生 EOS 卡死問題

### 安裝方式（三選一）

```bash
# 方法一：SDK Manager
# 於 "Additional SDKs" 區段勾選 DeepStreamSDK

# 方法二：Tar 封裝
sudo tar -xvf deepstream_sdk_v7.1.0_jetson.tbz2 -C /
cd /opt/nvidia/deepstream/deepstream-7.1
sudo ./install.sh
sudo ldconfig

# 方法三：Debian 套件
sudo apt-get install ./deepstream-7.1_7.1.0-1_arm64.deb
```

---

## 二、x86 dGPU 安裝（Ubuntu 22.04）

### 前置需求

| 項目 | 版本 |
|------|------|
| GStreamer | 1.20.3 |
| NVIDIA 驅動（Data Center） | 535.183.06 |
| NVIDIA 驅動（RTX） | 560.35.03 |
| CUDA | 12.6 |
| TensorRT | 10.3.0.26 |

### 安裝步驟

1. **移除舊版 DeepStream**：
   - 3.0 以前版本 → 手動 `rm` 移除
   - 4.0 以後版本 → 於 `/opt/nvidia/deepstream/deepstream/` 執行 `uninstall.sh`
2. 升級 glib 至 2.76.6 以上（與 Jetson 相同）
3. 安裝必要 apt 套件：`libgles2-mesa-dev`、`protobuf-compiler`、`gcc`、`make`、`git`、`python3`
4. 從 NVIDIA apt repository 安裝 **CUDA Toolkit 12.6**
5. 安裝驅動前，**先停止 gdm / lightdm / Xorg**，並加上 `--no-cc-version-check` 參數
6. 安裝 **TensorRT 10.3.0.26**，需釘選版本字串 `10.3.0.26-1+cuda12.5`
7. 編譯安裝 **librdkafka v2.2.0**

### 安裝方式（三選一）

```bash
# 方法一：Debian 套件
sudo apt-get install ./deepstream-7.1_7.1.0-1_amd64.deb

# 方法二：Tar 封裝
sudo tar -xvf deepstream_sdk_v7.1.0_x86_64.tbz2 -C /
cd /opt/nvidia/deepstream/deepstream-7.1
sudo ./install.sh
sudo ldconfig

# 方法三：Docker 容器（見下方章節）
```

---

## 三、ARM SBSA dGPU 安裝（Alpha）

前置需求：
- NVIDIA 驅動（535.183.06 或 560.35.03）
- Docker
- NVIDIA Container Toolkit

> 官方文件未提供 Docker 以外的獨立安裝流程，僅支援容器化部署。

### Docker 指令

```bash
docker pull nvcr.io/nvidia/deepstream:7.1-triton-arm-sbsa

docker run --runtime=nvidia --gpus all --privileged \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  nvcr.io/nvidia/deepstream:7.1-triton-arm-sbsa
```

**Data Center GPU 顯示輸出注意事項**：容器內需額外安裝 `cuda-toolkit-12-2`，並切換 CUDA 版本：

```bash
update-alternatives --set cuda /usr/local/cuda-12.2
update-alternatives --display cuda   # 確認目前作用中版本
```

> x86 容器部署請參考另外的 Docker Containers 章節（本頁未提供具體指令）。

---

## 四、安裝驗證

```bash
# 確認 glib 版本
pkg-config --modversion glib-2.0
```

安裝完成後，比對輸出結果與 Quickstart Guide 中「Expected output (deepstream-app)」章節（Jetson 與 x86 各有獨立連結）。

## 相關筆記

- [[DS710-GS-Ch1-Welcome]] — DS 7.1 文件總覽
- [[DS710-GS-Ch2-Migration-Guide]] — TensorRT 10.3.0.26 相容性與模型遷移
- [[DS800-WSL2]] — DS 8.0 WSL2 安裝（可對照 Windows 部署流程）
