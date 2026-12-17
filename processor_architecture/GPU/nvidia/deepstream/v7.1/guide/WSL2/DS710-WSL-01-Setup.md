---
title: DeepStream 7.1 On WSL2
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_on_WSL2.html
author: NVIDIA
published:
created: 2026-11-23
description: 在 Windows 11 WSL2 上以 Docker 執行 DeepStream 7.1：前置條件（GeForce/Quadro、驅動 546.65）、安裝 Ubuntu 22.04、Docker、NVIDIA Container Toolkit 與驗證。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/WSL2
tags:
  - DeepStream
  - deepstream-7.1
  - WSL2
  - Docker
  - Windows
---

# DeepStream 7.1 On WSL2

## 一、前置條件

| 項目 | 需求 |
|------|------|
| 作業系統 | Windows 11 + NVIDIA GPU |
| GPU | **僅 GeForce / Quadro（WDDM 模式）**；Tesla / 資料中心 GPU 不支援 |
| 驅動 | Windows 版 NVIDIA 驅動；官方驗證 **GameReady 546.65**（RTX-3080 / RTX-3090 / RTX-A6000） |
| WSL | 從 GitHub microsoft/WSL 安裝 **Store 版 WSL2**；不要用部分 Windows 內建 `wsl --install` 的功能受限版本 |

> ⚠️ 只在 Windows 安裝驅動，**不要在 WSL 內安裝任何 Linux 顯示驅動**。
>
> 論壇回覆：DS 7.1 on WSL2 只在 Ubuntu 22.04 + 驅動 546.65 測試過；較新驅動出問題時，官方建議改用 DS 8.0（驅動 572.60）。

## 二、安裝 Ubuntu（系統管理員終端機）

```powershell
wsl --list --online
wsl --install Ubuntu-22.04
wsl --list
wsl -d Ubuntu-22.04
```

- 可能需要重開機；若 `wsl --list` 沒出現 Ubuntu，重跑安裝指令
- 依提示設定帳號密碼

## 三、Ubuntu 內安裝 Docker 與 NVIDIA Container Toolkit

先確認 GPU 可見：

```bash
nvidia-smi        # 失敗則先修正 Windows 驅動
```

### Docker Engine

```bash
sudo apt-get update
sudo apt-get install -y apt-transport-https ca-certificates curl gnupg-agent software-properties-common
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo apt-key add -
sudo apt-key fingerprint 0EBFCD88
sudo add-apt-repository "deb [arch=amd64] https://download.docker.com/linux/ubuntu $(lsb_release -cs) stable"
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io --fix-missing

sudo docker run hello-world   # 驗證
sudo dockerd &                # 若 Docker 服務未啟動
```

### NVIDIA Container Toolkit

```bash
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

## 四、執行 DeepStream 容器

```bash
sudo docker pull nvcr.io/nvidia/deepstream:7.1-triton-multiarch

sudo apt install x11-xserver-utils
xhost +

sudo docker run -it --privileged --rm --name=docker --net=host --gpus all \
  -e DISPLAY=$DISPLAY -e CUDA_CACHE_DISABLE=0 --device /dev/snd \
  -v /tmp/.X11-unix/:/tmp/.X11-unix \
  nvcr.io/nvidia/deepstream:7.1-triton-multiarch
```

## 五、驗證（容器內）

```bash
deepstream-app --version

# 解碼播放
cd /opt/nvidia/deepstream/deepstream/samples/streams
gst-launch-1.0 filesrc location=sample_720p.mp4 ! qtdemux ! h264parse ! nvv4l2decoder ! nveglglessink -v

# 參考應用
cd /opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app
deepstream-app -c source30_1080p_dec_infer-resnet_tiled_display_int8.txt
```

顯示視窗大小隨螢幕解析度不同，可自行調整。

## 六、已知限制

- 不支援 Tesla / 資料中心 GPU
- 部分 Windows 內建的 `wsl --install` 映像功能受限
- 只驗證驅動 546.65 + RTX-3080/3090/A6000 組合

## 相關筆記

- [[DS710-WSL-02-FAQ]] — WSL 常見問題
- [[DS710-GS-Ch5-Docker-Containers]] — 容器清單
- [[DS800-WSL2]] — DS 8.0 版本（Ubuntu 24.04 渲染問題）
