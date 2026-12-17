---
title: "DeepStream 8.0 WSL2 部署指南"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_on_WSL2.html
author: NVIDIA
published: 2025-01-01
created: 2026-11-20
description: 在 Windows 11 WSL2 環境中透過 Docker 執行 DeepStream 8.0 容器的完整安裝步驟與限制說明
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/WSL2
tags:
  - DeepStream
  - WSL2
  - Docker
  - Windows
  - NVIDIA
---

## 前置條件

- **作業系統**：Windows 11（含 NVIDIA GPU）
- **支援 GPU**：GeForce 或 Quadro（WDDM 模式）
  > ⚠️ Tesla / Datacenter GPU **不支援** WSL2
- **驗證組合**：GameReady Driver 572.60 + RTX 3050
- **WSL2**：從 [microsoft/WSL](https://github.com/microsoft/WSL/releases) 下載最新穩定版（驗證版本：2.5.10.0.x64）
  > ⚠️ 不要使用 `wsl --install` 內建版本（功能受限）

---

## 安裝步驟

### 1. 安裝 NVIDIA Windows 驅動

1. 至 [NVIDIA 驅動下載](https://www.nvidia.com/Download/index.aspx) 下載對應 GPU 的驅動
2. 安裝時選 **Advanced → Perform Clean Installation**
3. **只在 Windows 安裝驅動，不要在 WSL 內安裝 Linux 顯示驅動**

---

### 2. 設置 WSL2（以系統管理員開啟終端機）

```powershell
# 查看可用 Linux 映像
wsl --list --online

# 安裝 Ubuntu 24.04（DS 8.0 需求）
wsl --install Ubuntu-24.04
```

> 若提示重啟，重啟後以 `wsl --list` 確認安裝；若 Ubuntu 不在清單中則重新安裝。

```bash
# 啟動 Ubuntu
wsl -d Ubuntu-24.04

# 驗證 GPU 在 WSL 內可見
nvidia-smi
```

> 若 `nvidia-smi` 失敗，表示 Windows 驅動安裝有問題，需先修復再繼續。

---

### 3. 安裝 Docker Engine

```bash
sudo apt-get update
sudo apt-get install -y \
    apt-transport-https ca-certificates curl \
    gnupg-agent software-properties-common

# 新增 Docker GPG 金鑰與 repository
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo apt-key add -
sudo add-apt-repository "deb [arch=amd64] https://download.docker.com/linux/ubuntu $(lsb_release -cs) stable"

sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io --fix-missing

# 若 Docker 服務未啟動
sudo dockerd &

# 驗證安裝
sudo docker run hello-world
```

---

### 4. 安裝 NVIDIA Container Toolkit

```bash
distribution=ubuntu24.04   # 注意：此為官方建議的 workaround

curl -s -L https://nvidia.github.io/libnvidia-container/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

sudo systemctl restart docker
```

---

### 5. 拉取並執行 DeepStream 容器

```bash
# 拉取映像
sudo docker pull nvcr.io/nvidia/deepstream:8.0-triton-multiarch

# 允許 X11 轉發
sudo apt install x11-xserver-utils
xhost +

# 啟動容器（x86_64 WSL2 主機）
sudo docker run -it --rm \
    --privileged \
    --net=host \
    --gpus all \
    -e DISPLAY=$DISPLAY \
    -e CUDA_CACHE_DISABLE=0 \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video,graphics \
    --device /dev/snd \
    -v /tmp/.X11-unix/:/tmp/.X11-unix \
    -v /usr/lib/wsl/lib/libnvidia-encode.so.1:/usr/lib/x86_64-linux-gnu/libnvidia-encode.so.1:ro \
    nvcr.io/nvidia/deepstream:8.0-triton-multiarch
```

> `-v /usr/lib/wsl/lib/...` 的容器目標路徑適用 x86_64 WSL2 主機。

---

### 6. 驗證

```bash
# 確認版本
deepstream-app --version-all

# 測試解碼 / 編碼 pipeline
cd /opt/nvidia/deepstream/deepstream/samples/streams
gst-launch-1.0 ...    # 應產生 filedump.mp4

# 執行範例應用（輸出至檔案，繞過顯示問題）
cd /opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app
# 編輯設定檔：停用 [sink0]，啟用 [sink1]（檔案輸出）
deepstream-app -c source30_1080p_dec_infer-resnet_tiled_display.txt
# 應產生 out.mp4
```

---

## 已知限制

| 項目 | 說明 |
|------|------|
| GPU 支援 | 僅 GeForce / Quadro（WDDM 模式），Tesla / Datacenter GPU **不支援** |
| Linux 驅動 | 不支援在 WSL 內安裝 Linux 顯示驅動，只用 Windows 側驅動 |
| 顯示輸出 | Ubuntu 24.04 容器中 `nveglglessink` 等插件有已知渲染問題，建議改用 `filesink` 輸出至檔案 |

---

## 快速參考

```bash
# WSL 狀態查看
wsl --list --verbose

# 容器內驗證 GPU
nvidia-smi

# 播放輸出影片
# 在 Windows 以任意媒體播放器開啟 WSL 路徑下的 .mp4 檔案
```
