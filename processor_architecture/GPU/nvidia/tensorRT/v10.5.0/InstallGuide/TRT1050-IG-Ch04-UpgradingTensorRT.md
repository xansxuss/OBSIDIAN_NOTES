---
title: TensorRT 10.5.0 Installation Guide Ch04 - Upgrading TensorRT
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/install-guide/index.html#upgrading
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Installation Guide 第 4 章：升級支援範圍與各安裝方式的升級步驟。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InstallGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - install-guide
---

# 4. Upgrading TensorRT

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/install-guide/index.html#upgrading>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Installation-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]

## 升級原則

- 只支援從「與最近兩個公開 GA 版本相同或更新」的版本升級到最新版；其他舊版請逐步升級，或先解除安裝再重裝。
- 若安裝的是 EA 版，須先升到對應的 GA 版。

## 4.1 Linux 與 Windows

### 4.1.1 從 TensorRT 10.x.x 升級到 10.5.x

**Debian**

- Debian 套件設計成升級開發環境時，不會移除其他程式可能依賴的 runtime 元件：10.x.x → 10.5.x 時，函式庫（次版本範圍內）、sample、標頭都會更新。
- 跨主版本升級（例如 9.x → 10.x）時，兩個主版本的 runtime 套件會並存、不互相取代；只有開發套件（C++ 標頭、`.a`、無版本號的 `.so`）會被換成新主版本。
- 下載新的 local repo 後用 `apt-get` 升級：

```bash
os="ubuntuxx04"
tag="10.x.x-cuda-x.x"
sudo dpkg -i nv-tensorrt-local-repo-${os}-${tag}_1.0-1_amd64.deb
sudo cp /var/nv-tensorrt-local-repo-${os}-${tag}/*-keyring.gpg /usr/share/keyrings
sudo apt-get update
sudo apt-get install tensorrt
```

- 升級後確認存在 `/usr/src/tensorrt`，且 `dpkg-query -W tensorrt` 的版本為 `10.x.x.x`。**ONNX GraphSurgeon 已不含在 Debian 套件內**，可用 `apt-get purge onnx-graphsurgeon` 移除舊安裝。
- 若先前是用 tar 安裝，Debian 套件不會移除舊檔；除非要並存，建議先移除舊版，避免編譯時連到過時的函式庫。

**RPM**：行為同 Debian（runtime 並存、開發套件被取代）。升級指令：

```bash
os="rhelx"
tag="10.x.x-cuda-x.x"
sudo rpm -Uvh nv-tensorrt-local-repo-${os}-${tag}-1.0-1.x86_64.rpm
sudo yum clean expire-cache
sudo yum install tensorrt
```

升級後確認 `/usr/src/tensorrt` 存在，`rpm -q tensorrt` 版本為 `10.x.x.x`；ONNX GraphSurgeon 已不含在 RPM 套件內，可用 `yum erase onnx-graphsurgeon` 移除。

**tar 檔**

- 請安裝到新位置：tar 安裝可讓新舊完整版（標頭與函式庫）並存；若要取代舊版，請移除舊版。
- 更新 `LD_LIBRARY_PATH` 指向新安裝的 `lib`。
- 若先前是用 Debian 套件安裝，tar 安裝不會移除舊套件；除非要並存，建議先移除 `libnvinfer10`、`libnvinfer-dev`、`libnvinfer-samples` 等相關套件。

**zip 檔**

- 同樣安裝到新位置，可與舊版並存。
- 解壓縮後須更新 `PATH` 指向新位置，或把 DLL 複製到先前安裝 TensorRT 函式庫的位置（見 [[TRT1050-IG-Ch03-InstallingTensorRT]] 的 zip 安裝）。

---
上一篇：[[TRT1050-IG-Ch03-InstallingTensorRT]]｜索引：[[tensorRT/v10.5.0/InstallGuide/_index|索引]]｜下一篇：[[TRT1050-IG-Ch05-UninstallingTensorRT]]
