---
title: TensorRT 10.5.0 Installation Guide Ch05 - Uninstalling TensorRT
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/install-guide/index.html#uninstalling
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Installation Guide 第 5 章：各安裝方式的解除安裝指令。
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

# 5. Uninstalling TensorRT

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/install-guide/index.html#uninstalling>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Installation-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]

## 解除安裝方式

- **PyPI 安裝**：必須明確移除相依的 Python 模組才能完整解除安裝；CUDA 12.x 範例：

```bash
python3 -m pip uninstall tensorrt tensorrt-cu12 tensorrt-cu12-bindings tensorrt-cu12-libs
```

- **tar 安裝**：刪除解壓縮出的檔案，並把 `LD_LIBRARY_PATH` 還原。
- **zip 安裝**：刪除解壓縮出的檔案，並從 `PATH` 移除新增的路徑。
- **以 tar / zip 安裝的 Python wheel**：

```bash
sudo python3 -m pip uninstall tensorrt
sudo python3 -m pip uninstall tensorrt_lean
sudo python3 -m pip uninstall tensorrt_dispatch
```

- **Debian / RPM 安裝**：移除 `libnvinfer10` 與相關套件：

```bash
sudo apt-get purge "libnvinfer*"
sudo apt-get purge "nv-tensorrt-local-repo*"
# RPM 系統則用
sudo yum erase "libnvinfer*"
sudo yum erase "nv-tensorrt-local-repo*"
```

---
上一篇：[[TRT1050-IG-Ch04-UpgradingTensorRT]]｜索引：[[tensorRT/v10.5.0/InstallGuide/_index|索引]]｜下一篇：[[TRT1050-IG-Ch06-Troubleshooting]]
