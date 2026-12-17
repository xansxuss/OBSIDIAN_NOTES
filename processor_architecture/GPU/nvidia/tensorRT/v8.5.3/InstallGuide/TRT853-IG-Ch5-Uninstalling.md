---
title: TRT 8.5.3 安裝指南 Ch5 — 解除安裝 TensorRT
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/install-guide/index.html#uninstalling
author: NVIDIA
published: 2024-01-01
created: 2026-11-20
description: TensorRT 8.5.3 解除安裝步驟：Debian/RPM/Tar/Zip 各方式與 Python wheel 的移除指令
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/InstallGuide
tags:
  - TensorRT
  - TRT8.5.3
  - 安裝指南
  - 解除安裝
---

# TRT 8.5.3 安裝指南 Ch5 — 解除安裝 TensorRT

> 導覽：[[TRT853-IG-Ch4-Upgrading|← Ch4 升級]] | [[TRT853-IG-Ch6-InstallingPyCUDA|Ch6 安裝 PyCUDA →]]

## 5. 解除安裝 TensorRT

### Tar 檔 / Zip 檔解除安裝

- **Tar 檔**：直接刪除解壓縮的目錄，並將 `LD_LIBRARY_PATH` 恢復原值
- **Zip 檔**：直接刪除解壓縮的目錄，並從 `PATH` 移除新增的路徑

---

### Debian 套件解除安裝

依序執行以下步驟：

```bash
# 1. 移除 libnvinfer 相關套件
sudo apt-get purge "libnvinfer*"
sudo apt-get purge "nv-tensorrt-local-repo*"

# 2. 移除 graphsurgeon 與 onnx-graphsurgeon
sudo apt-get purge graphsurgeon-tf onnx-graphsurgeon

# 若只移除 uff-converter-tf
sudo apt-get purge uff-converter-tf

# 清理剩餘相依
sudo apt-get autoremove

# 3. 移除 Python TensorRT wheel
sudo pip3 uninstall tensorrt

# 4. 移除 Python UFF wheel
sudo pip3 uninstall uff

# 5. 移除 Python GraphSurgeon wheel
sudo pip3 uninstall graphsurgeon

# 6. 移除 Python ONNX GraphSurgeon wheel
sudo pip3 uninstall onnx-graphsurgeon
```

---

### RPM 套件解除安裝

```bash
# 1. 移除 libnvinfer 相關套件
sudo yum erase "libnvinfer*"
sudo yum erase "nv-tensorrt-local-repo*"

# 2. 移除 graphsurgeon 與 onnx-graphsurgeon
sudo yum erase graphsurgeon-tf onnx-graphsurgeon
sudo yum erase uff-converter-tf
sudo yum autoremove

# 3. 移除 Python 套件（同 Debian）
sudo pip3 uninstall tensorrt uff graphsurgeon onnx-graphsurgeon
```
