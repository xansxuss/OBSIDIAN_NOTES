---
title: TRT 8.5.3 QSG Ch2 — Installing TensorRT
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/quick-start-guide/index.html#installing
author: NVIDIA
published: 2024-01-01
created: 2026-11-20
description: TensorRT 8.5.3 三種主要安裝方式：Container、Debian 套件、pip wheel
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/QuickStartGuide
tags:
  - TensorRT
  - TensorRT-8.5.3
  - QuickStartGuide
  - nvidia
  - 安裝
  - Debian
  - pip
---

# TRT 8.5.3 QSG Ch2 — Installing TensorRT

**導覽**：← [[TRT853-QSG-Ch1-Introduction]] | → [[TRT853-QSG-Ch3-TensorRTEcosystem]]

> 完整安裝細節請參考 [[TRT853-IG-Ch3-Installing]]

---

## 安裝方式概覽

| 方式 | 說明 |
|---|---|
| Container | NGC 雲端優化映像檔，推薦自動化部署 |
| Debian 套件 | 完整開發環境（C++ API + Python API + 範例） |
| pip wheel | 純 Python 環境，最簡單，不含 C++ 標頭檔 |

---

## 2.1 Container 安裝

NVIDIA 在各大雲端平台（AWS / GCP / Azure）發布 GPU 最佳化虛擬機器映像檔（VMI），內含 cuDNN 的 CUDA container。

- 在 NGC 網站選擇合適的 container 與 tag
- 適合 A100、V100、T4 GPU 的 DL/ML/HPC 工作負載

---

## 2.2 Debian 本機安裝

**前置條件**
- CUDA：11.0u3 ～ 12.4u1（多版本支援）
- cuDNN 8.9.7（lean/dispatch runtime 安裝可選）

**安裝步驟**

```bash
os="ubuntuxx04"
tag="10.x.x-cuda-x.x"
sudo dpkg -i nv-tensorrt-local-repo-${os}-${tag}_1.0-1_amd64.deb
sudo cp /var/nv-tensorrt-local-repo-${os}-${tag}/*-keyring.gpg /usr/share/keyrings/
sudo apt-get update
```

**按需求選擇安裝目標**

| 需求 | 指令 |
|---|---|
| 完整 C++ + Python runtime | `sudo apt-get install tensorrt` |
| 僅 Lean runtime (C++) | `sudo apt-get install libnvinfer-lean10 libnvinfer-vc-plugin10` |
| Lean runtime Python | `sudo apt-get install python3-libnvinfer-lean` |
| Dispatch runtime (C++) | `sudo apt-get install libnvinfer-dispatch10 libnvinfer-vc-plugin10` |
| Dispatch runtime Python | `sudo apt-get install python3-libnvinfer-dispatch` |
| 所有 Python 套件（無範例） | `python3 -m pip install numpy && sudo apt-get install python3-libnvinfer-dev` |
| onnx-graphsurgeon | `python3 -m pip install numpy onnx && sudo apt-get install onnx-graphsurgeon` |

**驗證安裝**

```bash
dpkg-query -W tensorrt
# 預期輸出：tensorrt  10.0.1.x-1+cuda12.4
```

---

## 2.3 pip（Python Package Index）安裝

**特色**
- 所需函式庫已包含在 Python wheel 中
- **不含** C++ 標頭檔（無法編譯 plugin）
- 支援 Python 3.8 ～ 3.12，Linux x86_64 only

**安裝步驟**

```bash
python3 -m pip install --upgrade pip
python3 -m pip install wheel
python3 -m pip install --upgrade tensorrt
```

模組組成：
- `tensorrt_libs`：TensorRT 函式庫
- `tensorrt_bindings`：對應 Python 版本的繫結
- `tensorrt`：前端套件（自動拉取依賴）

選用（僅需執行預建 engine 時）：

```bash
python3 -m pip install --upgrade tensorrt_lean
python3 -m pip install --upgrade tensorrt_dispatch
```

附加 `-cu11` 或 `-cu12` 可指定 CUDA 大版本（預設 CUDA 12.x）

**驗證安裝**

```python
import tensorrt
print(tensorrt.__version__)
assert tensorrt.Builder(tensorrt.Logger())
```

驗證 lean/dispatch：

```python
import tensorrt_lean as trt
print(trt.__version__)
assert trt.Runtime(trt.Logger())
```
