---
title: CUDA for Tegra Ch06 - CUDA Upgradable Package for Jetson
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-for-tegra-appnote/index.html#cuda-upgradable-package-for-jetson
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: Jetson 的 CUDA 升級套件（cuda-compat）：安裝方式、版本相容矩陣與錯誤碼 803／804。
categorization: processor_architecture/GPU/nvidia/CUDA/CUDAforTegra
tags:
  - CUDA
  - Jetson
  - JetPack
  - cuda-compat
  - upgrade-package
  - nvidia
---

# 第 6 章 CUDA Upgradable Package for Jetson

> 官方章節：6. CUDA Upgradable Package for Jetson（6.1 Installing the CUDA Upgrade Package〔6.1.1 Prerequisite、6.1.2 From Network Repositories or Local Installers〕、6.2 Deployment Considerations〔6.2.1 Use the Right Upgrade Package、6.2.2 Feature Exceptions、6.2.3 Check for Compatibility Support〕）
> 相關：[[CUDA-Tegra-Ch04-PortingConsiderations]]

- 自 **JetPack SDK 5.0** 起，提供「只升級 CUDA driver 與 toolkit」的路徑，不必重刷整個 JetPack。

## 6.1 Installing the CUDA Upgrade Package
### 6.1.1 Prerequisite
- Jetson 必須已安裝**相容的 JetPack 版本**（見 6.2.1）。

### 6.1.2 From Network Repositories or Local Installers
- 在 CUDA Downloads 頁面選 Linux-aarch64-jetson，用 local installer 或 network repo 安裝；升級套件會與對應 toolkit 一起安裝。
- 若應用在 host 端編譯，target 只需裝升級套件，可從 CUDA Repos 安裝對應 deb。以 11.8 為例：
  ```bash
  sudo apt-get install -y cuda-compat-11-8
  ```
  **這是磁碟空間（次級儲存）受限裝置的建議路徑。**
- 安裝位置在版本化的 toolkit 路徑，例如 `/usr/local/cuda-11.8/`（compat 檔在 `compat/`）。
- 升級套件包含：
  - `libcuda.so.*`：CUDA driver
  - `libnvidia-nvvm.so.*`：JIT-LTO（僅 CUDA 11.8 以後）
  - `libnvidia-ptxjitcompiler.so.*`：PTX 的 JIT 編譯器
  - `nvidia-cuda-mps-control`、`nvidia-cuda-mps-server`：CUDA MPS 控制與伺服器執行檔
- **注意**：套件只提供檔案，**不會設定系統**。

使用方式（官方範例）：
```bash
export PATH=/usr/local/cuda-11.8/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH
# 執行前把 compat 目錄放到前面，才會載入升級套件的 driver
LD_LIBRARY_PATH=/usr/local/cuda-11.8/compat:$LD_LIBRARY_PATH ./deviceQuery
```
- 同一系統**同一時間只能裝一個**升級套件；安裝新版會移除舊版。JetPack 原本的預設 driver 會保留，應用可用 `LD_LIBRARY_PATH` 選擇用哪一個。
- 使用 **MPS** 時，除了 `LD_LIBRARY_PATH` 還要設 `PATH` 以使用升級套件的 `nvidia-cuda-mps-*`；兩者必須與同一個升級套件的 driver 相配。
- 套件若與 JetPack 版本不相容，**安裝會失敗**。

## 6.2 Deployment Considerations
### 6.2.1 Use the Right Upgrade Package
- 升級套件以「它能支援的最高 toolkit 版本」命名。例：JetPack 5.0（11.4 driver）但需要 11.8 應用支援 → 裝 11.8 升級套件。
- 每個 CUDA 版本只支援特定的 JetPack：
  - **JetPack 5.x**：CUDA 11.4 為預設；11.8、12.0、12.1、12.2 可經升級套件使用；12.3 以後不支援（X）。
  - **JetPack 6.x**：CUDA 12.2 為預設；12.4、12.5、12.6 可用（12.3 為 X）。
- 相容性（C = 相容，X = 不相容）：
  - JetPack 5.x：預設 UMD 11.4 相容 Toolkit 11.4、11.8（Minor Version Compatibility）；升級到 11.8／12.0／12.1／12.2 的 UMD 向下相容舊 toolkit（Binary Compatibility），同版 toolkit 或較新 toolkit 則依 minor version compatibility（12.0 UMD 可跑 12.1、12.2 toolkit）。
  - JetPack 6.x：預設 UMD 12.2 可跑 toolkit 12.4／12.5／12.6（Minor Version Compatibility）；12.4／12.5／12.6 UMD 可向下跑較舊 toolkit（Binary Compatibility），並可跑稍新的（Minor Version Compatibility）。
- JetPack 5.x 的升級套件從 **CUDA 11.8** 起提供。

### 6.2.2 Feature Exceptions
- 升級套件**只更新 CUDA driver 介面**，JetPack 其他元件維持原樣。若新 driver 的某功能需要更新過的 JetPack 元件，可能無法運作並回報錯誤。

### 6.2.3 Check for Compatibility Support
- 升級路徑**只針對 CUDA**，JetPack 內其他 driver 仍是預設版本。良好的應用應檢查下列錯誤碼判斷升級是否被支援：
  - `CUDA_ERROR_SYSTEM_DRIVER_MISMATCH = 803`：升級後的 CUDA driver 與系統既有 driver 版本不符。
  - `CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE = 804`：系統已升級，但 CUDA 偵測到的硬體不支援此配置。

---
上一章：[[CUDA-Tegra-Ch05-EGLInteroperability]]｜索引：[[CUDAforTegra/_index|CUDA for Tegra 索引]]｜下一章：[[CUDA-Tegra-Ch07-cuDLA]]
