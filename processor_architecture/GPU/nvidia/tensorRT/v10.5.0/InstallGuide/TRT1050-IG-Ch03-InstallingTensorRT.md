---
title: TensorRT 10.5.0 Installation Guide Ch03 - Installing TensorRT
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/install-guide/index.html#installing
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Installation Guide 第 3 章：PyPI、Debian、RPM、tar、zip 安裝與其他安裝管道。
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

# 3. Installing TensorRT

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/install-guide/index.html#installing>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Installation-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]

## 本章重點

可選的安裝方式：Debian / RPM 套件、Python wheel（PyPI）、tar 檔、zip 檔（Windows）；另有 NIM、容器、JetPack、DRIVE OS 等其他來源。

### 各方式比較

- **Debian / RPM**：自動安裝相依套件；但需 `sudo` / root、無法指定安裝位置、CUDA Toolkit 也必須以 Debian / RPM 安裝、同時只能存在一個次版本。
- **tar 檔**：較有彈性，可並存多個版本；但相依套件與 `LD_LIBRARY_PATH` 要自己管理。

### TensorRT 版本規則

TensorRT 是由各自獨立版本號的元件組成：

| 元件 | 10.4.0 → 10.5.0 | 版本號意義 |
|------|----------------|------------|
| TensorRT 產品 | 10.4.0 → 10.5.0 | 有重大新功能 +1.0.0；功能改進 +0.1.0 |
| `nvinfer`（函式庫、標頭、sample、文件） | 10.4.0 → 10.5.0 | API / ABI 不相容變更 +1.0.0；向下相容變更 +0.1.0 |
| `nvinfer-lean`、`nvinfer-dispatch` | 同上 | 同上 |
| `libnvinfer` Python 套件（`python3-libnvinfer`、`-dev`） | 同上 | 同上 |
| `tensorrt`、`tensorrt_lean`、`tensorrt_dispatch` wheel | 10.4.0 → 10.5.0 | — |

## 3.1 Python Package Index（PyPI）安裝

- 不需要 `.tar`、`.deb`、`.rpm`、`.zip`，所有函式庫都在 Python 套件內；但編譯 C++ 所需的標頭檔不在其中。
- 支援 Python 3.8～3.12；支援 Linux、Windows 與 x86_64、ARM SBSA。無 root 權限、非虛擬環境等情形可在 `pip` 指令後加 `--user`。

步驟：

1. 先更新 `pip` 並安裝 `wheel`，避免安裝出錯：

```bash
python3 -m pip install --upgrade pip
python3 -m pip install wheel
```

2. 安裝 TensorRT wheel（升級時可能要先 `pip cache remove "tensorrt*"`，確保 meta package 重新建立並裝到最新相依套件）：

```bash
python3 -m pip install --upgrade tensorrt
```

   套件拆為：`tensorrt-libs`（函式庫）、`tensorrt-bindings`（對應 Python 版本的 binding）、`tensorrt`（前端，從 pypi.nvidia.com 拉正確版本）。預設為 CUDA 12.x 版本；需 CUDA 11 時在模組名後加 `-cu11`（或 `-cu12`）：

```bash
python3 -m pip install tensorrt-cu11 tensorrt-lean-cu11 tensorrt-dispatch-cu11
```

   若只執行已建好的 version-compatible engine，可只裝 lean / dispatch wheel，不必裝一般 wheel：

```bash
python3 -m pip install --upgrade tensorrt-lean
python3 -m pip install --upgrade tensorrt-dispatch
```

3. 驗證：匯入模組、確認版本、建立 `Builder` 以確認 CUDA 正常：

```python
import tensorrt
print(tensorrt.__version__)
assert tensorrt.Builder(tensorrt.Logger())
```

   lean / dispatch 以類似方式驗證（`import tensorrt_lean as trt`、`trt.Runtime(trt.Logger())`；dispatch 同理）。若出現 “CUDA initialization failure with error 100”，可能是 NVIDIA 驅動沒裝好；在容器內則需確認以支援 GPU 的方式啟動。

## 3.2 下載 TensorRT

需為 NVIDIA Developer Program 成員：到 developer.nvidia.com/tensorrt → GET STARTED → Download Now → 選版本 → 勾選同意授權 → 點選要安裝的套件。

### 3.2.1 Debian 安裝

適合新使用者或需要完整開發環境（含 C++ / Python 範例與文件）者；進階使用者與自動化 / 容器場景可改用 CUDA network repo（見 3.2.1.1）。以此方式裝 Python 套件時，需自己用 `pip` 安裝 TensorRT 的 Python 相依套件。

相依：CUDA（版本同 Ch02）、cuDNN 8.9.7（選用，lean / dispatch 不需要）。

1. 依 CUDA 安裝說明安裝 CUDA。
2. 下載對應 Ubuntu 版本與 CPU 架構的 TensorRT local repo 檔。
3. 安裝 local repo 並更新（`ubuntuxx04`、`10.x.x`、`cuda-x.x` 換成實際版本；ARM SBSA 與 JetPack 把 `amd64` 換成 `arm64`）：

```bash
os="ubuntuxx04"
tag="10.x.x-cuda-x.x"
sudo dpkg -i nv-tensorrt-local-repo-${os}-${tag}_1.0-1_amd64.deb
sudo cp /var/nv-tensorrt-local-repo-${os}-${tag}/*-keyring.gpg /usr/share/keyrings/
sudo apt-get update
```

4. 依需求安裝套件：

| 需求 | 指令 |
|------|------|
| 完整 C++ 與 Python runtime | `sudo apt-get install tensorrt` |
| 僅 lean runtime（取代 `tensorrt`） | `sudo apt-get install libnvinfer-lean10 libnvinfer-vc-plugin10` |
| lean 的 Python 套件 | `sudo apt-get install python3-libnvinfer-lean` |
| 僅 dispatch runtime | `sudo apt-get install libnvinfer-dispatch10 libnvinfer-vc-plugin10` |
| dispatch 的 Python 套件 | `sudo apt-get install python3-libnvinfer-dispatch` |
| 全部 Python 套件（不含 sample） | `python3 -m pip install numpy` 後 `sudo apt-get install python3-libnvinfer-dev`（會連帶裝 `python3-libnvinfer`、`-lean`、`-dispatch`） |
| 要跑需 `onnx-graphsurgeon` 的 sample | `python3 -m pip install numpy onnx onnx-graphsurgeon` |

   若需要「非系統預設 Python 版本」的模組，請改裝 tar 套件內的 `*.whl`。

5. 驗證：完整版用 `dpkg-query -W tensorrt`（應看到類似 `tensorrt 10.5.0.x-1+cuda12.6`）；lean / dispatch 用 `dpkg-query -W "*nvinfer*"`。

#### 3.2.1.1 使用 NVIDIA CUDA network repo（Debian）

適合熟悉 TensorRT、要快速上線或做自動化（如容器）的進階使用者。

1. 依 CUDA Toolkit 下載頁安裝 CUDA network repository（選 Linux → 架構 → Ubuntu → 版本 → deb (network) 並執行指令；若不需整套 CUDA Toolkit 可省略最後的 `apt-get install`；CUDA 容器已設定好，可略過此步）。
2. 依需求安裝：

| 需求 | 指令 |
|------|------|
| 僅 lean runtime / 其 Python 套件 | `libnvinfer-lean10` / `python3-libnvinfer-lean` |
| 僅 dispatch runtime / 其 Python 套件 | `libnvinfer-dispatch10` / `python3-libnvinfer-dispatch` |
| 只執行 C++ 應用 | `tensorrt-libs` |
| 也要建置 C++ 應用 | `tensorrt-dev`（lean 用 `libnvinfer-lean-dev`；dispatch 用 `libnvinfer-dispatch-dev`） |
| 標準 runtime 的 Python 套件 | `python3 -m pip install numpy` 後 `sudo apt-get install python3-libnvinfer` |

   其他 Python 模組（如 `onnx-graphsurgeon`）請用 `pip` 安裝。

3. 預設會裝最新 CUDA 版本對應的 TensorRT；要固定在舊版 CUDA，指定版本並用 `apt-mark hold` 鎖住套件，升級時再 `apt-mark unhold`：

```bash
version="10.x.x.x-1+cudax.x"
sudo apt-get install libnvinfer-bin=${version} libnvinfer-dev=${version} ...   # 其餘 libnvinfer* 套件同樣指定 =${version}
sudo apt-mark hold libnvinfer-bin libnvinfer-dev ...                           # 對應鎖定同一批套件
```

### 3.2.2 RPM 安裝

流程與 Debian 對應：需把 `rhelx`、`10.x.x`、`cuda-x.x` 換成實際版本；Python 套件同樣需自行用 `pip` 安裝相依；相依 CUDA 與 cuDNN 8.9.7（選用）。

1. 安裝 CUDA。 2. 下載符合 RHEL / CentOS 版本與架構的 local repo 檔。 3. 安裝：

```bash
os="rhelx"
tag="10.x.x-cuda-x.x"
sudo rpm -Uvh nv-tensorrt-local-repo-${os}-${tag}-1.0-1.x86_64.rpm
sudo yum clean expire-cache
```

| 需求 | 指令 |
|------|------|
| 完整 C++ 與 Python runtime | `sudo yum install tensorrt` |
| 僅 lean / dispatch runtime | `libnvinfer-lean10` / `libnvinfer-dispatch10`（另加 `libnvinfer-vc-plugin10`） |
| lean / dispatch 的 Python 套件 | `python3-libnvinfer-lean` / `python3-libnvinfer-dispatch` |
| 全部 Python 套件（不含 sample） | `python3 -m pip install numpy` 後 `sudo yum install python3-libnvinfer-devel` |
| 需 `onnx-graphsurgeon` 的 sample | `python3 -m pip install numpy onnx onnx-graphsurgeon` |

- Rocky Linux / RHEL 8.x 的 Python binding 只會裝在 Python 3.8（受套件相依限制）；若預設 `python3` 為 3.6，可能需用 `update-alternatives` 調整。
- 驗證：完整版 `rpm -q tensorrt`（應看到 `tensorrt-10.5.0.x-1.cuda12.6.x86_64`）；lean / dispatch 用 `rpm -qa | grep nvinfer`。

#### 3.2.2.1 使用 NVIDIA CUDA network repo（RPM）

與 Debian 版對應：依 CUDA Toolkit 下載頁設定 CentOS / RHEL / Rocky 的 rpm (network) repo；套件名稱對應為 `tensorrt-libs`（只執行）、`tensorrt-devel`（建置）、`libnvinfer-lean-devel`、`libnvinfer-dispatch-devel`、`python3-libnvinfer`；預設裝最新 CUDA 版本；要固定舊版 CUDA 時指定版本，並以 `yum-plugin-versionlock` 鎖定（升級時用 `yum versionlock delete` 解除）：

```bash
version="10.x.x.x-1.cudax.x"
sudo yum install libnvinfer-bin-${version} libnvinfer-devel-${version} ...   # 其餘 libnvinfer* 套件同樣指定版本
sudo yum install yum-plugin-versionlock
sudo yum versionlock libnvinfer-bin libnvinfer-devel ...
```

### 3.2.3 tar 檔安裝（Linux）

相依：CUDA、cuDNN 8.9.7（選用）、Python 3（選用）。

1. 下載符合 CPU 架構與 CUDA 版本的 tar 檔；全部內容會解到子目錄 `TensorRT-10.x.x.x`。
2. 解壓縮：

```bash
version="10.x.x.x"
arch=$(uname -m)
cuda="cuda-x.x"
tar -xzvf TensorRT-${version}.Linux.${arch}-gnu.${cuda}.tar.gz
ls TensorRT-${version}    # bin data doc include lib python samples targets
```

3. 把 `lib` 的絕對路徑加進 `LD_LIBRARY_PATH`：

```bash
export LD_LIBRARY_PATH=<TensorRT-${version}/lib>:$LD_LIBRARY_PATH
```

4. 安裝 Python wheel（`cp3x` 換成 Python 版本，如 `cp310`；lean / dispatch wheel 為選用）：

```bash
cd TensorRT-${version}/python
python3 -m pip install tensorrt-*-cp3x-none-linux_x86_64.whl
python3 -m pip install tensorrt_lean-*-cp3x-none-linux_x86_64.whl
python3 -m pip install tensorrt_dispatch-*-cp3x-none-linux_x86_64.whl
```

5. 驗證：用 `tree -d` 檢查 `lib`、`include`、`data` 等目錄是否齊全；編譯並執行隨附的 `sampleOnnxMNIST`（不需額外設定）；Python sample 在 `samples/python`。

### 3.2.4 zip 檔安裝（Windows）

相依：CUDA、cuDNN 8.9.7（選用）。

1. 下載符合 Windows 版本的 zip，解壓縮到想要的位置（會建立 `TensorRT-10.x.x.x` 子目錄，下稱 `<installpath>`）。
2. 讓系統找得到 DLL，兩種做法擇一：
   - 保留 DLL 位置，把 `<installpath>/lib` 加進系統 `PATH`（Windows 鍵搜尋「environment variables」→ Environment Variables → System variables 的 Path → Edit → New 加入路徑）。
   - 把 `<installpath>/lib` 的 DLL 複製到 CUDA 安裝目錄的 `bin`（例如 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\vX.Y\bin`）。
3. 安裝 `<installpath>/python` 中的 wheel（`cp3x` 換成 Python 版本；lean / dispatch 為選用）：

```bash
python.exe -m pip install tensorrt-*-cp3x-none-win_amd64.whl
python.exe -m pip install tensorrt_lean-*-cp3x-none-win_amd64.whl
python.exe -m pip install tensorrt_dispatch-*-cp3x-none-win_amd64.whl
```

4. 驗證：開啟某個 sample（如 `sampleOnnxMNIST`）的 Visual Studio Solution，確認能建置並執行。自己的專案要確認：`<installpath>/lib` 在 `PATH` 與 VC++ Directories → Executable Directories；`<installpath>/include` 在 C/C++ → General → Additional Directories；`nvinfer.lib` 等 `LIB` 檔在 Linker → Input → Additional Dependencies。建置 sample 需 Visual Studio 2019 以上（Community 版即可）。

## 3.3 其他安裝管道

- **NVIDIA NIM**：開發與部署 AI 企業應用。
- **TensorRT 容器**：已打包所有相依套件，部署簡單（見 TensorRT Container Release Notes）。
- **NVIDIA JetPack**：Jetson 平台整套軟體（含 TensorRT），可用來燒錄 Jetson 開發套件並安裝 SDK。
- **DRIVE OS Linux Standard**：依 NVIDIA DRIVE Platform Installation（SDK Manager）安裝；safety proxy runtime 預設不隨 DRIVE OS Linux SDK 安裝。

### 3.3.1 交叉編譯安裝

要為 AArch64 交叉編譯 TensorRT，先依 3.2.1.1 在主機端設定 network repo 與 TensorRT；準備交叉編譯環境與交叉編譯 sample 的步驟，見 TensorRT Sample Support Guide 的 Cross Compiling Samples For AArch64 Users（見 [[TRT1050-SS-Intro]]）。

---
上一篇：[[TRT1050-IG-Ch02-GettingStarted]]｜索引：[[tensorRT/v10.5.0/InstallGuide/_index|索引]]｜下一篇：[[TRT1050-IG-Ch04-UpgradingTensorRT]]
