---
title: DeepStream 6.4 官方文件 - Application Migration (6.3→6.4)
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_Application_migration.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: 6.3升級6.4重大變更(Ubuntu22.04/Python3.10/GStreamer1.20.3)、符號連結相容執行法、NVDS_VERSION重新編譯、Tracker ReID注意事項。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide
tags:
  - DeepStream
  - deepstream-6.4
  - Migration
  - nvidia
---

# DeepStream 6.4 官方文件 - Application Migration (6.3→6.4)

## 6.4 相對於 6.3 的重大變更（Breaking Changes）

| 項目 | 變更內容 |
|---|---|
| 作業系統 | 全面遷移至 **Ubuntu 22.04**（原 6.3 為 Ubuntu 20.04） |
| GStreamer | 升級至 **1.20.3** |
| Python | 升級至 **Python 3.10**；**Python 3.8（搭配Ubuntu 20.04的DS 6.3）支援已棄用** |
| Triton | x86/dGPU 支援 Triton **23.08**，Jetson 支援 Triton **23.11** |
| Rivermax | 升級至 **v1.40**（影響 [[DS640-PG-Gst-nvdsudpsrc]] / [[DS640-PG-Gst-nvdsudpsink]]） |
| Jetson | 基於 **JetPack 6.0 DP**（L4T r36.2.0 BSP） |
| Graph Composer | 升級至 **3.1.0**（配合Ubuntu 22.04的運算堆疊更新） |
| 驅動需求 | 需 NVIDIA 驅動 **535.104.12** 以上、TensorRT **8.6.1.6** 以上 |

> 由於作業系統與 Python 版本雙雙升級，**從 6.3 (Ubuntu 20.04) 升級到 6.4 (Ubuntu 22.04) 建議直接在新系統環境重新部署**，而非僅做函式庫層級相容。

## 舊版應用程式相容執行（Running 6.3 Apps in 6.4）

若要讓 DeepStream 6.3 編譯好的應用程式在 6.4 環境下找到對應函式庫，可建立符號連結：

```bash
mkdir /opt/nvidia/deepstream/deepstream-6.3
mkdir /opt/nvidia/deepstream/deepstream-6.3/lib
ln -s /opt/nvidia/deepstream/deepstream-6.4/lib/* /opt/nvidia/deepstream/deepstream-6.3/lib/
```

## 重新編譯 6.3 應用程式於 6.4 環境

編譯前需修改 Makefile，將 `NVDS_VERSION` 旗標設為 `6.4`。有兩種方式取得相容的 `apps-common`：
1. **方式一**：直接以 DeepStream-6.4 的 `sources/apps` 目錄整個取代舊的 6.3 版本
2. **方式二**：沿用個別應用程式既有的 `sources/apps` 依賴，但需注意若採用**最新版**的 `apps-common`，部分應用程式函式呼叫介面可能已變更，需自行調整程式碼

## 已知升級注意事項

- **Tracker ReID 引擎**：部分使用者於升級後，載入自訂 ReID 模型（如 `mars-small128.uff`）搭配 `libnvds_nvmultiobjecttracker.so` 時可能遭遇崩潰，建議確認 TensorRT / cuDNN 版本相容性，並視需要重新產生引擎檔
- **`enable-batch-process` / `enable-past-frame` 屬性**：[[DS640-PG-Gst-nvtracker]] 自 **DS 6.3** 起已移除這兩個屬性，Past-frame 資料改為**一律包含在 miscellaneous data** 中回傳，從 6.2（或更早）升級時應改用新的資料結構存取方式
- **PyDS 相容性**：Ubuntu 20.04 主機搭配 Ubuntu 22.04 Docker image 執行 PyDS 可能出現**行程凍結**問題；建議主機與容器**作業系統版本一致**（皆為 22.04）以避免此相容性問題
- **nvinfer 設定檔**：模型更換時務必同步更新 `Gst-nvinfer` 設定檔，並避免沿用舊版引擎檔（engine file）

## 相關筆記

- [[DS640-RN]] — 6.4版本release notes總覽
- [[DS640-PG-Gst-nvdsudpsrc]] / [[DS640-PG-Gst-nvdsudpsink]] — 受Rivermax版本升級影響的插件
