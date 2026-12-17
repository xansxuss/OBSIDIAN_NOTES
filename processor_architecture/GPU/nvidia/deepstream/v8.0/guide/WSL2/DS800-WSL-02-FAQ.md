---
title: "DeepStream 8.0 WSL2 常見問題(FAQ)"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_WSL2_FAQ.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-15
description: DeepStream 8.0 On WSL2 官方FAQ頁，涵蓋驅動安裝、Docker GPU存取錯誤、顯示問題等9則問答
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/WSL2
tags:
  - DeepStream
  - WSL2
  - Docker
  - FAQ
  - NVIDIA
---

> 本篇對應官方「DeepStream On WSL2」分類下的第二篇文件「FAQ for Deepstream On WSL」，與 [[DS800-WSL-01-Setup]] 同屬同一章節。官方此頁共列出9則問答。

## 1. WSL 內的 Ubuntu Image 需要安裝 NVIDIA 驅動嗎？

不需要。只需在 **Windows 主機**安裝對應 GPU 的驅動；**不要**在 WSL 內的 Ubuntu 安裝 Linux 版驅動，以避免衝突。

若容器內硬體解碼/編碼相關的程式庫（如 `libnvcuvid.so.1`、`libnvidia-encode.so.1`）未能正確對應，需在 `docker run` 指令加入以下掛載與環境變數（[[DS800-WSL-01-Setup]] 的啟動指令已包含）：

```bash
-e NVIDIA_DRIVER_CAPABILITIES=all
-v /usr/lib/wsl/lib/libnvcuvid.so.1:/usr/lib/x86_64-linux-gnu/libnvcuvid.so.1:ro
```

## 2. 安裝驅動時應選擇「全新安裝(Clean Installation)」嗎？

是，安裝時選擇 **Advanced → Perform Clean Installation**，避免殘留舊驅動元件造成相容性問題。

## 3. 啟動 Docker 時出現「could not select device driver "" with capabilities: [[gpu]]」

代表 NVIDIA Container Toolkit 未正確註冊。解法：

```bash
sudo apt install --reinstall nvidia-container-toolkit
sudo service docker restart
```

> 注意：執行前請確認目前登入的 Windows 帳號沒有權限受限的問題。

## 4. 啟動 Docker 時出現「GPU access blocked by operating system」

並非所有 GPU 都受 WSL2 支援，請先查閱 [CUDA on WSL User Guide 的支援限制](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#wsl-2-support-constraints) 確認顯卡相容性。

## 5. 安裝 WSL2 的 Ubuntu Image 時出現「The service cannot be started, either because it is disabled or because it has no enabled devices associated with it」

重新啟動 WSL 子系統後再嘗試：

```powershell
wsl --shutdown
wsl -d Ubuntu-24.04
```

## 6. 首次執行 deepstream-app 時出現 GLib `pthread_setspecific` 相關錯誤訊息

屬已知的非致命警告訊息，不影響實際運作。

## 7. Pipeline 在終端機正常運作但畫面沒有輸出

常見於 WSL2 環境下顯示管線（如 `nveglglessink`）的已知限制，建議改用 `filesink` 輸出至檔案後，在 Windows 端用播放器開啟驗證（參見 [[DS800-WSL-01-Setup]] 的「已知限制」表格）。

## 8. 首次透過 Docker 啟動 deepstream-app 時出現警告訊息（如 "--version" 顯示的警告）

為 DeepStream 容器啟動時的已知無害警告，可忽略。

## 9. 使用 `nveglglessink` 或其他顯示 sink 時出現黑畫面，終端機顯示「MESA: error: Failed to attach to x11 shm」

為 WSL2 環境下 X11 共享記憶體（shared memory）轉發的已知限制，排除方式與第7則相同：改用檔案輸出繞過顯示管線問題。

## 相關筆記

- [[DS800-WSL-01-Setup]] — WSL2 部署安裝完整步驟
- [[DS800-TS-02-FAQ]] — DeepStream 一般性 FAQ
