---
title: DeepStream 7.1 FAQ for DeepStream On WSL
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_WSL2_FAQ.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream 7.1 WSL2 常見問題：驅動安裝位置、Docker GPU 驅動錯誤、GPU access blocked、Windows Update 服務、SSH 下無畫面等。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/WSL2
tags:
  - DeepStream
  - deepstream-7.1
  - WSL2
  - FAQ
---

# DeepStream 7.1 FAQ for DeepStream On WSL

| # | 問題 | 解法 |
|---|------|------|
| 1 | WSL 的 Ubuntu 內要裝 NVIDIA 驅動嗎？ | **不要**。只在 Windows 主機安裝，避免衝突 |
| 2 | 安裝驅動要選「Clean Installation」嗎？ | 建議但非必要；選 Advanced 讓所有驅動套件都裝上，避免函式庫問題 |
| 3 | Docker 錯誤「could not select device driver "" with capabilities: [[gpu]]」 | 確認 Windows 帳號非受限權限，然後重裝 toolkit 並重啟 WSL（見下方） |
| 4 | 「GPU access blocked by operating system」 | GPU 可能不被 WSL 支援，查 CUDA on WSL 的 support constraints |
| 5 | 安裝 Ubuntu 時「The service cannot be started...」 | 以管理員開 `services.msc`，將 **Windows Update** 服務啟動類型設為自動（或手動）並啟動 |
| 6 | 首次執行 deepstream-app 出現 GLib `pthread_setspecific` 錯誤 | 無害，可忽略 |
| 7 | 管線無錯誤但畫面沒顯示 | 可能是透過 SSH（如 MobaXterm）啟動 WSL → 先 `wsl --shutdown`，改用 **VNC** 重新開啟 |
| 8 | 啟動 Docker 後首次執行 deepstream-app 有警告 | 無害；容器缺少對應 OSS 插件函式庫所致 |

## #3 修復指令

```bash
sudo apt install --reinstall nvidia-container-toolkit
sudo service docker restart
```

```powershell
wsl --shutdown
wsl -d Ubuntu-22.04
```

## 論壇補充（7.1 + WSL2 常見）

| 現象 | 建議 |
|------|------|
| `cudaErrorUnknown`（err 999）、`S_EXT_CTRLS for CUDA_GPU_ID failed` | 確認 WSL 內未裝 Linux 驅動、`wsl --shutdown` 重啟；7.1 只在驅動 546.65 + Ubuntu 22.04 驗證，新驅動可考慮改用 DS 8.0 |

## 相關筆記

- [[DS710-WSL-01-Setup]]
- [[DS710-TS-02-FAQ]]
