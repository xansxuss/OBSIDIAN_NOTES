---
title: DeepStream 6.4 官方文件 - AV Sync in DeepStream
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_AVSync.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: 音視訊同步功能(Alpha,DS6.0起)，提供RTMP/RTSP/檔案多種輸入輸出組合的參考管線，max-latency調校建議。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-6.4
  - KeyFeatures
  - AVSync
  - RTMP
  - nvidia
---

# DeepStream 6.4 官方文件 - AV Sync in DeepStream

## 功能概述

**AV Sync（音視訊同步）**功能自 **DeepStream 6.0** 起支援，目前仍為 **Alpha** 開發階段，用於確保音訊與視訊串流能**正確同步**播放/輸出。本頁提供多種輸入輸出組合的**參考 GStreamer 管線**範例。

> 註：搭配 ASR（自動語音辨識）的 AV Sync 組合在較新版本已**標示為棄用（deprecated）**。

## 測試用輸入串流環境建置

### RTMP 伺服器建置

```bash
apt-get update
apt-get install nginx -y
apt-get install libnginx-mod-rtmp -y
```

於 `/etc/nginx/nginx.conf` 加入：
```nginx
rtmp {
    server {
        listen 1935;
        chunk_size 4096;
        application live {
            live on;
            record off;
        }
    }
}
```
重啟服務：`service nginx restart`

### 用 ffmpeg 模擬 2 路 RTMP 串流

```bash
sudo ffmpeg -re -i <file_name1.mp4> -vcodec copy -c:a aac -b:a 160k -ar 48000 \
  -strict -2 -f flv rtmp://<host_ip:port>/live/test1
```

## 參考管線組合（AVSync Reference Pipelines）

官方提供涵蓋以下輸入輸出排列組合的參考管線：

| 輸入 | 輸出 |
|---|---|
| RTMP_IN | RTMP_OUT / RTSP_OUT / FILE_OUT |
| RTSP_IN | RTMP_OUT / RTSP_OUT / FILE_OUT |
| FILE_IN | RTMP_OUT / RTSP_OUT / FILE_OUT |

## 調校建議

- **`max-latency`**：對於 RTMP 輸入來源，[[DS640-PG-Gst-nvstreammux]] 的 `max-latency` 建議設為 **250ms**（因 `rtmpsrc` 到 `nvstreammux` 間所需的最大緩衝延遲約為此值），音訊路徑上的 `audiomixer` 元件也建議設定相同數值，可依實際需求調整
- 音訊串流須確保**編碼設定一致**（如取樣率），否則 `audiomixer` 元件可能崩潰
- 若使用 VLC 播放輸出檔案觀察到音視訊不同步，建議改用 `ffmpeg` 或 `gst-launch` 做驗證（可能為VLC播放器本身的顯示問題，而非實際串流的同步問題）
- 若網路發生封包遺失，RTSP 輸出畫面可能出現損壞，此時建議降低位元率（bitrate）

## 相關筆記

- [[DS640-PG-Gst-nvstreammux]] — `max-latency`等同步相關屬性所屬插件
- [[DS640-KF-04-NTP-Timestamp]] — 另一項與時間戳/同步相關的功能
