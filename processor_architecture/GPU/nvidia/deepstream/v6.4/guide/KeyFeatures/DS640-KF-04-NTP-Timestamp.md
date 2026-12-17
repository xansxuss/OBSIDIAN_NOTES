---
title: DeepStream 6.4 官方文件 - NTP Timestamp in DeepStream
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_NTP_Timestamp.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: NTP時間戳附加於每幀的兩種方式(主機系統時間/RTCP Sender Report)，NvDsFrameMeta.ntp_timestamp欄位讀取。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-6.4
  - KeyFeatures
  - NTP
  - RTCP
  - nvidia
---

# DeepStream 6.4 官方文件 - NTP Timestamp in DeepStream

## 功能概述

DeepStream（自5.0起）支援為**每一幀**附加 **NTP 時間戳**，計算結果存放於 `NvDsFrameMeta` 結構的 `ntp_timestamp` 欄位（值為自1970/1/1起的奈秒數，即UNIX時間）。提供**兩種**附加方式：

### 方式一：主機系統時間作為 NTP 時間戳

畫面被 [[DS640-PG-Gst-nvstreammux]] 接收時，直接取用**主機系統時間**。
- 設定方式：將 `nvstreammux` 的屬性 `attach-sys-ts` 設為 `TRUE`
- **前提**：主機系統時間須已與 NTP 時鐘同步

### 方式二：透過 RTCP Sender Report 計算

僅適用於 **RTSP 來源**，且**前提是該 RTSP 來源要有送出 RTCP Sender Report (SR)**。設定步驟：
1. 應用程式須呼叫 `configure_source_for_ntp_sync()` 函式（Python 綁定為 `pyds.configure_source_for_ntp_sync()`），並傳入該來源的 `GstElement` 指標（實作範例見 `deepstream_source_bin.c` 的 `create_rtsp_src_bin()`）
2. 需將 `nvstreammux` 的 `attach-sys-ts` 設為 `FALSE`
3. 該 API 會在內部設定管線去解析 Sender Report 並計算每一幀的 NTP 時間戳
4. 可用 `tshark` 等網路監測工具確認來源確實有送出 SR 封包（輸出含 `"Sender Report Source description"` 字樣的行即為確認）

> **除錯提醒**：若 `ntp_timestamp` 持續為 `0`，常見原因是來源未送出 RTCP SR、`attach-sys-ts` 未正確設為 FALSE，或主機與來源之間的 NTP 同步狀態有誤（`check_if_sys_rtcp_time_is_ntp_sync` 相關警告）。

## 相關筆記

- [[DS640-PG-Gst-nvstreammux]] — 附加NTP時間戳所在的核心插件
- [[DS640-KF-05-AV-Sync]] — 另一項與時間同步相關的功能，常搭配本功能一併評估
