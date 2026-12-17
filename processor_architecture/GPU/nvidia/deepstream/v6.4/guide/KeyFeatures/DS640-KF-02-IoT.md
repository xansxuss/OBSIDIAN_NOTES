---
title: DeepStream 6.4 官方文件 - IoT (邊緣到雲端安全訊息傳遞)
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_IoT.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Kafka訊息安全機制(2-way TLS/SASL-Plain認證)、雙向訊息(Edge-to-Cloud/Cloud-to-Edge)、自動重連功能。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-6.4
  - KeyFeatures
  - IoT
  - Kafka
  - 安全性
  - nvidia
---

# DeepStream 6.4 官方文件 - IoT (邊緣到雲端安全訊息傳遞)

## 概述

自 **DeepStream 5.0** 起，[[DS640-PG-Gst-nvmsgbroker]] 的 **Kafka 轉接器**支援**安全通訊**，涵蓋：
- **Authentication（身份驗證）**：Kafka Broker 可依憑證限制可連線的客戶端（生產者/消費者）
- **Authorization（授權）**：依身份驗證結果限制該客戶端可執行的操作

支援的身份驗證機制有兩種：**2-way TLS 雙向驗證**與 **SASL/Plain**。

## 2-way TLS 身份驗證

- TLS 是 SSL 的後繼者，業界常用於安全通訊（如 HTTPS）；DeepStream 建議採用 **TLS v1.2 以上**版本
- **雙向**驗證代表客戶端與伺服器**互相**驗證對方身份，同時支援加密與防竄改通訊
- 金鑰生成演算法常見選擇：**RSA**（2048-bit 選項）、**DSA**、**ECDSA**（簽章速度各有取捨）
- Cipher Suite（加密套件）涵蓋金鑰交換演算法（如 **ECDHE**，基於橢圓曲線加密並使用臨時金鑰以提供 Forward Secrecy）與數位簽章演算法（**ECDSA** 或 **RSA**）
- 設定方式：於 Kafka 設定檔中的 `proto-cfg` 參數指定 TLS 相關選項（CA憑證位置、客戶端憑證、私鑰等）
- 詳細憑證產生步驟請參考 SDK 內 `sources/libs/kafka_protocol_adaptor/Secure_Setup.md`

## SASL/Plain 身份驗證

啟用**帳號密碼**形式的身份驗證機制，設定步驟：
1. 設定 Kafka Broker 啟用 SASL/Plain 驗證（通常搭配 SSL 做加密）
2. DeepStream 應用程式端對應設定帳密憑證

> **選擇建議**：2-way TLS 提供較完整的雙向身份驗證與加密，安全性較高但設定較複雜；SASL/Plain 設定相對簡單，適合搭配 SSL 加密層使用。兩者對效能皆有一定影響，需依場景權衡。

## 雙向訊息（Bidirectional Messaging）

- **Edge-to-Cloud**：邊緣裝置將分析結果（metadata）送往雲端，透過 [[DS640-PG-Gst-nvmsgconv]] + [[DS640-PG-Gst-nvmsgbroker]]
- **Cloud-to-Edge**：雲端可透過訊息**反向控制**邊緣應用程式，應用場景包含觸發 [[DS640-KF-01-Smart-Video-Record]]、[[DS640-KF-03-On-the-Fly-Model-Update]]、動態修改設定等，無需重啟應用程式
- **NvMsgbroker Library**：提供雙向通訊的底層函式庫介面

## 自動重連（Autoreconnect）

當與 Broker 的連線中斷時，`nvmsgbroker` 提供**自動重連**機制，避免因網路暫時中斷而導致訊息永久遺失或應用程式中斷。

## 相關筆記

- [[DS640-PG-Gst-nvmsgbroker]] — 本頁安全機制與雙向訊息所屬的核心插件
- [[DS640-SA-04-test5]] — 示範雲端訊息接收與雙向控制的範例應用程式
- [[project-556-ai-alert]] — 使用者自有的MQTT多路推論告警主程式，可對照本頁安全性設計
