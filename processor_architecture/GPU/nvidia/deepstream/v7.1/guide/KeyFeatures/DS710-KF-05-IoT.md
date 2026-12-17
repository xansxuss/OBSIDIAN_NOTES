---
title: DeepStream 7.1 IoT
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_IoT.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream IoT：Kafka 安全傳輸（2-way TLS / SASL Plain）、加密套件選擇、效能影響、雙向訊息（edge-to-cloud / cloud-to-edge）與 nvmsgbroker 自動重連。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-7.1
  - IoT
  - Kafka
  - TLS
---

# DeepStream 7.1 IoT

> ⚠️ 7.1 本頁拒絕自動擷取，內容依 NVIDIA 通用版同章節整理（章節結構自 DS 5.0 起未變）。

## 一、安全邊緣到雲端訊息（DS 5.0+）

Kafka adapter 提供：

| 面向 | 說明 |
|------|------|
| 認證 | 2-way TLS 或 SASL/Plain |
| 加密 | 對第三方保密 |
| 防竄改 | 傳輸中訊息不被修改 |
| 授權 | 依認證得到的身分限制可執行操作 |

## 二、2-way TLS

**步驟**：broker 啟用 TLS 認證 → 為 broker 與 DS 應用建立並佈署憑證 → CA 憑證複製到雙方 truststore → 在 Kafka 設定檔設 TLS 選項（詳見 `sources/libs/kafka_protocol_adaptor/Secure_Setup.md`）

| 項目 | 建議 |
|------|------|
| TLS 版本 | 正式環境 **TLSv1.2 以上**；`openssl s_client -connect <broker>:<port> -tls1_2` 檢查 |
| 金鑰 | `keytool`；常用 RSA 2048（另有 DSA、ECDSA） |
| 憑證 | 測試用自建 CA；正式用第三方 CA；CSR 的 CN 為主機 FQDN |
| 金鑰交換 | ECDHE（前向保密） |
| 簽章 | ECDSA 或 RSA |
| 加密 | AES-128 / 256（256 較安全但較耗 CPU），優先 **GCM** |

建議套件：`TLS_ECDHE_{ECDSA,RSA}_WITH_AES_{256,128}_GCM_SHA{384,256}`（亦列 CBC 版本）

### Kafka TLS 設定（`[message-broker] proto-cfg`，分號分隔）

| Key | 說明 |
|-----|------|
| `security.protocol` | `ssl` |
| `ssl.ca.location` | client CA 憑證 |
| `ssl.certificate.location` | client 憑證 |
| `ssl.key.location` | 私鑰 |
| `ssl.key.password` | 私鑰密碼 |
| `ssl.cipher.suites` | 例 `ECDHE-RSA-AES256-GCM-SHA384` |
| `debug` | 選填，例 `broker,security` |

```ini
[message-broker]
proto-cfg="security.protocol=ssl;ssl.ca.location=/certs/ca.pem;ssl.certificate.location=/certs/client.pem;ssl.key.location=/certs/client.key;ssl.key.password=xxxx;ssl.cipher.suites=ECDHE-RSA-AES256-GCM-SHA384"
```

## 三、SASL/Plain

- broker 設定 SASL/Plain + SSL、帳密、broker 憑證、CA truststore；帳密放在 `proto-cfg`
- **不需要 client 憑證**，client 只驗證 broker
- 帳密保護：檔案權限限制；設定檔靜態加密、執行時短暫解密

```ini
proto-cfg="security.protocol=sasl_ssl;sasl.mechanisms=PLAIN;sasl.username=<user>;sasl.password=<pass>;ssl.ca.location=/certs/ca.pem"
```

> SASL 鍵名依 librdkafka 規範補充，官方頁面未列出。

## 四、TLS vs SASL/Plain

| | SASL/Plain | 2-way TLS |
|-|-----------|-----------|
| 憑證 | 帳號密碼，設定簡單 | client 憑證；同組織共用 CA 可免改 broker 加入新 client |
| 金鑰保護 | — | 可存於 HSM / TPM |
| 維運 | — | 憑證到期需更新 |

**效能**：金鑰交換只在連線時；加密與訊息認證每則訊息都做（成本依訊息大小、幀率、套件）；AES-256 > AES-128；確認 CPU 支援 AES 指令（多數 Xeon、Jetson 支援）

## 五、雙向訊息（DS 5.0+）

| 方向 | 說明 |
|------|------|
| Edge → Cloud | `Gst-nvmsgbroker`：Kafka、AMQP、Azure IoT、Redis 或自訂 adapter |
| Cloud → Edge | 訂閱 Kafka topic / Redis stream，經 nvmsgbroker 接收；處理邏輯在 `apps-common/src/deepstream_c2d_msg.c`、`deepstream_c2d_msg_util.c` |

```ini
[message-consumer0]
enable=1
proto-lib=/opt/nvidia/deepstream/deepstream/lib/libnvds_kafka_proto.so
conn-str=<host>;<port>
config-file=../cfg_kafka.txt
subscribe-topic-list=<topic1>;<topic2>;<topicN>
```

用途：事件觸發錄影、修改運作參數 / 應用設定、OTA 模型更新、取得 log / 診斷。

## 六、nvmsgbroker 函式庫與自動重連

- 以統一介面包裝各 adapter；可同時連多個 broker；**thread-safe**，多元件可共用連線 handle
- **自動重連（DS 6.0+）**：連線中斷時週期性重試，設定在 `sources/libs/nvmsgbroker/cfg_nvmsgbroker.txt`（`auto-reconnect`、`retry-interval`、`max-retry-limit`、`work-interval`；MQTT 不支援）

## 相關筆記

- [[DS710-PG-Gst-nvmsgbroker]] — adapter 設定與 API
- [[DS710-PG-Gst-nvmsgconv]]
