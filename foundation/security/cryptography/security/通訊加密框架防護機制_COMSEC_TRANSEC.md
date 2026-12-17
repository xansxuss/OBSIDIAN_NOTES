---
title: 通訊加密框架防護機制（COMSEC + TRANSEC + 可靠性）
source: 
author: 
published: 
created: 2026-12-10
description: 完整通訊加密框架需具備的內容防護、跳頻等傳輸防護與 FEC 可靠性機制，以及發送端處理順序
categorization: foundation/security/cryptography
tags:
  - 密碼學
  - cryptography
  - COMSEC
  - TRANSEC
  - FHSS
  - 跳頻
  - AEAD
  - FEC
  - 通訊安全
---

# 通訊加密框架防護機制

> 延伸自 [[摩斯密碼組合加密_恩尼格瑪轉子]]：自製組合加密只解決「內容混淆」，作為通訊框架仍有大量缺口。
> 相關：[[資安參考]]、[[MAVLink]]、[[Data compression]]

## 核心觀念：兩種保密

| 類別 | 保護對象 | 目的 | 代表技術 |
|---|---|---|---|
| **COMSEC**（通訊保密） | 內容 | 看不懂、改不了、無法冒充 | AEAD、金鑰交換、簽章 |
| **TRANSEC**（傳輸保密） | 傳輸本身 | 抗干擾、防測向、防截收、隱藏通訊行為 | 跳頻、展頻、流量填充 |

- 跳頻屬於 TRANSEC，**不提供內容保密**；兩者都要有
- 另需「可靠性」層（FEC），否則無線錯誤會讓認證失敗、整包丟棄

## 一、內容防護（COMSEC）

### 1. AEAD 認證加密
- AES-GCM、ChaCha20-Poly1305
- 加密 + 完整性驗證一次完成，取代自製多層加密

### 2. Nonce / IV
- 每則訊息唯一 → 同明文每次密文都不同
- 解決確定性加密與金鑰重用（two-time pad）

### 3. 防重放（Anti-replay）
- 序號或時間戳納入認證資料
- 接收端維護滑動視窗，拒絕重複或過舊封包
- 例：[[MAVLink]] 2 的 message signing 即含時間戳防重放

### 4. 金鑰交換
- ECDH（X25519）協商**會話金鑰**，不直接用密碼加密
- 密碼若必須使用 → 經 scrypt / Argon2 衍生

### 5. 身分認證
- 數位簽章（Ed25519）或預先共享金鑰（PSK）
- 防中間人攻擊（MITM）

### 6. 前向保密與金鑰輪替
- 會話金鑰定期更換，例：Signal Double Ratchet
- 單把金鑰外洩不影響過去通訊

### 7. 金鑰管理
- 生命週期：產生 → 分發 → 使用 → 失效 → 銷毀
- 設備被奪取時清除金鑰（zeroization）

## 二、傳輸防護（TRANSEC）

### 1. 跳頻 FHSS
每個時間槽切換頻道，序列由金鑰決定：

```python
ch = HMAC(hop_key, slot_number) % num_channels
```

- **時間同步**：GPS 或同步前導碼，兩端必須同槽同頻
- **跳頻速率**
  - 慢跳：一個時間槽送多個符號
  - 快跳：一個符號跨多個頻道，更難干擾與追蹤
- **金鑰分離**：跳頻金鑰與加密金鑰用不同 label 衍生（同 keystream label 概念）
- 實例：SINCGARS、Link 16（軍用）、ExpressLRS（無人機遙控，綁定詞產生跳頻序列）

### 2. 展頻 DSSS
- 訊號壓至雜訊底下 → LPI（低截獲）／LPD（低偵測）
- 抗窄頻干擾

### 3. 流量保密（Traffic Flow Confidentiality）
- 固定速率發送，無資料時送假封包
- 隱藏「何時通訊、傳多少」等情報

### 4. 叢發傳輸（Burst）
- 縮短發射時間，降低被測向定位機率

## 三、可靠性

### 1. 前向錯誤更正 FEC
- Reed-Solomon、LDPC
- 有 AEAD 時錯 1 bit 整包作廢 → FEC 必備

### 2. 交錯 Interleaving
- 打散連續突發錯誤（burst error），讓 FEC 能修復

## 發送端處理順序

```
明文 → 壓縮 → AEAD 加密(nonce+序號) → 填充 → FEC → 交錯 → 調變(摩斯/數位) → 跳頻發射
```

接收端反向：跳頻接收 → 解調 → 反交錯 → FEC 修正 → 去填充 → AEAD 驗證解密 → 解壓縮

### 順序要點
- **先壓縮再加密**：密文接近隨機，無法再壓縮
- **先加密再 FEC**：接收端先修錯，再交給 AEAD 驗證
- **壓縮 + 加密有長度洩漏風險**（CRIME/BREACH 類攻擊），敏感場景需填充或停用壓縮

## 與原組合加密的對照

| 缺陷（原設計） | 框架中的對策 |
|---|---|
| 確定性／金鑰重用 | Nonce + 會話金鑰 |
| 弱密碼暴力破解 | ECDH + scrypt/Argon2 |
| 長度洩漏 | 填充 + 流量保密 |
| 無完整性 | AEAD + 防重放 |
| 易被干擾／定位 | 跳頻 + 展頻 + 叢發 |
| 傳輸錯誤 | FEC + 交錯 |
