# CA 簽章與 PKI 實作

## 概念：簽章做了什麼

簽章本質是**非對稱加密的反向用法**：

| 一般加密 | 數位簽章 |
|---------|---------|
| 用接收者公鑰加密 | 用自己**私鑰**加密（簽） |
| 接收者用私鑰解密 | 任何人用**公鑰**驗證 |
| 目的：保密 | 目的：證明來源 + 完整性 |

CA 簽章 = CA 對「憑證內容的 hash」用私鑰加密，附在憑證末尾。

---

## 憑證內部結構

```
Certificate:
  tbsCertificate:          ← 被簽署的本體
    version: v3
    serialNumber: 1000
    issuer: MyOrg Root CA
    subject: example.internal
    validity: 2026-2027
    subjectPublicKeyInfo: <server.key 的公鑰>
    extensions:
      SAN: example.internal, *.example.internal
  signatureAlgorithm: sha256WithRSAEncryption
  signature: <CA 對 tbsCertificate hash 的私鑰簽章>
```

---

## 整體架構

```
Root CA（離線，冷儲存）
  │  簽署 Intermediate CA 憑證
  │
Intermediate CA（線上，定期輪換）
  │  簽署伺服器/用戶憑證
  │  發布 CRL → http://crl.example.internal/
  │  運行 OCSP → http://ocsp.example.internal:8080/
  │
Server Cert ←── 瀏覽器/用戶端驗證
  ├── 查 OCSP（即時）
  └── 查 CRL（備援）
```

---

## 目錄結構

```
pki/
├── root-ca/
│   ├── certs/          ← 已簽發的憑證
│   ├── crl/            ← 撤銷清單
│   ├── newcerts/       ← openssl ca 自動存檔
│   ├── private/        ← 私鑰（chmod 700）
│   ├── index.txt       ← 憑證資料庫
│   ├── serial          ← 序號檔
│   └── openssl.cnf
└── intermediate-ca/
    ├── certs/
    ├── crl/
    ├── csr/
    ├── newcerts/
    ├── private/
    ├── index.txt
    ├── serial
    ├── crlnumber
    └── openssl.cnf
```

```bash
for d in root-ca intermediate-ca; do
  mkdir -p pki/$d/{certs,crl,newcerts,private,csr}
  chmod 700 pki/$d/private
  touch pki/$d/index.txt
  echo 1000 > pki/$d/serial
  echo 1000 > pki/$d/crlnumber
done
```

---

## Root CA 設定檔 `root-ca/openssl.cnf`

```ini
[ ca ]
default_ca = CA_default

[ CA_default ]
dir               = /絕對路徑/pki/root-ca
certs             = $dir/certs
crl_dir           = $dir/crl
new_certs_dir     = $dir/newcerts
database          = $dir/index.txt
serial            = $dir/serial
private_key       = $dir/private/ca.key
certificate       = $dir/certs/ca.crt
crl               = $dir/crl/ca.crl
crlnumber         = $dir/crlnumber
default_md        = sha256
default_days      = 3650
default_crl_days  = 30
preserve          = no
policy            = policy_strict

[ policy_strict ]
countryName             = match
organizationName        = match
commonName              = supplied

[ req ]
default_bits        = 4096
default_md          = sha256
distinguished_name  = req_distinguished_name
string_mask         = utf8only

[ req_distinguished_name ]
countryName                     = Country Name (2 letter code)
organizationName                = Organization Name
commonName                      = Common Name

[ v3_ca ]
subjectKeyIdentifier   = hash
authorityKeyIdentifier = keyid:always,issuer
basicConstraints       = critical, CA:true
keyUsage               = critical, keyCertSign, cRLSign

[ v3_intermediate_ca ]
subjectKeyIdentifier   = hash
authorityKeyIdentifier = keyid:always,issuer
basicConstraints       = critical, CA:true, pathlen:0
keyUsage               = critical, keyCertSign, cRLSign
```

## Intermediate CA 設定檔 `intermediate-ca/openssl.cnf`

```ini
[ ca ]
default_ca = CA_default

[ CA_default ]
dir               = /絕對路徑/pki/intermediate-ca
certs             = $dir/certs
crl_dir           = $dir/crl
new_certs_dir     = $dir/newcerts
database          = $dir/index.txt
serial            = $dir/serial
private_key       = $dir/private/intermediate.key
certificate       = $dir/certs/intermediate.crt
crl               = $dir/crl/intermediate.crl
crlnumber         = $dir/crlnumber
default_md        = sha256
default_days      = 825           # 瀏覽器上限
default_crl_days  = 7
preserve          = no
policy            = policy_loose
copy_extensions   = copy          # 把 CSR 裡的 SAN 複製到憑證

[ policy_loose ]
countryName             = optional
organizationName        = optional
commonName              = supplied

[ server_cert ]
basicConstraints       = CA:FALSE
subjectKeyIdentifier   = hash
authorityKeyIdentifier = keyid,issuer
keyUsage               = critical, digitalSignature, keyEncipherment
extendedKeyUsage       = serverAuth
authorityInfoAccess    = OCSP;URI:http://ocsp.example.internal:8080
crlDistributionPoints  = URI:http://crl.example.internal/intermediate.crl

[ ocsp ]
basicConstraints       = CA:FALSE
subjectKeyIdentifier   = hash
authorityKeyIdentifier = keyid,issuer
keyUsage               = critical, digitalSignature
extendedKeyUsage       = critical, OCSPSigning
```

---

## 建立 Root CA

```bash
# Root CA 私鑰（離線保存，加密）
openssl genrsa -aes256 -out root-ca/private/ca.key 4096

# Root CA 自簽憑證（有效 20 年）
openssl req -config root-ca/openssl.cnf \
  -key root-ca/private/ca.key \
  -new -x509 -days 7300 \
  -extensions v3_ca \
  -out root-ca/certs/ca.crt \
  -subj "/C=TW/O=MyOrg/CN=MyOrg Root CA"
```

---

## 建立 Intermediate CA

```bash
# Intermediate CA 私鑰
openssl genrsa -aes256 -out intermediate-ca/private/intermediate.key 4096

# Intermediate CA CSR
openssl req -config intermediate-ca/openssl.cnf \
  -key intermediate-ca/private/intermediate.key \
  -new -out intermediate-ca/csr/intermediate.csr \
  -subj "/C=TW/O=MyOrg/CN=MyOrg Intermediate CA"

# Root CA 簽署 Intermediate CA
openssl ca -config root-ca/openssl.cnf \
  -extensions v3_intermediate_ca \
  -days 3650 -notext \
  -in intermediate-ca/csr/intermediate.csr \
  -out intermediate-ca/certs/intermediate.crt

# 建立憑證鏈（伺服器部署時需要）
cat intermediate-ca/certs/intermediate.crt \
    root-ca/certs/ca.crt \
    > intermediate-ca/certs/chain.crt
```

---

## 簽發伺服器憑證

```bash
# 伺服器私鑰
openssl genrsa -out intermediate-ca/certs/server.key 2048

# CSR（含 SAN）
openssl req -new \
  -key intermediate-ca/certs/server.key \
  -out intermediate-ca/csr/server.csr \
  -subj "/C=TW/O=MyOrg/CN=example.internal" \
  -addext "subjectAltName=DNS:example.internal,DNS:*.example.internal"

# Intermediate CA 簽署（copy_extensions 帶入 SAN）
openssl ca -config intermediate-ca/openssl.cnf \
  -extensions server_cert -notext \
  -in intermediate-ca/csr/server.csr \
  -out intermediate-ca/certs/server.crt

# 驗證完整信任鏈
openssl verify \
  -CAfile root-ca/certs/ca.crt \
  -untrusted intermediate-ca/certs/intermediate.crt \
  intermediate-ca/certs/server.crt
# → server.crt: OK
```

---

## CRL 撤銷憑證

```bash
# 撤銷憑證
# 原因：unspecified/keyCompromise/CACompromise/affiliationChanged/superseded/cessationOfOperation
openssl ca -config intermediate-ca/openssl.cnf \
  -revoke intermediate-ca/certs/server.crt \
  -crl_reason keyCompromise

# 重新產生 CRL
openssl ca -config intermediate-ca/openssl.cnf \
  -gencrl \
  -out intermediate-ca/crl/intermediate.crl

# 查看 CRL 內容
openssl crl -in intermediate-ca/crl/intermediate.crl -text -noout

# 驗證時檢查 CRL
openssl verify \
  -CAfile root-ca/certs/ca.crt \
  -untrusted intermediate-ca/certs/intermediate.crt \
  -crl_check \
  -CRLfile intermediate-ca/crl/intermediate.crl \
  intermediate-ca/certs/server.crt
```

---

## OCSP 線上即時驗證

```bash
# OCSP 專用金鑰（不加密，讓 responder 自動啟動）
openssl genrsa -out intermediate-ca/private/ocsp.key 2048

# OCSP CSR
openssl req -new \
  -key intermediate-ca/private/ocsp.key \
  -out intermediate-ca/csr/ocsp.csr \
  -subj "/C=TW/O=MyOrg/CN=OCSP Responder"

# Intermediate CA 簽署 OCSP 憑證
openssl ca -config intermediate-ca/openssl.cnf \
  -extensions ocsp -days 365 -notext \
  -in intermediate-ca/csr/ocsp.csr \
  -out intermediate-ca/certs/ocsp.crt

# 啟動 OCSP Responder
openssl ocsp \
  -index intermediate-ca/index.txt \
  -port 8080 \
  -rsigner intermediate-ca/certs/ocsp.crt \
  -rkey   intermediate-ca/private/ocsp.key \
  -CA     intermediate-ca/certs/intermediate.crt \
  -text

# 查詢 OCSP
openssl ocsp \
  -CAfile root-ca/certs/ca.crt \
  -issuer intermediate-ca/certs/intermediate.crt \
  -cert   intermediate-ca/certs/server.crt \
  -url    http://ocsp.example.internal:8080 \
  -resp_text
```

---

## index.txt 資料庫格式

```
V  271208000000Z              1000  unknown  /C=TW/O=MyOrg/CN=example.internal
R  271208000000Z  261208Z,keyCompromise  1001  unknown  /C=TW/O=MyOrg/CN=old.internal
```

| 欄位 | 說明 |
|------|------|
| `V` / `R` / `E` | Valid / Revoked / Expired |
| 到期時間 | YYMMDDHHmmssZ |
| 撤銷時間 + 原因 | 只有 R 有 |
| 序號 | 十六進位 |

---

## 常見坑

| 問題 | 原因 | 解法 |
|------|------|------|
| 瀏覽器仍顯示不信任 | SAN 缺少，只有 CN | 一定要加 `subjectAltName` |
| `verify error: unable to get local issuer` | CA 沒裝進信任庫 | `update-ca-certificates` |
| 憑證過期自動失效 | `-days` 設太短 | 內部 CA 可設 825 天（瀏覽器上限） |

---

## 安裝 CA 到系統信任庫

```bash
# Ubuntu/Debian
sudo cp root-ca/certs/ca.crt /usr/local/share/ca-certificates/myca.crt
sudo update-ca-certificates

# RHEL/Fedora
sudo cp root-ca/certs/ca.crt /etc/pki/ca-trust/source/anchors/
sudo update-ca-trust
```

---

## 相關主題

- HSM 保護 CA 私鑰（PKCS#11 + SoftHSM）
- mTLS 用戶端憑證（雙向驗證）
- ACME 協定整合私有 CA（自動化輪換）
