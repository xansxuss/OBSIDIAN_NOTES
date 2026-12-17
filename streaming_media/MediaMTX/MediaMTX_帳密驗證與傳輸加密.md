---
title: "MediaMTX 帳密驗證與傳輸加密"
source:
author:
published:
created: 2026-11-12
description: "MediaMTX v1.18.1 以 authInternalUsers 限制推流與觀看、RTSPS／WebRTC HTTPS 的設定，與 RK3588 推流端 streamer_push 的實測結果"
categorization: streaming_media
tags:
  - streaming_media
  - mediamtx
  - rtsp
  - webrtc
  - authentication
  - tls
aliases:
  - MediaMTX 驗證
  - MediaMTX auth
  - RTSPS
process: false
---

## 上層
- [[streaming_media/MediaMTX/_index|MediaMTX]]

> [!info] 範圍
> 環境：MediaMTX v1.18.1（以 `./mediamtx` 讀同目錄 `mediamtx.yml`，也可用 `docker-compose` 啟動）；推流端是 RK3588 板上的 `streamer_push`（MPP 硬體編碼 → `RtspPublisher`，FFmpeg RTSP muxer，TCP）。
> 專案內對應文件：`YOLOv8/docs/mediamtx_auth_tls.md`。本筆記不含任何真實帳密，密碼一律以佔位字表示。
> 驗證標記：**已實測** = x86 上用獨立的 MediaMTX 實例驗證過；**未驗證** = 沒跑過，不可當成已知事實。

## 1. 先分清楚兩件事
| | 解決什麼 | 設定 | 目前狀態 |
|---|---|---|---|
| 帳密驗證（authentication） | 誰能推、誰能看 | `authInternalUsers` | 已實測可用（見 §4） |
| 傳輸加密（TLS） | 封包與密碼不被同網段監聽 | `rtspEncryption`、`webrtcEncryption` | **推流端目前不支援**（見 §5） |

```mermaid
mindmap
  root((MediaMTX 帳密與加密))
    原理
      authInternalUsers
      RTSP Basic 驗證
      TLS 憑證
    應用
      板端推流 pusher
      瀏覽器觀看 viewer
    優缺點
      內網夠用
      Basic 在純 TCP 等於明文
      RTSPS 推流端未支援
    實作思路
      push.yaml 放帳密
      log 只印遮罩網址
      RtspPublisher 只收 rtsp
```

## 2. 管線拓撲（驗證點在哪）
```mermaid
flowchart LR
    A["RK3588 板<br/>MPP 編碼 Baseline"] -- "RTSP/TCP :8554<br/>ANNOUNCE 時驗證 pusher" --> B[("MediaMTX<br/>path: cam")]
    B -- "WebRTC :8889 網頁<br/>讀取時驗證 viewer" --> C["瀏覽器"]
    B -. "UDP :8189 傳畫面<br/>DTLS-SRTP 加密" .-> C
```

- 推流端：`ANNOUNCE` 時帶帳密，驗證不通過回 `401 Unauthorized`。
- 觀看端：開 `http://<host>:8889/cam`，瀏覽器會跳出 Basic 驗證視窗（**瀏覽器這段未驗證**）。

## 3. 原設定為什麼不安全，以及怎麼改
`mediamtx.yml` 預設的 `user: any`（無密碼）擁有 `publish`、`read`、`playback`，且 `path:` 留空代表所有路徑。同網段任何人都能把畫面推進 `cam`，也能觀看。

> [!warning] Basic 驗證在純 TCP 上等於明文
> 設定是 `rtspAuthMethods: [basic]`：就算加了帳密，RTSP 走純 TCP 時密碼只有 base64 編碼，抓封包即可還原。只靠帳密擋得住一般人，擋不了被動監聽。

推流與觀看拆成兩個帳號，匿名的 `any` 不得涵蓋 `cam`：

```yaml
authInternalUsers:
# 板端推流：只能推 cam，並限制來源 IP 為板子
- user: pusher
  pass: <推流密碼>
  ips: ['192.168.33.56']
  permissions:
  - action: publish
    path: cam
# 觀看者：只能看 cam
- user: viewer
  pass: <觀看密碼>
  ips: []
  permissions:
  - action: read
    path: cam
# 其他路徑維持匿名（既有 runOnInit 的 ffmpeg 從 localhost 匿名推 test2~4 要靠它）
- user: any
  pass:
  ips: []
  permissions:
  - action: publish
    path: ~^(oil_1|oil_2|test2|test3|test4)$
  - action: read
    path: ~^(oil_1|oil_2|test2|test3|test4)$
  - action: playback
# 本機管理員（原本就有，保留）
- user: any
  pass:
  ips: ['127.0.0.1', '::1']
  permissions:
  - action: api
  - action: metrics
  - action: pprof
```

- `path:` 以 `~` 開頭是正規表示式（Go RE2，**沒有 lookahead，無法寫「不等於 cam」**），所以用列舉的方式排除 `cam`。
- 改完設定要**重啟** mediamtx 才生效。
- 密碼建議用英數字；避開 `@ : / # ? %`，否則 URL 裡要做百分比編碼。
- 密碼可存雜湊：`echo -n '<密碼>' | openssl dgst -sha256 -binary | base64`，寫成 `pass: sha256:<結果>`（**此寫法未實測**）。

## 4. 推流端與實測結果
板上 `push.yaml`（已列入專案 `.gitignore`，不要提交）：

```yaml
push:
  url: rtsp://pusher:<推流密碼>@192.168.33.76:8554/cam
```

```bash
./bin/streamer_push <影片.mp4> -c ./config/push.yaml --profile baseline
```

- log 只印遮罩後的網址（帳密換成 `***`）；命令列網址含 `@` 會警告（會出現在 `ps`、shell 歷史）。
- 推流器對 MediaMTX 的 log 與 FFmpeg 的 stderr，在連線被拒、對方回非 RTSP 兩種失敗下都不含密碼（單元測試 no-leak 已涵蓋，且做過變異測試）。

x86 實測（獨立 MediaMTX 實例＋ libx264 經 `RtspPublisher` 推流，FFmpeg 6.0.1）：

| 情況 | 結果 |
|---|---|
| 沒帳密推流 | 被拒 `401 Unauthorized` |
| 錯誤密碼推流 | 被拒 `401` |
| viewer 帳號推流（沒有 publish 權限） | 被拒 `401` |
| 正確 pusher 帳密 | 連上、推 240 封包、0 失敗 |
| 沒帳密讀取 | 被拒 `401` |
| viewer 帳號讀取 | 成功 |
| 推流器輸出是否含密碼 | 無 |

> [!todo] 未驗證
> - 板上用帳密推流（x86 驗過，板上同一段程式但沒重測）。
> - 瀏覽器 WebRTC 頁面的帳密輸入。
> - `sha256:` 雜湊密碼的寫法。

## 5. 傳輸加密（TLS）
### RTSPS（推流／RTSP 觀看）
```yaml
rtspEncryption: "optional"   # "no" | "optional"（8554 與 8322 並存）| "strict"（只剩 8322）
rtspsAddress: :8322
rtspServerKey: server.key
rtspServerCert: server.crt
```

自簽憑證：

```bash
openssl req -x509 -nodes -newkey rsa:2048 -keyout server.key -out server.crt -days 3650 -subj "/CN=192.168.33.76"
```

> [!bug] 目前做不到
> `RtspPublisher::open()` 只接受 `rtsp://`，`rtsps://` 會被拒絕。要支援需要：
> 1. 放寬網址檢查（C 字串比對 `rtsp://` 與 `rtsps://` 兩個前綴即可），並確認 muxer 走 TLS；
> 2. 板上 FFmpeg 要有 TLS（openssl／gnutls）——**未確認**（x86 的 FFmpeg 有）；
> 3. 自簽憑證的驗證方式（`tls_verify=0` 或提供 `ca_file`）；
> 4. 補測試（對 `strict` 的 MediaMTX 推流）。

### WebRTC 網頁
```yaml
webrtcEncryption: yes        # 瀏覽器改用 https://<host>:8889/cam；自簽憑證會有警告
webrtcServerKey: server.key
webrtcServerCert: server.crt
```

WebRTC 的畫面本身（DTLS-SRTP）一向是加密的；`webrtcEncryption` 保護的是網頁與登入帳密那一步。

## 6. 效能瓶頸評估
- 帳密驗證發生在連線／請求建立時，不在每個封包上；對串流吞吐的影響預期很小，但**未量測**。
- RTSPS 的 TLS 加解密在 RK3588 上的 CPU 負擔**未量測**。板上已知數據只有未加密情況：1080p Baseline 單路推流約 3 Mbps、MPP 編碼平均約 4.2 ms/幀、`write_fail=0`。
- 要量的話：板上同一支 `streamer_push`，分別對 `rtsp://` 與（支援後的）`rtsps://` 推流，比較 `top` 的 CPU 使用率與 log 的 `push:` 統計行。

## 7. 怎麼選
- 只在內網：帳密驗證（§3）通常夠用。
- 要跨外網或不信任的網段：再補 RTSPS 與 WebRTC HTTPS，並先完成 §5 的推流端改動。
- 不論哪種，`pusher` 與 `viewer` 用不同密碼，設定檔中的帳密不得進版控與 log。

## 8. 速查
| 項目 | 值 |
|---|---|
| RTSP（推流） | 主機 `:8554`，TCP |
| RTSPS | 主機 `:8322`（需 `rtspEncryption`） |
| WebRTC 網頁 | `http://<host>:8889/<path>`；UDP `8189` 傳畫面 |
| 驗證方式 | `authMethod: internal`、`rtspAuthMethods: [basic]` |
| 改設定後 | 重啟 mediamtx |

## 相關筆記
- [[infrastructure/Accelerator/Rock chip/RK3588]]：推流端的 SoC。
- [[streaming_media/FFmpeg/Guide/libavformat詳細教學_6_0]]：`RtspPublisher` 使用的 FFmpeg RTSP muxer 屬於 libavformat。
- [[infrastructure/container/docker/Docker]]：MediaMTX 可用 `docker-compose` 啟動，設定檔改動後要重啟容器。
- [[foundation/network/nginx/nginx_reference]]：若要在 MediaMTX 前面加 TLS 終結，可考慮反向代理（**本筆記未驗證**）。
