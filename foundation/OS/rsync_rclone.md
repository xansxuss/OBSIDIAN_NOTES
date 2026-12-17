---
title: rsync 與 rclone 差異比較
source:
author:
published:
created: 2026-11-24
description: rsync 與 rclone 的定位差異、參數與環境變數對照、選擇建議；詳細用法分見 rsync、rclone 兩篇
categorization: foundation / OS
tags:
  - linux
  - rsync
  - rclone
  - backup
  - sync
---

> 詳細用法請見：[[rsync]]（完整參數、daemon、退出碼）與 [[rclone]]（設定檔、環境變數、全部指令與旗標）。本篇只放**差異比較與對照**。

## 一句話定位

- **rsync**：檔案系統層級的「增量同步」工具，主打 **本機 / SSH / rsync daemon** 之間，用 delta-transfer 只傳差異區塊。
- **rclone**：「雲端版 rsync」，主打 **70+ 種雲端儲存後端**（S3、GCS、Google Drive、OneDrive、Dropbox、WebDAV、SFTP…），也能掛載、加密、提供服務。

> [!tip] 選擇原則
> 兩端都是 Linux 主機（有 SSH）→ **rsync**。
> 任一端是雲端 / 物件儲存 → **rclone**。

---

## 心智圖

```mermaid
mindmap
  root((rsync vs rclone))
    rsync
      場景
        主機對主機
        備份與部署
      傳輸
        SSH
        rsync daemon 873
        delta-transfer 只傳差異
      常用參數
        avzP
        delete 搭配 n
        exclude
        link-dest 快照
      注意
        來源結尾斜線
    rclone
      場景
        本機對雲端
        雲端對雲端
      核心概念
        remote 名稱冒號路徑
        rclone config
      指令
        copy 不刪檔
        sync 會刪檔
        move
        mount
        bisync
        crypt 加密
      常用參數
        P 進度
        n dry-run
        transfers 平行
        fast-list
    選擇
      兩端皆有 SSH 用 rsync
      涉及雲端用 rclone
      可組合使用
```

---

## 差異比較

| 項目 | rsync | rclone |
| --- | --- | --- |
| 目標場景 | 主機 ↔ 主機、備份、部署 | 本機 ↔ 雲端、雲端 ↔ 雲端 |
| 傳輸協定 | SSH、rsync daemon（TCP 873）、本機 | 各家雲端 API、SFTP、FTP、WebDAV、HTTP… |
| 差異傳輸 | **有**（rolling checksum，只傳檔案內變動的區塊） | **無**（以整個檔案為單位，變動就整檔重傳） |
| 比對方式 | 預設 mtime + size；`-c` 用 checksum | 預設 mtime + size；可用 hash（`--checksum`） |
| 保留 metadata | 權限、owner、symlink、hardlink、ACL、xattr | 多數雲端沒有 POSIX 權限，通常只保留 mtime |
| 平行傳輸 | 單一連線、單執行緒傳檔 | `--transfers` 多檔平行，雲端吞吐量高 |
| 設定 | 無需設定檔 | `rclone config`，設定存於 `~/.config/rclone/rclone.conf` |
| 外部參數來源 | 命令列、環境變數（少量）、daemon 用 `rsyncd.conf` | **命令列 > 環境變數 > 設定檔**，任何旗標都能用 `RCLONE_*` 環境變數表示 |
| 掛載成磁碟 | 不支援 | `rclone mount`（FUSE） |
| 加密 | 靠 SSH 傳輸加密 | 內建 `crypt` remote（檔名與內容皆加密） |
| 雙向同步 | 不支援（需自行跑兩次或用 unison） | `rclone bisync`（較新功能） |
| 路徑結尾 `/` | **有意義**（見下） | 無影響 |
| 安裝 | 幾乎所有發行版內建 | 單一執行檔，需另外安裝 |

> [!warning] 兩者最容易踩的差別
> - rsync：來源路徑結尾的 `/` 決定「複製目錄本身」還是「複製目錄內容」。
> - rclone：`copy` / `sync` 永遠是「複製來源目錄的**內容**」到目的地，結尾 `/` 不影響。
> - 兩者的 `--delete`（rsync）與 `sync`（rclone）都會**刪除目的端多出來的檔案**，先 dry-run！

---

## 外部參數對照

### 命令列選項對照

| 需求 | rsync | rclone |
| --- | --- | --- |
| 模擬執行 | `-n, --dry-run` | `-n, --dry-run`（加 `-v` 才看得到細節） |
| 詳細輸出 | `-v`、`-vv` | `-v`（INFO）、`-vv`（DEBUG） |
| 即時進度 | `--progress`、`--info=progress2` | `-P, --progress` |
| 統計 | `--stats` | `--stats 1m`、`--stats-one-line` |
| 記錄檔 | `--log-file=FILE` | `--log-file FILE --log-level INFO` |
| 排除 | `--exclude`、`--exclude-from` | `--exclude`、`--exclude-from` |
| 包含 | `--include`、`--include-from` | `--include`、`--include-from` |
| 通用過濾 | `-f, --filter` | `-f, --filter`、`--filter-from` |
| 指定清單 | `--files-from=FILE` | `--files-from FILE` |
| 大小限制 | `--max-size`、`--min-size` | `--max-size`、`--min-size` |
| 時間限制 | （無，需搭配 `find`） | `--max-age`、`--min-age` |
| 限速 | `--bwlimit=10m`（KiB/s 起算） | `--bwlimit 10M`（**MiB/s**，可排程） |
| checksum 比對 | `-c, --checksum` | `-c, --checksum` |
| 只比對大小 | `--size-only` | `--size-only` |
| 跳過較新目的檔 | `-u, --update` | `-u, --update` |
| 跳過已存在 | `--ignore-existing` | `--ignore-existing` |
| 鏡像（含刪除） | `--delete`、`--delete-after` | `rclone sync`、`--delete-after` |
| 限制刪除數量 | `--max-delete=N` | `--max-delete N`、`--max-delete-size` |
| 連被排除的也刪 | `--delete-excluded` | `--delete-excluded` |
| 備份被覆蓋 / 刪除的檔 | `-b --backup-dir=DIR --suffix=` | `--backup-dir remote:path --suffix` |
| 搬移 | `--remove-source-files` | `rclone move` |
| 斷點續傳 | `-P`、`--partial`、`--append-verify` | 自動重試；`--retries`、`--low-level-retries` |
| 平行傳輸 | 無（`xargs -P` / parallel） | `--transfers`、`--checkers`、`--multi-thread-streams` |
| 壓縮 | `-z`、`--zc=zstd`、`--zl` | 不適用（資料量以後端為準） |
| 遠端連線 | `-e "ssh -p 2222"`、`--rsync-path` | 用 `sftp` remote 的欄位設定 |
| 逾時 | `--timeout`、`--contimeout` | `--timeout`、`--contimeout` |
| 限時停止 | `--stop-after`、`--stop-at` | `--max-duration`、`--max-transfer` |
| 指定設定檔 | （daemon 才有 `rsyncd.conf`） | `--config`、`RCLONE_CONFIG` |

### 環境變數對照

| 用途 | rsync | rclone |
| --- | --- | --- |
| 遠端 shell | `RSYNC_RSH` | （設定檔 `ssh` / `key_file` 欄位） |
| 密碼 | `RSYNC_PASSWORD`（daemon；不建議） | `RCLONE_CONFIG_PASS`（設定檔密碼） |
| 代理伺服器 | `RSYNC_PROXY`（連 daemon） | `HTTP_PROXY`、`HTTPS_PROXY`、`NO_PROXY` |
| 任意選項 | 不支援 | `RCLONE_<旗標>`，如 `RCLONE_TRANSFERS=16` |
| 定義遠端 | 不支援 | `RCLONE_CONFIG_<REMOTE>_<KEY>` |
| 日誌等級 | 不適用 | `RCLONE_LOG_LEVEL` |

### 退出碼對照

| 狀況 | rsync | rclone |
| --- | --- | --- |
| 成功 | 0 | 0 |
| 語法錯誤 | 1 | 1 |
| 部分檔案出錯 | 23 | 2（未分類錯誤） |
| 找不到路徑 | 3 | 3（目錄）、4（檔案） |
| 暫時性錯誤 | 30、35（逾時） | 5（重試可能成功） |
| 超過傳輸量或時間 | （無對應，用 `--stop-*`） | 8（`--max-transfer`）、10（`--max-duration`） |
| 超過刪除上限 | 25 | （無專屬代碼） |
| 來源檔案傳輸中消失 | 24 | （無專屬代碼） |

> [!note]
> 在 script 中判斷成功與否時，rsync 要特別容忍 **24**（來源檔案消失）；rclone 的 **5** 代表暫時性錯誤，可決定是否重試。完整列表見 [[rsync#5. 退出碼|rsync 退出碼]] 與 [[rclone#7. 退出碼|rclone 退出碼]]。

---

## 對照速查（做同一件事怎麼下）

| 需求 | rsync | rclone |
| --- | --- | --- |
| 複製目錄內容 | `rsync -av src/ dest/` | `rclone copy src dest` |
| 鏡像同步（含刪除） | `rsync -av --delete src/ dest/` | `rclone sync src dest` |
| 模擬執行 | `-n` | `-n` / `--dry-run` |
| 顯示進度 | `-P` / `--info=progress2` | `-P` |
| 排除檔案 | `--exclude='*.tmp'` | `--exclude '*.tmp'` |
| 限速 | `--bwlimit=10m` | `--bwlimit 10M` |
| 用 checksum 比對 | `-c` | `--checksum` |
| 搬移（傳完刪來源） | `--remove-source-files` | `rclone move` |
| 平行傳輸 | 無（需搭配 `xargs -P` / `parallel`） | `--transfers 16` |
| 遠端 SSH | `user@host:/path` | `sftp remote:` |
| 只同步特定副檔名 | `--include='*/' --include='*.py' --exclude='*'` | `--include '*.py'` 加 `--exclude '*'` |
| 增量快照 | `--link-dest=DIR` | `--backup-dir` 保存被覆蓋版本 |
| 驗證兩邊一致 | `rsync -avnc src/ dest/` | `rclone check src dest` |

---

## 實務建議

- **伺服器 ↔ 伺服器 / NAS**：用 rsync over SSH，增量傳輸對大檔案小幅變動（資料庫 dump、VM image）特別省流量。
- **備份到雲端**：用 rclone；多檔平行 + 自動重試 + 加密，是它的強項。
- **兩者可以組合**：先 rsync 到本機暫存區，再 rclone 上傳雲端；或用 `rclone serve sftp` 讓只認 SSH 的工具存取雲端。
- **刪除類操作**（`--delete`、`rclone sync`、`purge`）務必先 `--dry-run`，並考慮 `--backup-dir` 或 `--max-delete` 作為保險。
- 大量小檔案時，兩者瓶頸都在 metadata 操作；rclone 對雲端可加 `--fast-list`、提高 `--transfers`。
- 需要保留 Linux 權限、owner、ACL 的完整系統備份 → rsync（`-aAXH --numeric-ids`）；雲端物件儲存無法保留這些，先打包再上傳。

## 參考

- rsync 官方：https://rsync.samba.org/
- rclone 官方文件：https://rclone.org/docs/
- rclone 各後端清單：https://rclone.org/overview/
