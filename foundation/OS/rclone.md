---
title: rclone 詳細使用說明
source:
author:
published:
created: 2026-11-24
description: rclone 的 remote 概念、設定檔與環境變數、完整命令列參數、各指令用法、mount / bisync / crypt 與實戰範例
categorization: foundation / OS
tags:
  - linux
  - rclone
  - cloud
  - backup
  - sync
---

> 與 rsync 的差異比較見 [[rsync_rclone]]；主機之間的增量同步見 [[rsync]]。

## 1. 簡介與原理

- rclone 是「雲端儲存的 rsync」，以統一的指令操作 **70+ 種後端**：S3 及相容服務（MinIO、R2、B2…）、Google Drive / Cloud Storage、OneDrive、Dropbox、WebDAV、SFTP、FTP、HTTP、本機、Azure Blob… 
- 以**整個檔案**為單位傳輸（無 delta），靠**多檔平行**、自動重試、斷點與分段上傳取得吞吐量。
- 比對檔案預設用「**mtime + size**」，後端有 hash 時可用 `--checksum`。
- 一個指令格式適用所有後端：`rclone <指令> <來源> <目的>`。

```bash
sudo apt install rclone                          # 版本可能偏舊
curl https://rclone.org/install.sh | sudo bash   # 官方腳本（最新版）
rclone version
rclone selfupdate                                # 官方安裝版可自我更新
```

## 2. 路徑語法與 remote

```text
remote名稱:路徑          gdrive:backup/photos
本機路徑（沒有冒號）      /home/eray/photos
連線字串（免設定檔）      :sftp,host=1.2.3.4,user=me:/var/log
帶參數的 remote          mys3,provider=AWS,region=us-east-1:bucket/dir
```

- `rclone listremotes`：列出已設定 remote。
- **目錄語意**：`copy` / `sync` / `move` 永遠複製來源目錄的**內容**，結尾 `/` 不影響。
- 物件儲存（S3 等）沒有真正的目錄；空目錄預設不會建立，需加 `--create-empty-src-dirs`。

## 3. 設定與外部參數來源

rclone 的任何選項有**四個來源**，優先順序：

> **命令列旗標 > 環境變數 > 設定檔 > 預設值**

### 3.1 設定檔 `rclone.conf`

位置：`~/.config/rclone/rclone.conf`（`rclone config file` 可查），可用 `--config` 或 `RCLONE_CONFIG` 指定。格式為 INI：

```ini
[gdrive]
type = drive
scope = drive
client_id = xxxx.apps.googleusercontent.com
client_secret = xxxx
root_folder_id = 
token = {"access_token":"...","refresh_token":"...","expiry":"..."}

[mys3]
type = s3
provider = AWS
env_auth = false
access_key_id = AKIA...
secret_access_key = ...
region = us-east-1
storage_class = STANDARD

[nas]
type = sftp
host = 192.168.1.10
user = eray
port = 22
key_file = ~/.ssh/id_ed25519

[secret]
type = crypt
remote = gdrive:secret
filename_encryption = standard
directory_name_encryption = true
password = <已混淆>
password2 = <已混淆>
```

常見 remote 的設定欄位：

| 後端 | 重要欄位 |
| --- | --- |
| `drive` | `client_id`、`client_secret`、`scope`（`drive` / `drive.readonly` / `drive.file`）、`root_folder_id`、`team_drive`、`service_account_file` |
| `s3` | `provider`、`access_key_id`、`secret_access_key`、`env_auth`、`region`、`endpoint`、`acl`、`storage_class`、`location_constraint` |
| `sftp` | `host`、`user`、`port`、`pass`、`key_file`、`key_file_pass`、`key_use_agent`、`known_hosts_file`、`shell_type` |
| `webdav` | `url`、`vendor`、`user`、`pass`、`bearer_token` |
| `crypt` | `remote`、`password`、`password2`（salt）、`filename_encryption`（`standard` / `obfuscate` / `off`）、`directory_name_encryption`、`filename_encoding` |
| `alias` | `remote`（別名，指向另一個路徑） |
| `union` | `upstreams`、`action_policy`、`create_policy`（把多個 remote 合併成一個） |

> [!warning] 密碼欄位要「混淆」
> `pass`、`password` 等欄位不能寫明文，要用 `rclone obscure 'mypassword'` 取得混淆字串。注意**混淆不是加密**，`rclone.conf` 仍要妥善保管、不可放進 git。

非互動式建立與管理：

```bash
rclone config create mynas sftp host=192.168.1.10 user=eray key_file=~/.ssh/id_ed25519
rclone config create mys3 s3 provider=AWS access_key_id=... secret_access_key=... region=us-east-1
rclone config update mynas port=2222
rclone config delete mynas
rclone config show / dump / redacted        # redacted 會遮蔽密鑰，適合貼問題回報
rclone config providers                      # 列出所有後端及其選項
rclone config touch                          # 建立空設定檔
```

加密設定檔：`rclone config` 選 `s) Set configuration password`，之後每次執行需密碼，可用 `RCLONE_CONFIG_PASS` 或 `--password-command "pass show rclone"` 提供。

### 3.2 環境變數

| 變數 | 說明 |
| --- | --- |
| `RCLONE_CONFIG` | 設定檔路徑 |
| `RCLONE_CONFIG_PASS` | 設定檔密碼 |
| `RCLONE_<旗標>` | **任何命令列旗標**皆可用環境變數表示：全大寫、`-` 換成 `_`、加上 `RCLONE_` 前綴 |
| `RCLONE_CONFIG_<REMOTE>_<KEY>` | **完全不需設定檔**，用環境變數定義 remote |
| `RCLONE_LOG_LEVEL` | 等同 `--log-level` |
| `RCLONE_CACHE_DIR` | 快取目錄 |
| `HTTP_PROXY`、`HTTPS_PROXY`、`NO_PROXY` | 代理伺服器 |
| `TMPDIR` | 暫存目錄 |

```bash
# 旗標 → 環境變數
export RCLONE_TRANSFERS=16          # 等同 --transfers 16
export RCLONE_BWLIMIT=10M           # 等同 --bwlimit 10M
export RCLONE_DRIVE_CHUNK_SIZE=128M # 後端旗標：--drive-chunk-size

# 免設定檔定義 remote（CI / 容器很實用）
export RCLONE_CONFIG_MYS3_TYPE=s3
export RCLONE_CONFIG_MYS3_PROVIDER=AWS
export RCLONE_CONFIG_MYS3_ACCESS_KEY_ID=AKIA...
export RCLONE_CONFIG_MYS3_SECRET_ACCESS_KEY=...
export RCLONE_CONFIG_MYS3_REGION=us-east-1
rclone lsd mys3:
```

### 3.3 後端選項命名規則

同一個選項有三種寫法，換算規則一致：

| 形式 | 範例 |
| --- | --- |
| 設定檔欄位 | `chunk_size = 128M`（在 `[gdrive]` 內） |
| 命令列旗標 | `--drive-chunk-size 128M` |
| 環境變數 | `RCLONE_DRIVE_CHUNK_SIZE=128M` |

### 3.4 單位格式

| 類型 | 規則 |
| --- | --- |
| 大小 | 預設單位是 KiB；後綴 `B`、`K`、`M`、`G`、`T`、`P`（皆為 1024 進位），如 `--max-size 100M` |
| 時間長度 | `ms`、`s`、`m`、`h`、`d`、`w`、`M`（月）、`y`，可組合，如 `--max-age 7d`、`--timeout 1h30m` |
| 絕對時間 | `2026-11-24`、`2026-11-24T09:00:00`（供 `--max-age` / `--min-age` 使用） |
| 頻寬 | `--bwlimit 10M` 是 **10 MiB/s**（注意不是 Mbit） |

## 4. 命令列旗標完整參考

> `rclone help flags` 列出所有全域旗標；`rclone help flags <關鍵字>` 篩選；`rclone help backend <名稱>` 看後端旗標。

### 4.1 比對與同步行為

| 旗標 | 說明 |
| --- | --- |
| `-n, --dry-run` | 模擬，不實際修改（需 `-v` 才看得到會做什麼） |
| `-i, --interactive` | 每個操作都詢問確認 |
| `-c, --checksum` | 用 hash 與大小比對，不用 mtime |
| `--size-only` | 只比對大小 |
| `-I, --ignore-times` | 一律重傳 |
| `--ignore-size` | 比對時忽略大小 |
| `-u, --update` | 目的端較新則跳過 |
| `--ignore-existing` | 目的端已存在就跳過 |
| `--immutable` | 已存在檔案不可修改；若內容不同則報錯 |
| `--modify-window DURATION` | 時間差在此範圍內視為相同 |
| `--no-traverse` | 傳少量檔案到大型目錄時，不先列舉目的端 |
| `--no-check-dest` | 不檢查目的端（只對 `copy` 有效，可能覆蓋） |
| `--check-first` | 先完成全部檢查再開始傳輸（可預估總量，吃記憶體） |
| `--track-renames` | 偵測改名，改以 server-side move 處理（需 hash） |
| `--track-renames-strategy` | `hash`、`modtime`、`leaf` |
| `--create-empty-src-dirs` | 同步時連空目錄一起建立 |
| `-M, --metadata` | 複製 metadata（權限、mtime 等，依後端支援） |
| `-l, --links` | symlink 轉為 `.rclonelink` 檔案 |
| `-L, --copy-links` | 跟隨 symlink |
| `--skip-links` | 略過 symlink 且不警告 |
| `-x, --one-file-system` | 不跨越檔案系統 |
| `--inplace` | 直接寫入目的檔（部分後端支援） |
| `--max-depth N` | 限制遞迴深度 |
| `--order-by` | 傳輸順序，如 `size,descending`、`modtime,ascending` |
| `--fix-case` | 目的端大小寫不同時改名 |
| `--ignore-case-sync` | 忽略大小寫差異（大小寫不敏感檔案系統） |
| `--refresh-times` | 內容相同但 mtime 不同時，只更新 mtime |

### 4.2 刪除與備份

| 旗標 | 說明 |
| --- | --- |
| `--delete-before` | 傳輸前先刪 |
| `--delete-during` | 邊傳邊刪（**`sync` 預設**） |
| `--delete-after` | 傳完再刪（較安全） |
| `--delete-excluded` | 連被過濾規則排除的目的檔也刪除 |
| `--max-delete N` | 最多刪 N 個檔案，超過就中止 |
| `--max-delete-size SIZE` | 最多刪除總量 |
| `--ignore-errors` | 有錯誤時仍刪除（危險） |
| `--backup-dir remote:path` | 被覆蓋或刪除的檔案移到這裡（必須與目的端**同一 remote**，且不可在目的路徑內） |
| `--suffix SUFFIX` | 備份檔加後綴，常搭配日期：`--suffix .$(date +%F)` |
| `--suffix-keep-extension` | 後綴加在副檔名之前 |

### 4.3 效能與資源

| 旗標 | 說明 |
| --- | --- |
| `--transfers N` | 同時傳輸檔案數（預設 4） |
| `--checkers N` | 同時比對檔案數（預設 8） |
| `--multi-thread-streams N` | 單一大檔下載使用的串流數（預設 4） |
| `--multi-thread-cutoff SIZE` | 超過此大小才用多串流（預設 256M） |
| `--multi-thread-chunk-size SIZE` | 多串流每個區塊大小 |
| `--buffer-size SIZE` | 每個傳輸的記憶體緩衝（預設 16M） |
| `--fast-list` | 以較少 API 呼叫遞迴列舉（S3 / GCS / B2 效果顯著，吃記憶體） |
| `--max-backlog N` | 待處理佇列上限（預設 10000） |
| `--use-mmap` | 用 mmap 釋放記憶體 |
| `--bwlimit RATE` | 限速；`UP:DOWN` 分開設定；可排程：`--bwlimit "08:00,512k 12:00,10M 23:00,off"` |
| `--bwlimit-file RATE` | 單一檔案限速 |
| `--tpslimit N` | 每秒最大 HTTP 請求數 |
| `--tpslimit-burst N` | 請求突發量 |
| `--timeout DURATION` | 無資料傳輸時的逾時（預設 5m） |
| `--contimeout DURATION` | 連線逾時（預設 1m） |
| `--retries N` | 整個指令的重試次數（預設 3） |
| `--retries-sleep DURATION` | 兩次重試之間的等待 |
| `--low-level-retries N` | 單一 HTTP 操作的重試（預設 10） |
| `--max-transfer SIZE` | 傳輸量超過就停止（退出碼 8） |
| `--max-duration DURATION` | 執行時間超過就停止（退出碼 10） |
| `--cutoff-mode` | 達到 `--max-transfer` 時的行為：`hard`、`soft`、`cautious` |
| `--cache-dir DIR` | 快取目錄 |
| `--temp-dir DIR` | 暫存目錄 |

### 4.4 過濾

| 旗標 | 說明 |
| --- | --- |
| `--exclude PATTERN` | 排除 |
| `--exclude-from FILE` | 從檔案讀取排除規則 |
| `--include PATTERN` | 包含（**單獨使用不會排除其他檔案**，需配合 `--exclude '*'`） |
| `--include-from FILE` | 從檔案讀取包含規則 |
| `-f, --filter RULE` | 通用規則，前綴 `+ ` 包含、`- ` 排除 |
| `--filter-from FILE` | 從檔案讀取 filter 規則 |
| `--files-from FILE` | 只處理清單內的檔案（路徑相對於來源） |
| `--files-from-raw FILE` | 同上，不略過註解與空白 |
| `--exclude-if-present NAME` | 目錄內含此檔案就整個排除（如 `.nobackup`） |
| `--min-age / --max-age` | 依修改時間：`--min-age 1h` 只處理**早於** 1 小時前的；`--max-age 7d` 只處理**近** 7 天內的 |
| `--min-size / --max-size` | 依大小 |
| `--ignore-case` | 過濾規則不分大小寫 |

**Pattern 語法**

| 符號 | 意義 |
| --- | --- |
| `*` | 符合任何字元，但不含 `/` |
| `**` | 符合任何字元，**含** `/` |
| `?` | 單一非 `/` 字元 |
| `[a-z]` | 字元集合 |
| `{a,b}` | 多選一，如 `*.{jpg,png}` |
| 開頭 `/` | 錨定在來源根目錄 |
| 結尾 `/` | 只符合目錄 |

> [!important] 規則由上到下，第一個符合者勝出
> 例如「只同步圖片」：`--include '*.{jpg,png}' --exclude '*'`，順序不可顛倒。filter 檔中 `!` 單獨一行可清除先前所有規則。

`filters.txt` 範例：

```text
- *.tmp
- .git/**
+ *.{jpg,png,mp4}
- *
```

### 4.5 輸出與記錄

| 旗標 | 說明 |
| --- | --- |
| `-v` / `-vv` | INFO / DEBUG 層級 |
| `-q, --quiet` | 只輸出錯誤 |
| `--log-level LEVEL` | `DEBUG`、`INFO`、`NOTICE`（預設）、`ERROR` |
| `--log-file FILE` | 寫入記錄檔 |
| `--log-format` | 記錄格式旗標，如 `date,time,microseconds` |
| `--use-json-log` | 以 JSON 格式輸出記錄 |
| `-P, --progress` | 即時進度 |
| `--stats DURATION` | 統計輸出間隔（預設 1m；`0` 關閉） |
| `--stats-one-line` | 統計壓縮成一行 |
| `--stats-log-level` | 統計輸出的記錄層級 |
| `--human-readable` | 人類可讀的數字 |
| `--dump headers,bodies,auth` | 傾印 HTTP 內容（除錯用，**auth 會洩漏密鑰**） |

### 4.6 網路與安全

| 旗標 | 說明 |
| --- | --- |
| `--no-check-certificate` | 不驗證 TLS 憑證（不建議） |
| `--ca-cert FILE` | 指定 CA 憑證 |
| `--client-cert / --client-key` | 客戶端憑證 |
| `--user-agent STRING` | 自訂 User-Agent |
| `--header "Key: Value"` | 附加 HTTP 標頭 |
| `--disable-http2` | 停用 HTTP/2 |
| `--use-server-modtime` | 使用伺服器時間作為 mtime，省去額外 API 呼叫 |
| `--ask-password` | 啟動時詢問設定檔密碼（預設開啟） |
| `--password-command CMD` | 由指令取得設定檔密碼 |
| `--config FILE` | 指定設定檔 |

## 5. 指令詳解

### 5.1 列表與查詢

| 指令 | 說明與常用旗標 |
| --- | --- |
| `rclone ls remote:path` | 遞迴列出檔案與大小 |
| `rclone lsl remote:path` | 同上並含修改時間 |
| `rclone lsd remote:path` | 只列目錄 |
| `rclone lsf remote:path` | 簡潔輸出，適合 script；`--format`、`--separator`、`-R`、`--files-only`、`--dirs-only`、`--hash` |
| `rclone lsjson remote:path` | JSON 輸出；`--hash`、`-R`、`--no-modtime`、`--no-mimetype`、`--metadata` |
| `rclone tree remote:path` | 樹狀顯示 |
| `rclone ncdu remote:path` | 互動式磁碟用量分析（TUI） |
| `rclone size remote:path` | 總檔案數與容量；`--json` |
| `rclone about remote:` | 查詢儲存配額 |
| `rclone cat remote:file` | 輸出檔案內容；`--offset`、`--count`、`--head`、`--tail` |
| `rclone md5sum / sha1sum / hashsum` | 計算或列出 hash |

`lsf --format` 字母：`p` 路徑、`s` 大小、`t` 修改時間、`h` hash、`i` ID、`m` mimetype、`e` 加密後名稱、`T` storage tier。

```bash
rclone lsf gdrive:backup --format "pst" --separator ";" -R --files-only
rclone lsjson gdrive:backup --hash --no-mimetype -R --files-only | jq '.[0]'
```

### 5.2 複製、同步、搬移

| 指令 | 說明 |
| --- | --- |
| `rclone copy SRC DST` | 複製，**不刪除**目的端任何東西 |
| `rclone sync SRC DST` | 讓目的端等於來源（**會刪檔**） |
| `rclone move SRC DST` | 傳完後刪除來源；`--delete-empty-src-dirs` 連空目錄一併清除 |
| `rclone copyto SRC DST` | 單一檔案或目錄，可**改名** |
| `rclone moveto SRC DST` | 同上，搬移 |
| `rclone copyurl URL DST` | 從 URL 下載到 remote；`--auto-filename`、`--no-clobber` |
| `rclone bisync A B` | 雙向同步（見 5.5） |

```bash
rclone copy /data gdrive:backup -P
rclone sync /data gdrive:backup -P --backup-dir gdrive:backup_old/$(date +%F) --max-delete 50
rclone copyto report.pdf gdrive:docs/2026-report.pdf
rclone copy gdrive:photos s3:my-bucket/photos -P     # 雲端對雲端
```

> [!danger] `sync` 與 `purge` 都會刪資料
> 一律先 `-n -v` 預覽；方向寫反會把來源當成多餘資料刪掉。重要資料加 `--backup-dir` 與 `--max-delete`。

### 5.3 驗證

| 指令 | 說明 |
| --- | --- |
| `rclone check SRC DST` | 比對兩邊是否一致；`--one-way`、`--download`（直接下載比對內容）、`--differ FILE`、`--missing-on-dst FILE`、`--missing-on-src FILE`、`--match FILE`、`--combined FILE` |
| `rclone cryptcheck SRC crypt:` | 加密 remote 專用比對 |
| `rclone checksum HASH SUMFILE DST` | 以 hash 檔（如 `sha256sum` 的輸出）驗證 remote 上的檔案 |

```bash
rclone check /data gdrive:backup --one-way --combined diff.txt
```

### 5.4 刪除與清理

| 指令 | 說明 |
| --- | --- |
| `rclone delete remote:path` | 刪除路徑下檔案，**保留目錄**；可加過濾旗標、`--rmdirs` |
| `rclone deletefile remote:file` | 刪除單一檔案 |
| `rclone purge remote:path` | 整個目錄與內容全部刪除（不吃過濾規則） |
| `rclone mkdir / rmdir / rmdirs` | 建立 / 刪除空目錄 / 遞迴刪除空目錄 |
| `rclone cleanup remote:` | 清空垃圾桶或舊版本（依後端） |
| `rclone dedupe remote:path` | 處理 Google Drive 等允許同名檔案的重複；`--dedupe-mode`：`interactive`、`skip`、`first`、`newest`、`oldest`、`largest`、`smallest`、`rename`、`list` |

### 5.5 進階：bisync 雙向同步

```bash
rclone bisync /data gdrive:data --resync            # 第一次：建立基準
rclone bisync /data gdrive:data                     # 之後的同步
rclone bisync /data gdrive:data --dry-run
```

| 旗標 | 說明 |
| --- | --- |
| `--resync` | 重建基準（第一次或大量錯誤後） |
| `--check-access` | 兩邊都要有 `RCLONE_TEST` 檔案才同步，防止掛載失敗被誤判為「全刪除」 |
| `--check-filename NAME` | 自訂上述檢查檔名 |
| `--max-delete PERCENT` | 超過此刪除百分比就中止（預設 50） |
| `--force` | 無視 `--max-delete` 保護 |
| `--conflict-resolve` | 衝突處理：`none`、`newer`、`older`、`larger`、`smaller`、`path1`、`path2` |
| `--conflict-loser` | 輸家檔案處理：`num`、`pathname`、`delete` |
| `--resilient` | 發生可恢復錯誤後下次自動重試而非要求 `--resync` |
| `--recover` | 嘗試從中斷狀態恢復 |
| `--workdir DIR` | 狀態檔位置（預設 `~/.cache/rclone/bisync`） |
| `--filters-file FILE` | bisync 專用過濾檔 |
| `--compare` | 比對依據：`size`、`modtime`、`checksum` |

> [!note]
> bisync 仍在快速演進，**旗標因版本而異**，以 `rclone bisync --help` 為準，上線前務必先 `--dry-run`。

### 5.6 進階：mount 掛載

```bash
mkdir -p ~/gdrive
rclone mount gdrive: ~/gdrive --vfs-cache-mode full --daemon
fusermount -u ~/gdrive        # 卸載（macOS 用 umount）
```

| 旗標 | 說明 |
| --- | --- |
| `--vfs-cache-mode` | `off`（預設，無法隨機寫入）、`minimal`、`writes`、`full`（相容性最好，一般程式建議用） |
| `--vfs-cache-max-size SIZE` | 快取上限，如 `20G` |
| `--vfs-cache-max-age DURATION` | 快取保留時間（預設 1h） |
| `--vfs-read-ahead SIZE` | 預讀大小（串流影片可提高） |
| `--vfs-write-back DURATION` | 寫入延遲上傳時間（預設 5s） |
| `--vfs-fast-fingerprint` | 加速快取檔案判斷 |
| `--dir-cache-time DURATION` | 目錄列表快取時間（預設 5m，可拉長到 `72h`） |
| `--poll-interval DURATION` | 輪詢遠端變動（預設 1m） |
| `--attr-timeout DURATION` | 屬性快取時間 |
| `--allow-other` | 讓其他使用者也能存取（需 `/etc/fuse.conf` 啟用 `user_allow_other`） |
| `--allow-non-empty` | 允許掛載到非空目錄 |
| `--read-only` | 唯讀 |
| `--umask / --uid / --gid` | 權限與擁有者 |
| `--default-permissions` | 依 mode 位元檢查權限 |
| `--volname NAME` | 磁碟區名稱（Windows / macOS） |
| `--daemon` | 背景執行 |
| `-o OPTION` | 傳遞額外 FUSE 選項 |

systemd 服務（`/etc/systemd/system/rclone-gdrive.service`）：

```ini
[Unit]
Description=rclone mount gdrive
After=network-online.target
Wants=network-online.target

[Service]
Type=notify
User=eray
ExecStart=/usr/bin/rclone mount gdrive: /mnt/gdrive \
  --vfs-cache-mode full --vfs-cache-max-size 20G \
  --dir-cache-time 72h --allow-other
ExecStop=/bin/fusermount -uz /mnt/gdrive
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

### 5.7 進階：serve 對外提供服務

```bash
rclone serve http   gdrive:media --addr :8080 --read-only
rclone serve webdav gdrive:docs  --addr :8081 --user me --pass secret
rclone serve sftp   gdrive:data  --addr :2022 --user me --pass secret
rclone serve ftp / dlna / restic / s3 / docker / nfs ...
```

- 共同旗標：`--addr`、`--user`、`--pass`、`--read-only`、`--vfs-*`（同 mount）。
- `serve s3` 可把任何後端偽裝成 S3 端點，`serve restic` 可當作 restic 的儲存後端。

### 5.8 加密（crypt）

1. `rclone config` → `n` 新增 → 名稱例如 `secret` → 類型選 `crypt`。
2. `remote` 填底層路徑（如 `gdrive:secret`）。
3. 選擇檔名加密：`standard`（完整加密）、`obfuscate`（混淆）、`off`（只加密內容）。
4. 設定密碼與 salt（`password2`）。

```bash
rclone copy /data secret: -P          # 上傳後，雲端上的檔名與內容皆為密文
rclone ls   secret:                   # 透過 crypt 看到明文
rclone ls   gdrive:secret             # 直接看底層：只看到亂碼
```

> [!danger] 密碼遺失 = 資料無法復原
> 請另外保存 `password` 與 `password2`，或備份 `rclone.conf`。

### 5.9 其他常用指令

| 指令 | 說明 |
| --- | --- |
| `rclone config` | 互動式設定精靈 |
| `rclone authorize "drive"` | 無頭伺服器 OAuth：在有瀏覽器的電腦執行，將 token 貼回伺服器 |
| `rclone obscure PASSWORD` | 產生混淆字串（供 `pass` 欄位） |
| `rclone link remote:path` | 產生分享連結；`--expire` |
| `rclone rcd` / `rclone rc` | 遠端控制 daemon；`--rc-web-gui` 提供網頁介面 |
| `rclone completion bash` | 產生自動補全 |
| `rclone version` / `selfupdate` | 版本與自我更新 |

## 6. 後端常用旗標

### Google Drive

| 旗標 | 說明 |
| --- | --- |
| `--drive-chunk-size 128M` | 上傳區塊大小（越大越快，記憶體使用 = 大小 × transfers） |
| `--drive-use-trash=false` | 刪除時直接永久刪除，不進垃圾桶 |
| `--drive-shared-with-me` | 顯示「與我共用」的內容 |
| `--drive-skip-gdocs` | 略過 Google 文件類檔案 |
| `--drive-export-formats` | Google 文件匯出格式（如 `docx,xlsx,pdf`） |
| `--drive-server-side-across-configs` | 不同 remote 之間允許 server-side 複製 |
| `--drive-stop-on-upload-limit` | 遇到每日 750GB 上傳限制就停止 |
| `--drive-acknowledge-abuse` | 允許下載被標記為可能有害的檔案 |

### S3 及相容服務

| 旗標 | 說明 |
| --- | --- |
| `--s3-chunk-size` | 分段上傳區塊大小（預設 5M） |
| `--s3-upload-concurrency` | 單檔分段上傳並行數 |
| `--s3-upload-cutoff` | 超過此大小改用分段上傳 |
| `--s3-storage-class` | 儲存類別：`STANDARD_IA`、`GLACIER`、`DEEP_ARCHIVE`… |
| `--s3-acl` | 物件權限，如 `private` |
| `--s3-no-check-bucket` | 不檢查 / 建立 bucket（權限受限的 key 常需要） |
| `--s3-disable-checksum` | 不對上傳計算 MD5（大檔加速） |
| `--s3-endpoint` | 自訂端點（MinIO、R2…） |

### SFTP

| 旗標 | 說明 |
| --- | --- |
| `--sftp-concurrency` | 同時請求數（預設 64） |
| `--sftp-set-modtime=false` | 不設定 mtime（部分伺服器不支援） |
| `--sftp-disable-hashcheck` | 不要求遠端計算 hash |
| `--sftp-key-file / --sftp-pass` | 金鑰 / 密碼（`pass` 需 obscure） |

## 7. 退出碼

| 碼 | 意義 |
| --- | --- |
| 0 | 成功 |
| 1 | 語法或用法錯誤 |
| 2 | 其他未分類錯誤 |
| 3 | 找不到目錄 |
| 4 | 找不到檔案 |
| 5 | 暫時性錯誤（重試可能成功） |
| 6 | 較輕微錯誤（如 HTTP 461） |
| 7 | 嚴重錯誤（重試無效） |
| 8 | 傳輸量超過 `--max-transfer` |
| 9 | 成功，但沒有任何檔案被傳輸（搭配 `--error-on-no-transfer`） |
| 10 | 執行時間超過 `--max-duration` |

## 8. 實戰範例

### 8.1 每日備份到雲端（含歷史版本）

```bash
#!/bin/bash
set -euo pipefail
rclone sync /data gdrive:backup/current \
  --backup-dir gdrive:backup/archive/$(date +%F) \
  --exclude '.cache/**' --exclude '*.tmp' \
  --transfers 8 --checkers 16 --fast-list \
  --max-delete 100 \
  --log-file /var/log/rclone_backup.log --log-level INFO \
  --stats 1m --stats-one-line
```

### 8.2 只上傳近 24 小時有變更的檔案

```bash
rclone copy /data gdrive:backup --max-age 24h --no-traverse -P
```

### 8.3 網路頻寬排程

```bash
rclone copy /data gdrive:backup --bwlimit "08:00,512k 18:00,10M 23:00,off" -P
```

### 8.4 大量小檔案

```bash
rclone copy /data s3:bucket/data --transfers 32 --checkers 64 --fast-list -P
```

### 8.5 壓縮後再上傳大型資料夾

```bash
tar -cf - /data | rclone rcat gdrive:backup/data_$(date +%F).tar
```

### 8.6 用 rsync 做本機、rclone 做雲端（兩階段）

```bash
rsync -a --delete /data/ /srv/staging/
rclone sync /srv/staging gdrive:backup -P
```

### 8.7 crontab

```bash
0 3 * * * flock -n /tmp/rclone.lock /usr/bin/rclone sync /data gdrive:backup --log-file=/var/log/rclone.log --log-level INFO
```

### 8.8 雲端對雲端（server-side）

```bash
rclone copy gdrive:src gdrive:dst --drive-server-side-across-configs -P
```

同一雲端內可 server-side 複製，**不經過本機頻寬**。

## 9. 常見問題

- **`directory not found`（退出碼 3）**：路徑錯或 remote 名稱打錯，用 `rclone lsd remote:` 確認。
- **Google Drive 403 / rate limit**：建立自己的 `client_id`，並降低 `--tpslimit`、`--transfers`。
- **上傳大檔記憶體爆掉**：記憶體約為 `chunk_size × transfers`，調小 `--drive-chunk-size` 或 `--s3-chunk-size`。
- **空資料夾沒同步**：物件儲存沒有真目錄，加 `--create-empty-src-dirs`。
- **mount 後 `Permission denied` 或其他使用者看不到**：加 `--allow-other`，並確認 `/etc/fuse.conf`。
- **同步後 mtime 全部不同**：目的端不支援 mtime，改用 `--size-only` 或 `--checksum`。
- **token 過期**：`rclone config reconnect remote:` 重新授權。
- **`include` 沒有只複製指定檔案**：忘了在最後加 `--exclude '*'`。
- **想看實際做了什麼**：`-vv --dry-run`，或 `--dump headers` 看 HTTP（注意別貼出含密鑰的輸出）。

## 10. 參考

- 官方文件：https://rclone.org/docs/
- 後端總覽：https://rclone.org/overview/
- 旗標總覽：https://rclone.org/flags/
- 過濾規則：https://rclone.org/filtering/
