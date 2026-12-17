---
title: rsync 詳細使用說明
source:
author:
published:
created: 2026-11-24
description: rsync 的運作原理、完整命令列參數、環境變數、daemon 設定檔、退出碼與實戰範例
categorization: foundation / OS
tags:
  - linux
  - rsync
  - backup
  - sync
---
裡
> 與 rclone 的差異比較見 [[rsync_rclone]]；雲端同步見 [[rclone]]。

## 1. 簡介與原理

- rsync 是**增量檔案同步**工具，支援本機、SSH、rsync daemon 三種傳輸方式。
- **delta-transfer 演算法**：接收端把目的檔切成區塊並回傳 rolling checksum（弱雜湊）與強雜湊，發送端只傳「不相符」的區塊，所以大檔案小幅變動時非常省流量。
- 預設以「**mtime + size**」判斷檔案是否需要傳輸，不用讀檔案內容。
- 版本差異：Linux 多為 3.x（3.2 之後支援 zstd / lz4 壓縮、xxhash 校驗、預設保護遠端參數）；**macOS 內建為舊版 2.6.9 或 openrsync**，部分參數不可用（如 `--info`、`--zc`）。先用 `rsync --version` 確認。

```bash
sudo apt install rsync        # Debian / Ubuntu
sudo pacman -S rsync          # Arch
rsync --version
```

## 2. 三種使用模式

```bash
rsync [選項] 來源... 目的地
```

| 模式 | 寫法 | 說明 |
| --- | --- | --- |
| 本機 | `rsync -a /src/ /dst/` | 兩端都是本機路徑 |
| 遠端 shell（SSH） | `rsync -a /src/ user@host:/dst/` | 路徑只有**一個冒號**；預設用 ssh |
| rsync daemon | `rsync -a /src/ host::module/dst/` 或 `rsync://host/module/dst/` | **雙冒號**或 `rsync://`，連 TCP 873 |

> [!warning] 來源與目的地只能有一端是遠端
> rsync 不能直接做「遠端 A → 遠端 B」，需要在其中一台機器上執行。

### 來源結尾斜線

```bash
rsync -a src  dest/      # → dest/src/...   （目錄本身）
rsync -a src/ dest/      # → dest/...       （目錄內容）
```

目的地結尾的 `/` 通常沒差；**來源**的才有差。

### 多個來源

```bash
rsync -a file1 dir2/ user@host:/dst/
```

## 3. 外部參數（命令列選項）完整參考

> 下表依功能分組。`rsync --help` 看簡版，`man rsync` 看完整說明。

### 3.1 基本與 archive 群組

| 參數 | 說明 |
| --- | --- |
| `-a, --archive` | 等同 `-rlptgoD`，最常用 |
| `-r, --recursive` | 遞迴進入目錄 |
| `-d, --dirs` | 只處理目錄本身，不遞迴 |
| `-l, --links` | symlink 當作 symlink 複製 |
| `-L, --copy-links` | 把 symlink 換成它指向的實際檔案 |
| `-k, --copy-dirlinks` | 來源中指向目錄的 symlink 當作目錄處理 |
| `-K, --keep-dirlinks` | 目的端指向目錄的 symlink 當作目錄 |
| `--safe-links` | 忽略指向來源樹之外的 symlink |
| `--munge-links` | 破壞 symlink 使其不可用（daemon 安全用） |
| `-H, --hard-links` | 保留 hardlink |
| `-p, --perms` | 保留權限 |
| `-E, --executability` | 只保留執行位元 |
| `-o, --owner` | 保留擁有者（需 root） |
| `-g, --group` | 保留群組 |
| `-t, --times` | 保留修改時間（**不加則下次全部重傳**） |
| `-U, --atimes` / `-N, --crtimes` | 保留存取時間 / 建立時間 |
| `-O, --omit-dir-times` | 不保留目錄的修改時間 |
| `-J, --omit-link-times` | 不保留 symlink 的修改時間 |
| `-D` | 等同 `--devices --specials`（裝置檔與特殊檔） |
| `-A, --acls` | 保留 ACL（隱含 `-p`） |
| `-X, --xattrs` | 保留擴充屬性 |
| `--fake-super` | 用 xattr 儲存 owner / 權限，非 root 也能完整備份 |
| `--numeric-ids` | 不依名稱對應 uid / gid，直接用數字（備份還原建議加） |
| `--chmod=CHMOD` | 對目的檔套用權限，如 `--chmod=D755,F644` |
| `--chown=USER:GROUP` | 指定目的檔擁有者（需 root） |
| `--usermap / --groupmap` | 名稱對應表，如 `--usermap=www:nginx` |

### 3.2 比對與傳輸行為

| 參數                                    | 說明                                            |
| ------------------------------------- | --------------------------------------------- |
| `-c, --checksum`                      | 用 checksum 比對，**準但需讀完整檔案**                    |
| `--checksum-choice=ALGO` / `--cc`     | 選擇校驗演算法：`md5`、`xxh64`、`xxh3`、`xxh128`（3.2+）   |
| `--size-only`                         | 只比對大小                                         |
| `-I, --ignore-times`                  | 一律重傳，不看時間與大小                                  |
| `--modify-window=N`                   | 時間差在 N 秒內視為相同（FAT 檔案系統用 `1` 或 `2`）            |
| `-u, --update`                        | 目的端較新則跳過                                      |
| `--existing`                          | 只更新目的端已存在的檔案，不新增                              |
| `--ignore-existing`                   | 目的端已存在就一律跳過                                   |
| `-W, --whole-file`                    | 不做 delta，整檔傳（本機或高速網路反而更快；**本機模式預設啟用**）        |
| `-B, --block-size=N`                  | 指定 delta 區塊大小                                 |
| `-S, --sparse`                        | 稀疏檔案處理（省空間）                                   |
| `--preallocate`                       | 預先配置檔案空間，減少碎片                                 |
| `-x, --one-file-system`               | 不跨越檔案系統                                       |
| `-y, --fuzzy`                         | 找不到同名檔時，用相似檔案當 delta 基底（改檔名時有用）               |
| `-m, --prune-empty-dirs`              | 不建立空目錄（搭配 include / exclude 時很實用）             |
| `-R, --relative`                      | 使用相對路徑，保留來源路徑結構（可用 `/./` 標記起點）                |
| `--no-implied-dirs`                   | 搭配 `-R`，不建立隱含的上層目錄屬性                          |
| `--files-from=FILE`                   | 從檔案讀取要傳的清單（隱含 `-R`，且**不隱含** `-r`）             |
| `-0, --from0`                         | 搭配 `--files-from` / `--exclude-from`，以 NUL 分隔 |
| `--max-size=SIZE` / `--min-size=SIZE` | 大小上下限，如 `100M`、`1G`                           |
| `--remove-source-files`               | 傳成功後刪除來源檔案（等同「搬移」，不會刪目錄）                      |

### 3.3 續傳、暫存與原子性

| 參數 | 說明 |
| --- | --- |
| `--partial` | 中斷時保留已傳一半的檔案 |
| `--partial-dir=DIR` | 把未完成檔放到 DIR（如 `.rsync-partial`），完成才搬回，目的目錄不會看到殘檔 |
| `-P` | 等同 `--partial --progress` |
| `--append` | 目的檔當作來源檔的前段，只附加後段（**不驗證**前段） |
| `--append-verify` | 同上，但會用 checksum 驗證前段 |
| `--inplace` | 直接改寫目的檔（省空間；中斷時目的檔可能損壞） |
| `-T, --temp-dir=DIR` | 暫存檔放這裡 |
| `--delay-updates` | 全部傳完才一起換名，讓目的端更新更接近原子操作 |

### 3.4 刪除控制

| 參數 | 說明 |
| --- | --- |
| `--delete` | 刪除目的端多餘檔案（需配合 `-r` 或 `-a`） |
| `--delete-before` | 傳輸前先刪 |
| `--delete-during` | 傳輸中邊傳邊刪（3.x 預設） |
| `--delete-delay` | 傳輸中找出要刪的，結束後才刪 |
| `--delete-after` | 傳完再刪（最安全，但需要更多空間） |
| `--delete-excluded` | 連被 exclude 的檔案也從目的端刪掉 |
| `--delete-missing-args` | 來源參數不存在就刪除目的端對應檔 |
| `--max-delete=N` | 最多刪 N 個，超過就停（退出碼 25） |
| `--ignore-errors` | I/O 錯誤時仍刪除 |
| `--force` | 目錄非空也強制刪除 |

### 3.5 備份與增量快照

| 參數 | 說明 |
| --- | --- |
| `-b, --backup` | 被覆蓋或刪除的檔案先改名備份 |
| `--backup-dir=DIR` | 備份檔改放到 DIR（保留路徑結構） |
| `--suffix=SUFFIX` | 備份檔後綴，預設 `~` |
| `--link-dest=DIR` | 未變動的檔案以 **hardlink** 指向 DIR 內的相同檔案 |
| `--copy-dest=DIR` | 未變動的檔案從 DIR **複製**（不 hardlink） |
| `--compare-dest=DIR` | 與 DIR 內的檔案相同就**不傳**，也不放到目的端 |

### 3.6 過濾（include / exclude）

| 參數                    | 說明                                                                           |
| --------------------- | ---------------------------------------------------------------------------- |
| `--exclude=PATTERN`   | 排除符合的檔案                                                                      |
| `--exclude-from=FILE` | 從檔案讀取排除規則                                                                    |
| `--include=PATTERN`   | 包含符合的檔案                                                                      |
| `--include-from=FILE` | 從檔案讀取包含規則                                                                    |
| `-f, --filter=RULE`   | 通用過濾規則（`+` 包含、`-` 排除、`merge`、`dir-merge`…）                                   |
| `-F`                  | 等同 `--filter='dir-merge /.rsync-filter'`，重複兩次 `-FF` 會連 `.rsync-filter` 本身也排除 |
| `-C, --cvs-exclude`   | 自動排除 `.git`、`*.o`、`*~` 等常見垃圾檔                                                |

**Pattern 語法**

| 符號 | 意義 |
| --- | --- |
| `*` | 符合任何字元，但不含 `/` |
| `**` | 符合任何字元，**含** `/` |
| `?` | 符合單一個非 `/` 字元 |
| `[abc]` | 字元集合 |
| 開頭 `/` | 錨定在傳輸根目錄（只比對最上層） |
| 結尾 `/` | 只符合目錄 |

> [!important] 過濾規則是「由上到下、第一個符合者勝出」
> - 想「只同步 `*.py`」要寫：`--include='*/' --include='*.py' --exclude='*'`，順序不可顛倒。
> - 目錄被排除後，其中的檔案不會再被看見；要先 include 該目錄。
> - 搭配 `-m` 可避免留下一堆空目錄。

### 3.7 輸出、進度與記錄

| 參數 | 說明 |
| --- | --- |
| `-v, -vv, -vvv` | 增加詳細程度 |
| `-q, --quiet` | 只輸出錯誤 |
| `-h, --human-readable` | 人類可讀的大小 |
| `--progress` | 逐檔進度 |
| `--info=FLAGS` | 細部資訊旗標，如 `progress2`（整體進度）、`stats2`、`name1`、`del`；`--info=help` 列出全部 |
| `--debug=FLAGS` | 除錯旗標，`--debug=help` 列出 |
| `--stats` | 結束時輸出傳輸統計 |
| `-i, --itemize-changes` | 每個檔案輸出變更摘要（見下方圖例） |
| `--out-format=FORMAT` | 自訂輸出格式，如 `'%n %l'` |
| `--list-only` | 只列出會傳哪些檔案，不實際傳 |
| `--log-file=FILE` | 寫入記錄檔 |
| `--log-file-format=FMT` | 記錄檔格式 |
| `-n, --dry-run` | 模擬，不實際修改 |

**`-i` 輸出圖例**：格式為 `YXcstpoguax`

| 位置 | 值 |
| --- | --- |
| Y（更新類型） | `<` 發送、`>` 接收、`c` 本機建立 / 變更、`h` hardlink、`.` 無變更、`*` 訊息（如 `*deleting`） |
| X（檔案類型） | `f` 檔案、`d` 目錄、`L` symlink、`D` 裝置、`S` 特殊檔 |
| 其餘 | `c` 校驗不同、`s` 大小、`t` 時間、`p` 權限、`o` owner、`g` group、`u` atime / crtime、`a` ACL、`x` xattr；`+` 代表新檔，`.` 代表該屬性未變 |

範例：`>f+++++++++` 新檔、`>f.st......` 大小與時間變更、`cd+++++++++` 新目錄、`*deleting` 將刪除。

### 3.8 網路與連線

| 參數 | 說明 |
| --- | --- |
| `-e, --rsh=COMMAND` | 指定遠端 shell，如 `-e "ssh -p 2222 -i ~/.ssh/id_ed25519"` |
| `--rsync-path=PROGRAM` | 遠端 rsync 的路徑或指令，如 `"sudo rsync"` |
| `--port=PORT` | daemon 連接埠（預設 873） |
| `--address=ADDR` | 綁定本機來源位址 |
| `--sockopts=OPTS` | 自訂 socket 選項 |
| `--bwlimit=RATE` | 限速，單位預設 KiB/s，可加 `K` / `M`，如 `--bwlimit=10m` |
| `--timeout=SECONDS` | I/O 逾時 |
| `--contimeout=SECONDS` | 連線 daemon 逾時 |
| `--password-file=FILE` | daemon 密碼檔（內容只有密碼，權限須 `600`） |
| `-4, -6` | 強制 IPv4 / IPv6 |
| `-z, --compress` | 傳輸時壓縮 |
| `--zc=ALGO / --compress-choice` | 壓縮演算法：`zstd`、`lz4`、`zlibx`、`zlib`（3.2.3+） |
| `--zl=LEVEL / --compress-level` | 壓縮等級 |
| `--skip-compress=LIST` | 不壓縮的副檔名（如 `gz/jpg/mp4/zip`） |
| `--protocol=NUM` | 強制使用較舊協定版本，相容舊機器 |
| `--stop-after=MINS` / `--stop-at=TIME` | 到時間自動停止（新版） |
| `-8, --8-bit-output` | 不轉義非 ASCII 檔名（顯示中文檔名時很有用） |

> [!tip] 中文檔名
> 輸出若出現 `\#346\#...`，加上 `-8`，並確認終端機 `LANG` 為 UTF-8。

## 4. 環境變數

| 變數 | 說明 |
| --- | --- |
| `RSYNC_RSH` | 預設遠端 shell，等同 `-e` |
| `RSYNC_PROXY` | 透過 HTTP proxy 連 daemon，格式 `host:port` |
| `RSYNC_PASSWORD` | daemon 密碼（**ps 與環境中可見，不建議，改用 `--password-file`**） |
| `RSYNC_CONNECT_PROG` | 以指定程式建立連線（取代 TCP 連線） |
| `RSYNC_PARTIAL_DIR` | 預設的 `--partial-dir` |
| `RSYNC_ICONV` | 預設的 `--iconv` 字元集轉換 |
| `RSYNC_OLD_ARGS` | 設為 `1` 讓遠端參數用舊式（未保護）解析 |
| `RSYNC_PROTECT_ARGS` | 設為 `0` 關閉遠端參數保護 |
| `CVSIGNORE` | 額外的 `-C` 排除規則 |
| `USER`、`LOGNAME` | daemon 連線時預設的使用者名稱 |

```bash
export RSYNC_RSH="ssh -p 2222 -i ~/.ssh/backup_key"
rsync -a /data/ user@host:/backup/        # 自動使用上面的 ssh 參數
```

## 5. 退出碼

| 碼 | 意義 |
| --- | --- |
| 0 | 成功 |
| 1 | 語法或用法錯誤 |
| 2 | 協定不相容 |
| 3 | 選擇輸入 / 輸出檔案或目錄時出錯 |
| 5 | 啟動 client-server 協定時出錯 |
| 10 | socket I/O 錯誤 |
| 11 | 檔案 I/O 錯誤 |
| 12 | 資料流錯誤 |
| 13 | 診斷程式錯誤 |
| 14 | IPC 錯誤 |
| 20 | 收到 SIGUSR1 或 SIGINT |
| 23 | 部分檔案因錯誤未傳完 |
| 24 | 部分來源檔案在傳輸中消失（常見於備份正在寫入的目錄，通常可忽略） |
| 25 | 超過 `--max-delete` 限制 |
| 30 | 資料傳送 / 接收逾時 |
| 35 | 等待 daemon 連線逾時 |

```bash
rsync -a /data/ /backup/ ; rc=$?
[ $rc -eq 0 ] || [ $rc -eq 24 ] || echo "rsync failed: $rc"
```

## 6. rsync daemon（TCP 873）

適合內網大量備份、不想為每個使用者開 SSH 帳號的情境。

### 6.1 `/etc/rsyncd.conf`

全域參數寫在最上方，模組以 `[名稱]` 分段：

```ini
# 全域參數
uid = nobody
gid = nogroup
use chroot = yes
max connections = 4
pid file = /var/run/rsyncd.pid
log file = /var/log/rsyncd.log
motd file = /etc/rsyncd.motd
port = 873

# 模組
[backup]
    path = /srv/backup
    comment = backup area
    read only = no
    list = yes
    auth users = bob
    secrets file = /etc/rsyncd.secrets
    hosts allow = 192.168.1.0/24
    hosts deny = *
    exclude = *.tmp
```

| 參數 | 說明 |
| --- | --- |
| `path` | 模組對應的實體路徑（必要） |
| `comment` | 模組說明 |
| `read only` / `write only` | 唯讀 / 唯寫 |
| `list` | 是否出現在模組列表 |
| `uid` / `gid` | 以哪個使用者 / 群組身分存取檔案 |
| `use chroot` | 是否 chroot 到 path（安全，但需 root 啟動） |
| `max connections` | 最大同時連線數 |
| `hosts allow` / `hosts deny` | IP 白名單 / 黑名單 |
| `auth users` | 允許的帳號（逗號分隔） |
| `secrets file` | 帳號密碼檔 |
| `exclude` / `include` / `filter` | 模組層級過濾規則 |
| `timeout` | I/O 逾時 |
| `refuse options` | 禁止客戶端使用的選項，如 `delete` |
| `fake super` | 用 xattr 儲存 owner，不必 root |
| `numeric ids` | 數字 uid / gid |
| `transfer logging` | 記錄每次傳輸 |
| `dont compress` | 不壓縮的副檔名清單 |

`/etc/rsyncd.secrets`（權限須 `600`）：

```text
bob:mypassword
```

### 6.2 啟動與連線

```bash
sudo systemctl enable --now rsync            # Debian / Ubuntu（rsync.service）
# 或手動：sudo rsync --daemon

rsync host::                                  # 列出模組
rsync -av --password-file=~/.rsync.pass ./data/ bob@host::backup/
rsync -av rsync://bob@host/backup/ ./restore/
```

客戶端密碼檔只有一行密碼：`echo 'mypassword' > ~/.rsync.pass && chmod 600 ~/.rsync.pass`

> [!warning] daemon 預設**不加密**
> 傳輸內容明文，只適合受信任的內網；跨網路請走 SSH，或用 SSH tunnel 轉發 873。

## 7. 限制 SSH 金鑰只能跑 rsync（rrsync）

在遠端 `~/.ssh/authorized_keys` 限定該金鑰只能對特定目錄用 rsync：

```text
command="rrsync -ro /srv/data",restrict ssh-ed25519 AAAA... backup@client
```

- `-ro` 唯讀、`-wo` 唯寫。
- `rrsync` 隨 rsync 套件提供（部分發行版需另外安裝或位於 `/usr/share/doc/rsync/scripts/`）。

## 8. 實戰範例

### 8.1 鏡像同步（先模擬再執行）

```bash
rsync -avhn --delete /data/ /backup/data/     # 先看會刪什麼
rsync -avh  --delete /data/ /backup/data/
```

### 8.2 增量快照備份（hardlink）

```bash
today=$(date +%F)
rsync -a --delete --link-dest=/backup/latest /data/ /backup/$today/
ln -sfn /backup/$today /backup/latest
```

每份備份看起來都是完整的，但未變動的檔案只佔一份空間。

### 8.3 完整系統備份

```bash
sudo rsync -aAXHv --numeric-ids \
  --exclude={"/dev/*","/proc/*","/sys/*","/tmp/*","/run/*","/mnt/*","/media/*","/lost+found"} \
  / /mnt/backup/
```

### 8.4 只同步特定副檔名

```bash
rsync -avm --include='*/' --include='*.py' --exclude='*' src/ dest/
```

### 8.5 傳清單內的檔案（保留路徑結構）

```bash
rsync -aR --files-from=list.txt /var/log/ user@host:/backup/
```

### 8.6 大檔案續傳與限速

```bash
rsync -avP --partial-dir=.rsync-partial --bwlimit=20m bigfile.iso user@host:/data/
```

### 8.7 遠端用 sudo 讀取 root 檔案

```bash
rsync -avz --rsync-path="sudo rsync" user@host:/etc/ ./etc_backup/
```

需在遠端設定 `sudo` 免密碼（NOPASSWD）。

### 8.8 FAT / exFAT 目的端

```bash
rsync -rtv --modify-window=1 --no-perms --no-owner --no-group src/ /media/usb/
```

### 8.9 並行傳輸（rsync 本身單執行緒）

```bash
ls /data | xargs -P4 -I{} rsync -a /data/{} user@host:/backup/data/
```

### 8.10 crontab 與鎖（避免重複執行）

```bash
30 2 * * * flock -n /tmp/rsync_backup.lock rsync -a --delete /data/ /backup/data/ >> /var/log/rsync_backup.log 2>&1
```

## 9. 常見問題

- **傳輸很慢**：小檔案多時瓶頸在 metadata；試 `-W`（高速網路）、避免 `-z`（已壓縮檔案無效）、改用 `--zc=zstd`、用 `xargs -P` 並行。
- **每次都重傳全部**：沒用 `-t`（或 `-a`），或雙方檔案系統時間精度不同，加 `--modify-window=1`。
- **權限被改掉**：目的端不是 Linux 檔案系統（FAT、NTFS、SMB），拿掉 `-p -o -g` 或用 `--fake-super`。
- **路徑含空白**：3.2.4+ 預設保護遠端參數；舊版需寫成 `'user@host:"/path/with space/"'`。
- **`--delete` 刪到不該刪的**：先 `-n`，並考慮 `--max-delete`、`--backup --backup-dir`。
- **exit 24**：來源檔案傳輸中被刪除，備份活躍目錄時屬正常。
- **錯用結尾斜線**：多了一層同名資料夾，或內容被平鋪，先 `-n -v` 看輸出。

## 10. 參考

- 官方網站：https://rsync.samba.org/
- `man rsync`、`man rsyncd.conf`、`man rrsync`
