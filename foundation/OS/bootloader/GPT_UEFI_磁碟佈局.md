---
title: GPT 與 UEFI 磁碟佈局（Disk Layout）
source: Reddit r/techIndia 貼文「Is this accurate to understand Disk Layout on Computer Systems?」，截圖，https://www.reddit.com/r/techIndia/comments/1xbgj5t/is_this_accurate_to_understand_disk_layout_on/
author:
published:
created: 2026-10-22
description: 以查核一張 AI 生成資訊圖的方式，整理 GPT 磁碟前 34 個 sector 的結構、備份 GPT、Protective MBR 與 ESP 的關係及常見誤解。
categorization: foundation/OS/bootloader
tags:
  - GPT
  - UEFI
  - MBR
  - ESP
  - 磁碟佈局
  - 開機流程
  - bootloader
---

# GPT 與 UEFI 磁碟佈局

![[GPT_UEFI_磁碟佈局_原圖.png]]

> [!note] 筆記來源
> 原圖為 AI 生成的資訊圖，整體準確度約 85%。本筆記以「查核並補正」為主，不是原圖的複製。
> 相關背景：[[OS作業系統]]、[[buildRoot_study_-_建立自己的作業系統]]

## 1. 大局：GPT 磁碟佈局

```
LBA 0      Protective MBR        (512 bytes)
LBA 1      GPT Header            (實際使用約 92 bytes)
LBA 2~33   Partition Entry Array (16 KiB = 32 sectors)
LBA 34~    第一個可用 LBA（尾端 LBA 前為最後可用區）
LBA 2048~  第一個分割區（1 MiB 對齊，常見）
...        各分割區
LBA -33~-2 Backup Partition Entry Array
LBA -1     Backup GPT Header
```

- 第一個可用 LBA 通常是 34，但實務上分割區常對齊到 LBA 2048（1 MiB），以配合 SSD / 4K 實體扇區的效能。對齊概念可參考 [[C&CPP記憶體對齊]]。
- **原圖漏掉的關鍵**：磁碟**尾端**還有一份備份（Backup Entry Array + Backup Header），主表損毀時可用來復原。

## 2. 前 34 個 sector 的內容

| LBA | 大小 | 內容 |
|---|---|---|
| 0 | 512 B | Protective MBR：假的分割表，類型 `0xEE`，結尾簽章 `0x55AA`，防止舊工具誤判為空碟 |
| 1 | 512 B | GPT Header：僅用約 92 bytes，其餘保留為 0 |
| 2–33 | 16 KiB | Partition Entry Array（預設 128 筆 × 128 bytes） |

### GPT Header 主要欄位
- Signature：`"EFI PART"`
- Revision、Header Size（通常 92）
- Header CRC32、Entry Array CRC32
- My LBA（自己的位置）、Alternate LBA（備份的位置）
- First Usable LBA、Last Usable LBA
- Disk GUID
- Partition Entry LBA、Number of Entries、Size of Entry

### Partition Entry（每筆 128 bytes）
- Partition Type GUID（16 B）：例如 ESP、Linux filesystem
- Unique Partition GUID（16 B）
- Starting LBA（8 B）、Ending LBA（8 B）
- Attributes（8 B）
- Partition Name（72 B，UTF-16LE，最多 36 字元）

## 3. 數學：16 KiB 怎麼來

- 1 筆 entry = 128 bytes，預設 128 筆 → 128 × 128 = 16,384 bytes = 16 KiB
- 16,384 / 512 = 32 sectors → 佔 LBA 2～33
- 每個 sector 放 512 / 128 = 4 筆 entry

> [!warning] 常見誤解
> 「128 筆」是**預設值**，不是規格上限。規格只規定 entry array 至少 16,384 bytes，實際筆數與每筆大小寫在 GPT Header 中。

> [!bug] 原圖「Zoom In」右側示意圖有誤
> 圖中把 Sector 2 畫成「Partition entry 1（128 bytes）＋ 未使用空間（384 bytes）」，Sector 33 畫成「Partition entry 128」，看起來像**一個 sector 只放一筆 entry**。
> 這與圖中自己的算術矛盾：若一個 sector 一筆，128 筆就需要 128 個 sector，而不是 32 個。
> 正確做法是 entry **緊密排列**：每個 sector 放 4 筆，Sector 2 放 entry 1～4，Sector 33 放 entry 125～128。

> [!tip] 4Kn 磁碟
> 若磁碟扇區是 4096 bytes（4Kn），LBA 1 仍是 header，但 entry array 的 16 KiB 只佔 4 個 sector（LBA 2～5），原圖所有「以 512 bytes 為基準」的數字都要重算。

## 4. MBR 還存在嗎？

| | 舊式 BIOS + MBR | 現代 UEFI + GPT |
|---|---|---|
| LBA 0 | MBR（開機碼 + 4 筆分割表 + 簽章） | Protective MBR（僅作保護） |
| 開機方式 | BIOS 執行 MBR 開機碼 | 韌體讀 NVRAM 開機項目，載入 ESP 內的 `.efi` |
| 限制 | 最多 4 個主分割區；32 位元 LBA，約 2 TiB 上限 | 64 位元 LBA，容量上限極大 |

> [!warning] 過度簡化的地方
> 「BIOS = MBR、UEFI = GPT」並非絕對。**BIOS + GPT**（需要 BIOS Boot Partition）與 **UEFI + MBR** 都能運作，只是較少見。

## 5. 分割區範例（示意）

| 分割區 | 掛載點 | 大小（示例） | 原圖起始 LBA | 驗算起始 LBA |
|---|---|---|---|---|
| EFI System Partition (ESP) | `/boot/efi` | 100 MiB | 2048 | 2048 ✓ |
| Linux root | `/` | 200 GiB | 206848 | 2048 + 204,800 = 206,848 ✓ |
| Swap | swap | 16 GiB | 4194304 | 206,848 + 419,430,400 = **419,637,248** ✗ |

驗算依據（每 sector 512 bytes）：
- 100 MiB = 100 × 1024 × 1024 / 512 = 204,800 sectors
- 200 GiB = 200 × 1024³ / 512 = 419,430,400 sectors

> [!bug] 原圖 Swap 起始 LBA 錯誤
> 4194304 × 512 bytes = 2 GiB，位置落在 Linux root（200 GiB）**內部**，不可能是 Swap 的起點。圖上雖標示「typical」，但與前兩列的數字並不一致。
> ESP 建議大小現在常見為 260～550 MiB，100 MiB 是 Windows 的舊預設。

## 6. UEFI 開機流程補充

1. 韌體初始化後，依 **NVRAM 的開機項目**（Boot####、BootOrder）決定開機裝置。
2. 找到對應磁碟上的 ESP（FAT32），載入其中的 `.efi` 程式（如 GRUB、Windows Boot Manager）。
3. 開機載入器再載入作業系統核心。

> 原圖只畫「UEFI 從 ESP 開機」，沒有畫出 NVRAM 這個決定性機制。

## 7. 原圖缺漏與評價

| 項目 | 狀態 |
|---|---|
| 磁碟尾端 Backup GPT | 缺漏（重要） |
| 128 筆為預設而非固定 | 過度簡化 |
| BIOS/MBR 與 UEFI/GPT 可交叉搭配 | 過度簡化 |
| Partition Entry 欄位內容（GUID、起訖 LBA、屬性、名稱） | 缺漏 |
| CRC32 校驗 | 缺漏 |
| 4Kn 磁碟下數值改變 | 缺漏 |
| Sector 示意圖畫成一個 sector 一筆 entry | **錯誤**，應為每 sector 4 筆 |
| Swap 起始 LBA 4194304 | **錯誤**，驗算應為 419,637,248 |
| 排版文字過多、字體過小 | 可讀性差 |

## 8. 程式驗證：GPT Header 結構（C，不使用標準函式庫）

用途：把讀到的 LBA 1 原始 512 bytes 直接對應成結構，檢查簽章與欄位。
邏輯：GPT 欄位皆為 little-endian，且排列緊密，故用 `packed` 避免編譯器補齊（padding）。

```c
/* 自行定義固定寬度型別，避免依賴 <stdint.h> */
typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;

#pragma pack(push, 1)
typedef struct {
    u8  signature[8];        /* "EFI PART" */
    u32 revision;            /* 0x00010000 */
    u32 header_size;         /* 通常為 92 */
    u32 header_crc32;        /* 計算時需先將此欄位視為 0 */
    u32 reserved;            /* 必須為 0 */
    u64 my_lba;              /* 此 header 自己的 LBA（主表為 1） */
    u64 alternate_lba;       /* 備份 header 的 LBA（磁碟最後一個 LBA） */
    u64 first_usable_lba;    /* 通常為 34 */
    u64 last_usable_lba;
    u8  disk_guid[16];
    u64 partition_entry_lba; /* 主表通常為 2 */
    u32 num_partition_entries;     /* 預設 128 */
    u32 size_of_partition_entry;   /* 預設 128 */
    u32 partition_entry_array_crc32;
} gpt_header_t;                    /* 共 92 bytes */
#pragma pack(pop)

/* 檢查簽章：成功回傳 1，失敗回傳 0 */
int gpt_check_signature(const gpt_header_t *h)
{
    const char sig[8] = {'E','F','I',' ','P','A','R','T'};
    for (int i = 0; i < 8; ++i) {
        if (h->signature[i] != (u8)sig[i])
            return 0;
    }
    return 1;
}
```

## 9. 重點整理

- GPT 是現代分割方案；LBA 0 保留 Protective MBR 僅為相容。
- 前 34 個 sector：MBR(1) + Header(1) + Entry Array(32)，**尾端另有備份**。
- 128 筆 entry 為預設值，非上限；扇區大小改變數值就跟著變。
- UEFI 靠 NVRAM 開機項目找到 ESP 內的 `.efi`。
- 查核 AI 生成圖時，記得把圖上的數字自己重算一遍；本圖就有兩處內部不一致。
- 引用此類 AI 圖前，請對照 UEFI 規格的 GUID Partition Table 章節。

## 延伸連結
- [[Embedded空間偵查指令包]]（查看磁碟與分割區的指令）
- [[kernel_backup_revert]]
- [[mtk_recovery]]
- [[UEFI]]、[[LBA]]（尚未建立，可日後新增）
