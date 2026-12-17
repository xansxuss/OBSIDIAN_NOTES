---
title: Linux 行程虛擬位址空間佈局
source: 
author: 
published: 
created: 2026-11-05
description: 濃縮整理 Linux 行程虛擬位址空間的典型分段（text、data、bss、heap、mmap、stack、kernel）、權限、成長方向與 malloc／mmap 的互動。
categorization: foundation/OS/Linux_virtual_address
tags:
  - 虛擬位址空間
  - 記憶體佈局
  - Linux
  - mmap
  - malloc
  - ELF
---

# Linux 行程虛擬位址空間佈局

> 相關：[[page_fault]]、[[page_fault_原理詳解]]、[[CSAPP]]、[[C_memory]]、[[memory_pool]]、[[GDB教學]]。

## 1. 虛擬位址空間
- OS 為每個行程建立的位址抽象，讓行程以為自己擁有獨立、連續的記憶體；這是記憶體保護、分頁與位址轉換的基礎。
- 大小由 CPU 位元寬度決定，但**使用者行程拿不到全部**：核心與保留區會佔用一部分。

| 平台 | 理論範圍 | 實務 |
|---|---|---|
| 32 位元 | 0 ～ 2^32−1（約 4 GB） | 常見切成使用者約 3 GB、核心約 1 GB |
| 64 位元 | 0 ～ 2^64−1 | x86-64 目前實作 48 位元位址，使用者空間約 128 TiB |

- 存取未被允許的位址 → 例外（Linux 為 segmentation fault，Windows 為存取違規）。

## 2. Section 與 Segment
- **Section（節）**：連結時的概念，如 `.text`、`.data`、`.bss`、`.rodata`。
- **Segment（段）**：載入時的概念，OS 以 segment 為單位做映射。
- OS 會把**權限相同**的 section 合併成一個 segment，減少頁對齊造成的浪費。

## 3. 典型分區（低位址 → 高位址）
| 區段 | 內容 | 分配方式 | 成長方向 | 權限 |
|---|---|---|---|---|
| Text | 機器碼、字串常數 | 靜態 | － | r-x（唯讀可執行） |
| Data | 已初始化的全域與 static 變數 | 靜態 | － | rw- |
| BSS | 未初始化或為 0 的全域與 static 變數，載入時由核心清 0 | 靜態 | － | rw- |
| Heap | `malloc`／`new` 的動態記憶體 | 動態 | 向高位址 | rw- |
| 映射段（mmap） | 共享函式庫、檔案映射、匿名映射 | 動態 | 現代預設向低位址（見第 7 節） | 依映射屬性 |
| Stack | 區域變數、參數、返回位址 | 系統管理 | 向低位址 | rw- |
| Kernel | 核心與驅動，使用者不可直接存取 | 混合 | － | 僅核心態 |

- 權限三大類：**可讀＋可執行**（`.text`）、**可讀＋可寫**（`.data`、`.bss`）、**唯讀**（`.rodata`）。
- Stack 大小受限制，可用 `ulimit -s` 或 `setrlimit` 調整，常見預設約 8 MB。
- 進入系統呼叫或中斷時，行程切到核心態，使用核心堆疊。

## 4. malloc 與 mmap 的互動
- `mmap()` 可把檔案或匿名記憶體映射進位址空間，常用於載入共享庫與高速 I/O。
- glibc 的 `malloc()` 分配大塊（超過 `M_MMAP_THRESHOLD`，預設約 128 KB）時，改用匿名 `mmap` 而非擴展 heap：
  - 好處：降低碎片，大型分配易管理。
  - 影響：`free` 時以 `munmap` 立即歸還給系統；heap 上的小塊則通常不會立刻還給 OS。
- 兩者配置後都是**延遲配置**，第一次碰觸才分配實體頁，見 [[page_fault]]。

## 5. 範例：變數落在哪裡
```cpp
#include <cstdlib>
#include <cstring>

int a = 0;            // Data 或 BSS：全域變數；初值 0 的通常放 BSS（取決於編譯器）
char *p1;             // BSS：未初始化，預設為 nullptr

int main() {
    int b = 0;                    // Stack：區域變數
    char *p2 = (char *)"123456";  // 字串常數在 .rodata，p2 本身在 Stack
    static int c = 0;             // BSS（static 且為 0）
    const int d = 0;              // 多半在 Stack（編譯器可能最佳化掉）
    static const int e = 0;       // .rodata 或 BSS，依編譯器而定

    p1 = (char *)malloc(10);      // Heap（小塊）；若很大則是 mmap
    strcpy(p1, "123456");         // "123456" 在 .rodata，可能與上面的常數合併
    free(p1);
    return 0;
}
```
- 編譯器與連結器可能合併相同常數、做最佳化，實際位置以 `readelf -S`、`nm`、`/proc/<pid>/maps` 為準。

## 6. 實務重點
- 佈局與大小會隨系統、編譯選項、連結器與執行期行為而異（例如 ASLR 會隨機化 stack、heap、mmap 的基底）。
- 除錯 segfault 時，先對照 `/proc/<pid>/maps` 判斷出錯位址屬於哪一區，能快速分辨：堆疊或堆溢位、非法 mmap 存取、NULL 解參考。

## 7. 與原文差異（整理時的修正）
- 原表把映射段標成「向高位址」。現代 Linux 預設為 **top-down** 配置，mmap 區從 stack 下方往低位址成長；舊式佈局才是 bottom-up，已在表中改為「見備註」。
- 原表把 Data／BSS 標成「向高位址」成長，但它們大小在連結時就固定，不會成長，已改為「－」。
- 原表把虛函式表放在 Text；實務上多在 `.rodata`（同屬唯讀 segment），不影響權限結論。
- 範例補上 `<cstdlib>`；`int a = 0` 因初值為 0，常被放進 BSS 而非 Data。
- 補上 x86-64 實際使用 48 位元位址的資訊。

## 8. 參考資料
- 《深入理解電腦系統》：1.7.3 虛擬記憶體、9.7.2 Linux 虛擬記憶體系統
- 俞甲子、石凡等，《程式設計師的自我修養：連結、裝載與庫》（進程虛存空間分佈）
- https://blog.csdn.net/zhangskd/article/details/6956638（核心空間與使用者空間）
- https://blog.csdn.net/love_gaohz/article/details/41310597（程式記憶體區域分配）
- https://blog.csdn.net/quanzhongzhao/article/details/45575611（進程記憶體分佈）
- https://www.cnblogs.com/huxiao-tee/p/4660352.html（mmap 分析）
