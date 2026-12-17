---
title: Page Fault（頁錯誤）
source: 
author: 
published: 
created: 2026-11-05
description: 濃縮說明 Page Fault 的觸發條件、處理流程、三種類型、Linux 觀察方式，以及與 CUDA Unified Memory 頁面遷移的關係。
categorization: foundation/OS/Linux_virtual_address
tags:
  - PageFault
  - 虛擬記憶體
  - DemandPaging
  - UnifiedMemory
  - Linux
---

# Page Fault（頁錯誤）

> 深入內容見 [[page_fault_原理詳解]]（MMU／TLB／核心流程）與 [[page_fault_進階與perf實測]]（COW、MAP_POPULATE、大頁、perf 實測）。位址空間背景見 [[Linux行程虛擬位址空間佈局]]。

## 1. 一句話
CPU 存取的虛擬頁**不在頁表中、不在實體記憶體，或權限不符**時觸發的例外；OS 藉此載入頁面（或報錯），再讓程式繼續執行。**它不一定是錯誤，是 demand paging 的正常機制。**

## 2. 處理流程
```text
程式存取虛擬位址 → MMU 查頁表 → 發現頁不存在或權限不符
        ↓
   觸發 Page Fault 例外 → OS 的 handler 接手
        ↓
1. 判斷原因（頁在磁碟？權限錯誤？非法存取？）
2. 若合法：配頁 / 從 swap 或檔案載入到 RAM
3. 更新頁表
4. 重新執行出錯的指令
```

## 3. 類型
| 類型 | 說明 | 結果 |
|---|---|---|
| Minor | 頁已在 RAM，只是尚未映射進該行程頁表（共享頁、首次碰觸的匿名頁） | 常見、快 |
| Major | 頁不在 RAM，需從磁碟（swap／檔案）載入 | 慢，毫秒級 |
| Invalid | 存取不存在或無權限的位址 | `SIGSEGV`／Access violation |

## 4. 範例：延遲配置（lazy allocation）
```cpp
#include <cstdlib>

int main() {
    // 4 MiB：malloc 只配置虛擬位址空間，尚未分配實體 RAM
    // （超過約 128 KB 時 glibc 會用 mmap 建立匿名映射）
    int *arr = (int *)malloc(1024 * 1024 * sizeof(int));

    arr[0] = 42;   // 第一次寫入該頁 → page fault（Minor）→ OS 配頁並更新頁表
    return 0;      // 只碰了一頁，所以約只產生 1 次對應的 fault
}
```

## 5. Linux 觀察方式
```bash
# /proc/<pid>/stat：第 10 欄 minflt、第 12 欄 majflt
# （若程式名稱含空白，欄位會位移，建議改用 ps 或 time）
awk '{print "minor:", $10, "major:", $12}' /proc/<pid>/stat

ps -o min_flt,maj_flt -p <pid>
/usr/bin/time -v ./your_program
```
`time -v` 輸出重點：
```text
Minor (reclaiming a frame) page faults: 123
Major (requiring I/O) page faults: 2
```

## 6. 與 CUDA Unified Memory 的關係
`cudaMallocManaged` 靠 **page fault 驅動的頁面遷移** 維持 CPU／GPU 記憶體一致性：

1. GPU 存取目前只在 host 端的頁 → 觸發 **GPU page fault**。
2. driver 把該頁遷移（migrate）到 GPU 記憶體。
3. 更新頁表，之後該頁歸 GPU 端使用。

這就是 [[lazy_memory_migration]] 的底層實作之一；細節見 [[Unified_Memory_by_cuda]]、[[unified-memory-vs-manual]]、[[NUMA]]。

## 7. 延伸關鍵詞
Demand paging、Page table 與 TLB、Copy-on-Write、NUMA page migration、CUDA Unified Memory fault handling。

## 8. 整理時的修正
- 原文只說「頁不在實體記憶體」，已補上**權限不符**也會觸發。
- 範例補上 `#include <cstdlib>`，並註明配置大小實為 4 MiB。
- `time -v` 的欄位名稱應為 `Minor (reclaiming a frame)`，原文寫成 `reclaim`。
