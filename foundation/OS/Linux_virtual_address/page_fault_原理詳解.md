---
title: Page Fault 原理詳解
source: 
author: 
published: 
created: 2026-11-05
description: 完整說明 Page Fault 的成因、MMU／TLB／頁表關係、核心處理流程、Minor／Major 分類、效能影響與觀察工具，並附可執行的 C／Python 範例。
categorization: foundation/OS/Linux_virtual_address
tags:
  - PageFault
  - 虛擬記憶體
  - 頁表
  - TLB
  - Linux核心
  - DemandPaging
  - 作業系統
---

# Page Fault 原理詳解

> 延伸閱讀：[[page_fault_進階與perf實測]]（COW、MAP_POPULATE、大頁與 perf 實測）、[[page_fault]]、[[Linux行程虛擬位址空間佈局]]、[[lazy_memory_migration]]、[[OS作業系統]]、[[CSAPP]]。

## 1. 先備知識

### 1.1 虛擬記憶體與頁表
- 每個行程看到的是**虛擬位址**，由 CPU 內的 **MMU** 查**頁表（Page Table）** 轉成實體位址。
- 記憶體以固定大小的**頁（Page）** 管理：x86-64 預設 4 KiB，另有 2 MiB、1 GiB 大頁（Huge Page）。

### 1.2 TLB
- 頁表查詢很慢，所以 CPU 用 **TLB** 快取最近的「虛擬頁 → 實體頁」對應。
- 順序：**查 TLB → 沒命中則 Page Walk 查頁表 → 頁表項目無效或權限不符 → Page Fault**。

### 1.3 頁表項目（PTE）重要欄位
| 欄位 | 用途 |
|---|---|
| Present (P) | 這一頁目前是否在實體記憶體 |
| Read/Write (R/W) | 是否允許寫入 |
| User/Supervisor (U/S) | 使用者模式能否存取 |
| NX | 是否禁止執行 |
| Accessed / Dirty | 是否被讀過／寫過，供頁面置換演算法使用 |

## 2. Page Fault 是什麼
- CPU 存取虛擬位址時，若 **PTE 無效（P=0）或權限不符**，MMU 觸發例外（x86 為 #PF，向量 14），CPU 暫停當前指令並跳到核心的 handler。
- CPU 同時記錄：
  - **CR2 暫存器**：造成錯誤的虛擬位址。
  - **Error Code**：讀或寫、使用者或核心模式、缺頁或權限違規。
- **Page Fault 不一定是錯誤**，它是 OS 實現虛擬記憶體的核心機制，絕大多數都會被正常處理。

## 3. 核心處理流程
1. 從 CR2 取得故障位址，檢查是否落在行程的合法區域（Linux 稱 **VMA**）。
2. **不在任何 VMA** → 非法存取，送 `SIGSEGV`。
3. **在 VMA 但權限不符**（例如寫入唯讀頁）→ 若不是 COW 情境，同樣送 `SIGSEGV`。
4. **合法**則依情況處理：
   - 匿名頁首次存取：配一個清零的實體頁並建立 PTE。
   - 檔案映射頁：先找 page cache，找不到才讀磁碟。
   - 被換出的頁：從 swap 讀回。
   - Copy-on-Write：複製新頁，PTE 改為可寫。
5. 更新頁表後**重新執行**出錯的那條指令，程式無感。

## 4. 分類與觸發情境

### 4.1 依處理成本
| 類型 | 說明 | 範例 |
|---|---|---|
| Minor（Soft） | 資料已在記憶體，只補頁表，無磁碟 I/O | 首次碰觸剛 `malloc` 的記憶體、COW、共享函式庫頁已在 page cache |
| Major（Hard） | 必須讀磁碟（swap 或檔案），延遲可達毫秒級 | 換入被換出的頁、首次讀取 mmap 檔案 |
| Invalid | 非法存取，行程被終止 | Null pointer、寫唯讀區 |

### 4.2 常見觸發情境
| 情境 | 說明 |
|---|---|
| Demand Paging | `mmap`／`malloc` 只保留位址空間，首次碰觸才配實體頁 |
| Copy-on-Write | `fork()` 後父子共用唯讀頁，誰先寫誰觸發複製 |
| Swap-in | 記憶體吃緊時頁被換出，再用到時換回 |
| 檔案 mmap | 第一次讀取映射區才載入檔案內容 |
| Stack 成長 | 堆疊往下長超過目前已配置範圍 |
| Null Pointer | 存取位址 0 附近，沒有 VMA，必定 Invalid |

## 5. 效能影響
- Minor fault：約數百 ns 到數 µs（進核心、改頁表、清零頁面）。
- Major fault：約數 ms 級（SSD 約 0.1 ms 以上，HDD 更久）。
- **Thrashing**：實體記憶體不足，系統一直換入換出，大量時間花在處理 fault。
- 優化方向：pre-fault、`MAP_POPULATE`、`mlock`、大頁、改善存取局部性。在即時系統與影像／硬體解碼 pipeline 中，常用來避免首幀延遲抖動（細節見 [[page_fault_進階與perf實測]]）。

## 6. 程式範例

### 6.1 C：不使用標準函式庫觀察 minor fault（Linux x86-64）

**功能分類：**
1. **系統呼叫封裝**（`sys_call6`）：用 `syscall` 指令直接呼叫核心。x86-64 慣例為編號放 rax、參數依序放 rdi／rsi／rdx／r10／r8／r9、回傳值在 rax；`syscall` 會破壞 rcx 與 r11，所以列入 clobber。
2. **輸出工具**（`print_str`、`print_u64`）：手刻字串長度與整數轉字串，取代 `strlen` 與 `printf`。
3. **取得 fault 次數**（`get_minflt`）：呼叫 `getrusage`，讀取 `ru_minflt`。結構體自行宣告，並預留尾端空間避免核心寫越界。
4. **主流程與入口**（`main_logic`、`_start`）：`mmap` 後第一輪逐頁寫入（每頁一次 fault），第二輪再寫（PTE 已建立，不應再 fault）。沒有 libc 就沒有 crt0，入口必須自己寫，且結尾要呼叫 `exit`，不能 return。

```c
// pf_demo.c
// 編譯: gcc -O1 -nostdlib -static -fno-stack-protector -fno-builtin pf_demo.c -o pf_demo
// 僅適用 Linux x86-64

typedef unsigned long u64;

/* ===== 1. 系統呼叫封裝 ===== */

// x86-64 Linux 的 syscall 慣例：
// 編號放 rax；參數依序放 rdi, rsi, rdx, r10, r8, r9；回傳值在 rax。
// syscall 指令會破壞 rcx 與 r11，所以要列在 clobber 清單。
static long sys_call6(long n, long a1, long a2, long a3,
                      long a4, long a5, long a6)
{
    long ret;
    register long r10 __asm__("r10") = a4;
    register long r8  __asm__("r8")  = a5;
    register long r9  __asm__("r9")  = a6;
    __asm__ volatile("syscall"
                     : "=a"(ret)
                     : "a"(n), "D"(a1), "S"(a2), "d"(a3),
                       "r"(r10), "r"(r8), "r"(r9)
                     : "rcx", "r11", "memory");
    return ret;
}

#define SYS_WRITE     1
#define SYS_MMAP      9
#define SYS_GETRUSAGE 98
#define SYS_EXIT      60

/* ===== 2. 輸出工具 ===== */

static void print_str(const char *s)
{
    u64 n = 0;
    while (s[n]) n++;                       // 自己算字串長度（取代 strlen）
    sys_call6(SYS_WRITE, 1, (long)s, (long)n, 0, 0, 0);  // fd=1 為 stdout
}

static void print_u64(u64 v)
{
    char buf[21];                           // u64 最多 20 位數 + 結尾 '\0'
    int i = 20;
    buf[i] = 0;
    if (v == 0) buf[--i] = '0';
    while (v) {                             // 由個位數往前填
        buf[--i] = (char)('0' + v % 10);
        v /= 10;
    }
    print_str(buf + i);
}

/* ===== 3. 取得 minor fault 次數 ===== */

// 對應核心的 struct rusage，前兩個 timeval 各 16 bytes（共 4 個 long）
struct my_rusage {
    long tv_pad[4];
    long ru_maxrss, ru_ixrss, ru_idrss, ru_isrss;
    long ru_minflt;                         // minor fault 次數
    long ru_majflt;                         // major fault 次數
    long rest[8];                           // 其餘欄位，預留空間避免核心寫越界
};

static u64 get_minflt(void)
{
    struct my_rusage ru;
    sys_call6(SYS_GETRUSAGE, 0 /*RUSAGE_SELF*/, (long)&ru, 0, 0, 0, 0);
    return (u64)ru.ru_minflt;
}

/* ===== 4. 主流程 ===== */

#define PAGE_SIZE 4096UL
#define NPAGES    1000UL

static void main_logic(void)
{
    // mmap(NULL, len, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)
    // 這時只保留虛擬位址空間，還沒有任何實體頁
    volatile char *p = (volatile char *)sys_call6(
        SYS_MMAP, 0, NPAGES * PAGE_SIZE, 0x3, 0x22, -1, 0);

    u64 f0 = get_minflt();

    // 每頁寫入 1 byte：每一頁第一次碰觸都會觸發一次 minor fault
    for (u64 i = 0; i < NPAGES; i++)
        p[i * PAGE_SIZE] = 1;
    u64 f1 = get_minflt();

    // 第二輪：PTE 已建立，不應再產生 fault
    for (u64 i = 0; i < NPAGES; i++)
        p[i * PAGE_SIZE] = 2;
    u64 f2 = get_minflt();

    print_str("first touch  faults: "); print_u64(f1 - f0); print_str("\n");
    print_str("second touch faults: "); print_u64(f2 - f1); print_str("\n");
}

// 沒有 libc 就沒有 crt0，入口必須自己寫，且不能 return（要呼叫 exit）。
// force_align_arg_pointer：進入點的堆疊對齊不符合一般呼叫慣例，這裡強制修正。
__attribute__((force_align_arg_pointer))
void _start(void)
{
    main_logic();
    sys_call6(SYS_EXIT, 0, 0, 0, 0, 0, 0);
    for (;;) {}
}
```

編譯與預期輸出（已在 Linux x86-64 實測）：

```bash
gcc -O1 -nostdlib -static -fno-stack-protector -fno-builtin pf_demo.c -o pf_demo
./pf_demo
# first touch  faults: 1000
# second touch faults: 0
```

**注意：** 若 Transparent Huge Pages 設為 `always` 且映射區對齊 2 MiB，第一輪次數可能遠少於 1000（一次 fault 配一個大頁）。可用 `cat /sys/kernel/mm/transparent_hugepage/enabled` 確認。

### 6.2 Python：快速觀察
```python
import mmap, resource

PAGE = 4096
N = 1000
m = mmap.mmap(-1, PAGE * N)          # 匿名映射，尚未配置實體頁

f0 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
for i in range(N):
    m[i * PAGE] = 1                  # 逐頁首次寫入
f1 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
print("faults:", f1 - f0)            # 實測輸出 1000
```

## 7. 觀察與除錯工具
| 工具 | 用途 |
|---|---|
| `/usr/bin/time -v ./prog` | 看 Minor／Major page faults 總數 |
| `perf stat -e page-faults,minor-faults,major-faults ./prog` | 統計 fault 次數 |
| `perf trace -F all` | 逐筆追蹤 fault |
| `ps -o min_flt,maj_flt -p <pid>` | 查看執行中行程的 fault 累計 |
| `/proc/<pid>/stat`、`/proc/<pid>/smaps` | 各區域的駐留記憶體 |
| `valgrind`、`gdb` | 定位 segfault（`bt`、`info registers`），見 [[GDB教學]] |

## 8. 與 Segfault、Windows 藍屏的關係
- Linux **segfault** ＝ Invalid Page Fault 被核心轉成 `SIGSEGV`。
- Windows `PAGE_FAULT_IN_NONPAGED_AREA`：**核心模式**碰到不該換出的區域卻缺頁，常見原因為驅動程式 bug、記憶體壞軌、超頻不穩。

## 9. 語言補充
| 中文 | English | 日本語 |
|---|---|---|
| 缺頁中斷 | page fault | ページフォールト |
| 虛擬記憶體 | virtual memory | 仮想メモリ（かそうメモリ） |
| 頁表 | page table | ページテーブル |
| 分頁 | paging | ページング |
| 換出／換入 | swap out / swap in | スワップアウト／スワップイン |
| 寫入時複製 | copy-on-write | コピーオンライト |

- English：*"A minor page fault occurs when the page is already in memory but not yet mapped in the process's page table."*（"occurs when" 後面接完整子句。）
- 日本語：「ページフォールトは、仮想アドレスに対応する物理ページが存在しないときに発生します。」
