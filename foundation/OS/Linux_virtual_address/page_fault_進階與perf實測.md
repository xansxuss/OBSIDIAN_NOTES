---
title: Page Fault 進階：COW、MAP_POPULATE、大頁與 perf 實測
source: 
author: 
published: 
created: 2026-11-05
description: 整理 Page Fault 的原理、Copy-on-Write／MAP_POPULATE／大頁的行為差異，並以不依賴 libc 的 C 程式搭配 perf 實測 fault 次數與耗時。
categorization: foundation/OS/Linux_virtual_address
tags:
  - PageFault
  - 虛擬記憶體
  - Linux核心
  - CopyOnWrite
  - MAP_POPULATE
  - HugePage
  - perf
  - 效能分析
  - 零拷貝
  - 硬體解碼
---

# Page Fault 進階：COW、MAP_POPULATE、大頁與 perf 實測

> 原理見 [[page_fault_原理詳解]]；既有基礎筆記見 [[page_fault]]、[[Linux行程虛擬位址空間佈局]]、[[lazy_memory_migration]]；作業系統通論見 [[OS作業系統]]、[[CSAPP]]。本篇偏重「機制比較 + 實測」。

## 1. 基礎觀念

MMU／TLB／頁表、PTE 欄位、核心處理流程與 Minor／Major 分類，詳見 [[page_fault_原理詳解]]。本篇假設已具備這些背景，只補一個關鍵前提：

- **Fault 不等於錯誤**：多數是 OS 實現 demand paging、COW、swap 的正常機制，差別只在「處理成本」與「發生在哪個時間點」。

## 2. 三種機制的行為比較

### 2.1 Demand Paging（預設行為）
- `mmap`／`malloc` 只保留虛擬位址空間，**第一次碰觸**才配實體頁。
- 讀取尚未配置的匿名頁：先映射到**共用零頁**（唯讀）；之後若寫入，會**再發生第二次 fault**（升級成私有可寫頁）。直接先寫則只有一次。
- 缺點：fault 發生在「第一次使用」的時間點，延遲不可預期。

### 2.2 Copy-on-Write（COW）
- `fork()` 後父子共用實體頁，PTE 全部標成唯讀，頁面參考計數加一。
- 任一方寫入 → fault → 若參考計數大於 1，**配新頁、複製 4 KiB、改 PTE 為可寫**；若只剩自己持有，直接改成可寫（不複製）。
- 影響：
  - 大記憶體行程 `fork()` 本身要複製頁表，之後子行程每寫一頁就一次 fault 加複製，**延遲尖峰**。
  - 解碼 pipeline 若需啟動外部程式，優先用 `posix_spawn`／`vfork` 避免複製大型位址空間。

### 2.3 MAP_POPULATE／預先觸碰（pre-fault）
- `mmap(..., MAP_POPULATE)`：在 mmap 呼叫內就把整段頁面配好並建立 PTE，**把 fault 成本集中到初始化階段**。
- 已有映射可用 `madvise(MADV_POPULATE_READ／MADV_POPULATE_WRITE)`（Linux 5.14 起）。
- 另一招：初始化時自己逐頁寫一次（本篇實驗的 touch loop）。
- 搭配 `mlock`／`mlockall(MCL_CURRENT | MCL_FUTURE)` 可避免頁面被換出（需 `RLIMIT_MEMLOCK` 或 `CAP_IPC_LOCK`）。
- 代價：啟動時間變長、RSS 立即增加。

### 2.4 大頁（Huge Page）
| 項目 | THP（Transparent Huge Page） | HugeTLB（`MAP_HUGETLB`） |
|---|---|---|
| 使用方式 | `madvise(MADV_HUGEPAGE)` 或系統設為 always | 需預留 `vm.nr_hugepages`，mmap 時加旗標 |
| 保證性 | 盡力而為，可能因碎片退回 4 KiB | 預留好即保證 |
| 可否換出 | 可被拆分後換出 | 不可換出 |
| 觀察 | `/proc/PID/smaps` 的 `AnonHugePages` | `/proc/meminfo` 的 `HugePages_*` |

- 好處：**fault 次數減為 1/512**（2 MiB ÷ 4 KiB）；**TLB 涵蓋範圍變大**（例：1536 項 TLB，4 KiB 頁約涵蓋 6 MiB，2 MiB 頁約涵蓋 3 GiB；實際項數依 CPU 而異）。
- 代價：單次 fault 需清零 2 MiB（約數百 µs）；稀疏使用時浪費記憶體；compaction 可能造成延遲抖動。
- 檢查：`cat /sys/kernel/mm/transparent_hugepage/enabled`、`.../defrag`。

## 3. 實驗：觀察四種模式的 fault 次數與耗時

**環境（沙箱實測，非你的機器）**：Linux 6.18、x86-64 虛擬機（2 vCPU）、THP 設定為 `madvise`。**虛擬化環境的絕對耗時偏高，請看相對比例，並在自己的機器重跑。**

### 3.1 程式功能分類（pf_bench.c）
1. **系統呼叫封裝**：`sys6()` 以 `syscall` 指令直接呼叫核心，不依賴 libc。
2. **輸出工具**：`print_str`／`print_u64`／`print_kv`，手刻字串長度與整數轉字串。
3. **量測工具**：`get_minflt()` 透過 `getrusage` 取 minor fault；`now_ns()` 透過 `clock_gettime` 取單調時間。
4. **實驗主體**：`run()` 依模式做 mmap、碰觸、計時；`cow` 模式額外 `fork`，由子行程寫入並統計 COW fault。
5. **進入點**：沒有 crt0，用內嵌組合語言 `_start` 取得 `rsp`（argc／argv 位置），對齊堆疊後呼叫 `_start_c`。

### 3.2 程式碼

```c
// pf_bench.c
// 編譯: gcc -O1 -nostdlib -static -fno-stack-protector -fno-builtin pf_bench.c -o pf_bench
// 僅適用 Linux x86-64。用法: ./pf_bench <mode>
//   mode: demand | populate | thp | cow
typedef unsigned long u64;

/* ===== 1. 系統呼叫封裝 ===== */
static long sys6(long n, long a1, long a2, long a3, long a4, long a5, long a6)
{
    long ret;
    register long r10 __asm__("r10") = a4;
    register long r8  __asm__("r8")  = a5;
    register long r9  __asm__("r9")  = a6;
    __asm__ volatile("syscall" : "=a"(ret)
        : "a"(n), "D"(a1), "S"(a2), "d"(a3), "r"(r10), "r"(r8), "r"(r9)
        : "rcx", "r11", "memory");
    return ret;
}
#define SYS_WRITE 1
#define SYS_MMAP 9
#define SYS_MUNMAP 11
#define SYS_MADVISE 28
#define SYS_FORK 57
#define SYS_EXIT 60
#define SYS_WAIT4 61
#define SYS_GETRUSAGE 98
#define SYS_CLOCK_GETTIME 228

#define PROT_RW 0x3
#define MAP_PRIV_ANON 0x22
#define MAP_POPULATE 0x8000
#define MADV_HUGEPAGE 14

/* ===== 2. 輸出工具 ===== */
static void print_str(const char *s)
{
    u64 n = 0;
    while (s[n]) n++;
    sys6(SYS_WRITE, 1, (long)s, (long)n, 0, 0, 0);
}
static void print_u64(u64 v)
{
    char b[21]; int i = 20; b[i] = 0;
    if (!v) b[--i] = '0';
    while (v) { b[--i] = (char)('0' + v % 10); v /= 10; }
    print_str(b + i);
}
static void print_kv(const char *k, u64 v, const char *unit)
{
    print_str(k); print_u64(v); print_str(unit); print_str("\n");
}

/* ===== 3. 量測工具 ===== */
struct my_rusage { long pad[4]; long a, b, c, d; long minflt, majflt; long rest[8]; };
static u64 get_minflt(void)
{
    struct my_rusage ru;
    sys6(SYS_GETRUSAGE, 0, (long)&ru, 0, 0, 0, 0);
    return (u64)ru.minflt;
}
static u64 now_ns(void)
{
    long ts[2];
    sys6(SYS_CLOCK_GETTIME, 1 /*CLOCK_MONOTONIC*/, (long)ts, 0, 0, 0, 0);
    return (u64)ts[0] * 1000000000UL + (u64)ts[1];
}

/* ===== 4. 實驗 ===== */
#define PAGE   4096UL
#define SIZE   (64UL << 20)          // 64 MiB
#define NPAGES (SIZE / PAGE)
#define HPAGE  (2UL << 20)

// 每頁碰一個 byte，回傳耗時 ns
static u64 touch_all(volatile char *p, char val)
{
    u64 t0 = now_ns();
    for (u64 i = 0; i < NPAGES; i++) p[i * PAGE] = val;
    return now_ns() - t0;
}

static int streq(const char *a, const char *b)
{
    while (*a && *a == *b) { a++; b++; }
    return *a == *b;
}

static void run(const char *mode)
{
    volatile char *p;
    u64 f0, f1, t_map, t_touch;

    if (streq(mode, "demand") || streq(mode, "cow")) {
        u64 t0 = now_ns();
        p = (volatile char *)sys6(SYS_MMAP, 0, SIZE, PROT_RW, MAP_PRIV_ANON, -1, 0);
        t_map = now_ns() - t0;
        f0 = get_minflt();
        t_touch = touch_all(p, 1);
        f1 = get_minflt();
    } else if (streq(mode, "populate")) {
        f0 = get_minflt();
        u64 t0 = now_ns();
        // MAP_POPULATE：mmap 時就預先建立所有 PTE，fault 成本被搬到 mmap 內
        p = (volatile char *)sys6(SYS_MMAP, 0, SIZE, PROT_RW,
                                  MAP_PRIV_ANON | MAP_POPULATE, -1, 0);
        t_map = now_ns() - t0;
        u64 f_after_map = get_minflt();
        print_kv("faults during mmap(POPULATE): ", f_after_map - f0, "");
        f0 = f_after_map;
        t_touch = touch_all(p, 1);
        f1 = get_minflt();
    } else {  // thp
        // 多要 2 MiB，手動對齊到 2 MiB 邊界，THP 才有機會生效
        u64 raw = (u64)sys6(SYS_MMAP, 0, SIZE + HPAGE, PROT_RW, MAP_PRIV_ANON, -1, 0);
        u64 aligned = (raw + HPAGE - 1) & ~(HPAGE - 1);
        p = (volatile char *)aligned;
        sys6(SYS_MADVISE, (long)aligned, SIZE, MADV_HUGEPAGE, 0, 0, 0);
        t_map = 0;
        f0 = get_minflt();
        t_touch = touch_all(p, 1);
        f1 = get_minflt();
    }

    print_str("mode: "); print_str(mode); print_str("\n");
    print_kv("first touch faults: ", f1 - f0, "");
    print_kv("first touch time:   ", t_touch / 1000, " us");
    print_kv("mmap time:          ", t_map / 1000, " us");

    if (streq(mode, "cow")) {
        // 此時父行程已有 64 MiB 的私有頁。fork 後子行程每頁寫入一次，
        // 每一頁都會觸發 COW fault（配新頁、複製 4 KiB、改 PTE 為可寫）。
        long pid = sys6(SYS_FORK, 0, 0, 0, 0, 0, 0);
        if (pid == 0) {
            u64 c0 = get_minflt();
            u64 t = touch_all(p, 2);
            u64 c1 = get_minflt();
            print_kv("[child] COW faults: ", c1 - c0, "");
            print_kv("[child] COW time:   ", t / 1000, " us");
            sys6(SYS_EXIT, 0, 0, 0, 0, 0, 0);
        }
        int st; sys6(SYS_WAIT4, pid, (long)&st, 0, 0, 0, 0);
    }
}

__attribute__((force_align_arg_pointer))
void _start_c(long *sp)
{
    long argc = sp[0];
    const char *mode = argc > 1 ? (const char *)sp[2] : "demand";
    run(mode);
    sys6(SYS_EXIT, 0, 0, 0, 0, 0, 0);
    for (;;) {}
}

// 沒有 crt0，自己從進入點取 argc/argv：進入時 rsp 指向 argc
__asm__(".global _start\n_start:\n"
        "  mov %rsp, %rdi\n"
        "  and $-16, %rsp\n"
        "  call _start_c\n");
```

編譯與執行：

```bash
gcc -O1 -nostdlib -static -fno-stack-protector -fno-builtin pf_bench.c -o pf_bench
./pf_bench demand      # 預設 demand paging
./pf_bench populate    # MAP_POPULATE
./pf_bench thp         # madvise(MADV_HUGEPAGE)
./pf_bench cow         # fork 後子行程寫入
```

### 3.3 實測結果（64 MiB ＝ 16384 個 4 KiB 頁）

| 模式 | 首次碰觸 fault（getrusage） | 首次碰觸耗時 | mmap 耗時 | 備註 |
|---|---|---|---|---|
| demand | 16384 | 約 32～35 ms | 約 0 | 每頁一次 fault，約 2 µs／頁 |
| populate | 0（mmap 內 16384） | 約 0.27 ms | 約 13～15 ms | 成本搬進 mmap，總耗時約為 demand 的一半 |
| thp | 32 | 約 16～21 ms | 0 | 32 個 2 MiB 大頁，fault 少 512 倍，但每次要清零 2 MiB |
| cow（子行程） | 16385 | 約 39 ms | － | 比 demand 慢，多了複製 4 KiB |

**解讀：**
- **populate**：fault 並沒有消失，只是從「使用時」搬到「初始化時」，且批次處理省掉每頁進出例外的開銷，所以總耗時較低；真正價值是**執行期延遲可預期**。
- **thp**：次數降到 1/512，總耗時約減半而非 1/512，因為**頁面清零的記憶體頻寬成本不會變**。
- **cow**：每頁都有「fault ＋ 配頁 ＋ 複製」，本次量測約比 demand 多 10～20%（單次量測、有波動），且發生在子行程執行期。

## 4. perf 實測與輸出解讀

### 4.1 指令
```bash
perf stat -e page-faults,minor-faults,major-faults,dTLB-load-misses,task-clock ./pf_bench demand
```

### 4.2 輸出摘錄（沙箱實測）

| 模式 | page-faults | task-clock | sys 時間 | user 時間 |
|---|---|---|---|---|
| demand | 16387 | 32.16 ms | 33.5 ms | 0.2 ms |
| populate | **3** | 14.98 ms | 16.5 ms | 0.16 ms |
| thp | 35 | 15.88 ms | 16.0 ms | 0.17 ms |

`dTLB-load-misses` 在此虛擬機顯示 `<not supported>`（虛擬機通常不暴露硬體 PMU）；**在實體機上可用它驗證大頁降低 TLB miss**。

### 4.3 欄位怎麼讀
- `page-faults`：軟體事件，等於 `minor-faults ＋ major-faults`；`major-faults` 為 0 代表沒有磁碟 I/O。
- **sys 時間遠大於 user 時間**（demand：33 ms 對 0.2 ms）＝ 時間幾乎都花在核心處理 fault，不是程式運算。
- **為何 populate 的 perf 顯示 3，但 getrusage 顯示 16384？**
  - perf 的 `page-faults` 計的是**真正由 CPU 例外進入 fault handler 的次數**。
  - `MAP_POPULATE` 是核心內部直接把頁面「填進去」，不經過 CPU 例外，所以 perf 幾乎看不到。
  - `ru_minflt` 會把這類核心內部的 fault 處理也累加，所以數字是 16384。
  - 結論：**比較不同工具的 fault 數字前，要先確認它的計數定義**。
- `task-clock`：行程實際占用 CPU 的時間；`CPUs utilized` 接近 1 表示單執行緒滿載。

### 4.4 進一步的 perf 用法（以下未於沙箱實測，供在自己機器驗證）
```bash
# 逐筆記錄 fault 位址（-d 記錄資料位址），再看哪個位址／符號最常 fault
perf record -e page-faults -c 1 -d ./pf_bench demand
perf report --sort=sym,dso

# 即時追蹤 minor／major fault
perf trace -F all ./pf_bench demand

# 追蹤 x86 例外 tracepoint（需 root）
perf stat -e exceptions:page_fault_user ./pf_bench demand

# 實體機驗證大頁效果
perf stat -e dTLB-load-misses,dTLB-store-misses ./pf_bench thp
```
輔助檢查：`/usr/bin/time -v`、`ps -o min_flt,maj_flt -p <pid>`、`/proc/<pid>/smaps`（`AnonHugePages`、`Rss`）。

## 5. 對硬體解碼 pipeline 的影響（推論整理，未在你的專案實測）

| 場景 | 風險 | 對策 |
|---|---|---|
| 首幀延遲 | frame buffer／packet queue 第一次使用才 fault，首幀抖動 | 初始化時 pre-fault（`MAP_POPULATE` 或 touch loop），見 [[memory_pool]] |
| 長時間運行 | 頁面被換出，偶發 major fault | `mlock`／`mlockall`，並確認 `RLIMIT_MEMLOCK` |
| 大型 buffer pool | TLB miss 增加 | 以 THP／HugeTLB 配置大塊 pool |
| 啟動外部程序 | 大記憶體 `fork()` 觸發 COW 尖峰 | `posix_spawn`／`vfork` |
| CUDA 主機端 | 一般 pageable 記憶體首次傳輸才 fault | 用 pinned memory（`cudaHostAlloc`），配置時即固定頁面，見 [[Understanding_Memory_Management_on_Hardware-Coherent_Platforms]] |
| Unified Memory | CPU／GPU 各自 fault 並搬移頁面 | 用 prefetch 搭配預先配置，見 [[Unified_Memory_by_cuda]]、[[unified-memory-vs-manual]] |
| dma-buf／NVMM／MPP buffer | CPU 首次 mmap 後存取才建 PTE；CPU 碰觸還有 cache 同步成本 | 零拷貝路徑盡量不讓 CPU 碰觸，見 [[dma-heap]]、[[x86_NVIDIA_dGPU_硬體解編碼研究筆記]] |

## 6. 基礎範例：不用標準函式庫觀察 minor fault（pf_demo.c）

**功能分類：**
1. **系統呼叫封裝** `sys_call6`：x86-64 Linux 慣例為編號放 `rax`，參數依序放 `rdi, rsi, rdx, r10, r8, r9`，回傳值在 `rax`；`syscall` 指令會破壞 `rcx`、`r11`，所以列入 clobber。
2. **輸出工具** `print_str`、`print_u64`：自己算字串長度（取代 `strlen`），整數由個位數往前填成字串。
3. **取得 fault 次數** `get_minflt`：呼叫 `getrusage`，讀 `ru_minflt`。
4. **主流程** `main_logic` 與入口 `_start`：沒有 libc 就沒有 crt0，入口必須自己寫且不能 return，要呼叫 exit。

```c
// 編譯: gcc -O1 -nostdlib -static -fno-stack-protector -fno-builtin pf_demo.c -o pf_demo
typedef unsigned long u64;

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

#define SYS_WRITE 1
#define SYS_MMAP 9
#define SYS_GETRUSAGE 98
#define SYS_EXIT 60

static void print_str(const char *s)
{
    u64 n = 0;
    while (s[n]) n++;
    sys_call6(SYS_WRITE, 1, (long)s, (long)n, 0, 0, 0);
}

static void print_u64(u64 v)
{
    char buf[21];
    int i = 20;
    buf[i] = 0;
    if (v == 0) buf[--i] = '0';
    while (v) { buf[--i] = (char)('0' + v % 10); v /= 10; }
    print_str(buf + i);
}

struct my_rusage {
    long tv_pad[4];
    long ru_maxrss, ru_ixrss, ru_idrss, ru_isrss;
    long ru_minflt, ru_majflt;
    long rest[8];
};

static u64 get_minflt(void)
{
    struct my_rusage ru;
    sys_call6(SYS_GETRUSAGE, 0, (long)&ru, 0, 0, 0, 0);
    return (u64)ru.ru_minflt;
}

#define PAGE_SIZE 4096UL
#define NPAGES 1000UL

static void main_logic(void)
{
    // 只保留虛擬位址空間，尚無實體頁
    volatile char *p = (volatile char *)sys_call6(
        SYS_MMAP, 0, NPAGES * PAGE_SIZE, 0x3, 0x22, -1, 0);
    u64 f0 = get_minflt();
    for (u64 i = 0; i < NPAGES; i++) p[i * PAGE_SIZE] = 1;  // 每頁首次碰觸都 fault
    u64 f1 = get_minflt();
    for (u64 i = 0; i < NPAGES; i++) p[i * PAGE_SIZE] = 2;  // PTE 已建立，不再 fault
    u64 f2 = get_minflt();
    print_str("first touch  faults: "); print_u64(f1 - f0); print_str("\n");
    print_str("second touch faults: "); print_u64(f2 - f1); print_str("\n");
}

__attribute__((force_align_arg_pointer))
void _start(void)
{
    main_logic();
    sys_call6(SYS_EXIT, 0, 0, 0, 0, 0, 0);
    for (;;) {}
}
```

預期輸出：第一輪約 1000 次、第二輪 0 次。若 THP 為 `always` 且區域對齊 2 MiB，第一輪可能遠少於 1000；可用 `cat /sys/kernel/mm/transparent_hugepage/enabled` 確認。

Python 快速版：

```python
import mmap, resource
PAGE, N = 4096, 1000
m = mmap.mmap(-1, PAGE * N)          # 匿名映射，尚未配置實體頁
f0 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
for i in range(N):
    m[i * PAGE] = 1                  # 逐頁首次寫入
f1 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
print("faults:", f1 - f0)
```

### 6.1 觀察與除錯工具
- `/usr/bin/time -v ./prog`：看 Minor／Major page faults 總數
- `perf stat -e page-faults,minor-faults,major-faults ./prog`
- `perf trace -F all`：逐筆追蹤 fault
- `ps -o min_flt,maj_flt -p <pid>`
- `/proc/<pid>/stat`、`/proc/<pid>/smaps`：各區域駐留記憶體
- `valgrind`、`gdb`：定位 segfault（`bt`、`info registers`）

## 7. 與 segfault、藍屏的關係
- Linux **segfault** ＝ Invalid Page Fault 被核心轉成 `SIGSEGV`；除錯可用 [[GDB教學]]（`bt`、`info registers`）。
- Windows `PAGE_FAULT_IN_NONPAGED_AREA`：核心模式在不可換出區域發生缺頁，常見於驅動 bug、記憶體壞軌、超頻不穩。

## 8. 語言補充

| 中文 | English | 日本語 |
|---|---|---|
| 缺頁中斷 | page fault | ページフォールト |
| 寫入時複製 | copy-on-write | コピーオンライト |
| 預先填入 | pre-fault／populate | 事前フォールト |
| 大頁 | huge page | ヒュージページ |
| 轉譯後備緩衝區 | TLB (translation lookaside buffer) | トランスレーション・ルックアサイド・バッファ |
| 常駐集合大小 | resident set size (RSS) | 常駐セットサイズ |

- English：*"MAP_POPULATE moves the page-fault cost from the first access to the mapping time."*
- 日本語：「MAP_POPULATE を使うと、ページフォールトのコストが初回アクセス時から mmap 時に移ります。」

## 9. 待驗證事項
- 在實體機（x86 與 RK3588／Jetson）重跑 `pf_bench`，比對 `dTLB-load-misses`。
- 實測 `MADV_POPULATE_WRITE` 與 `mlockall` 對首幀延遲的影響。
- 將 frame pool 改為 HugeTLB，量測解碼 FPS 與延遲抖動。
