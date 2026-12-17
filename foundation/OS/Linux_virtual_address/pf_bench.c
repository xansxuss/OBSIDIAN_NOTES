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
