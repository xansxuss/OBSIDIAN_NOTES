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
