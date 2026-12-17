// noexcept_demo.cpp
// 編譯：g++ -std=c++17 -Wall -Wextra noexcept_demo.cpp -o noexcept_demo
// 執行：./noexcept_demo          （正常示範）
//       ./noexcept_demo crash    （觸發 noexcept 違規 → std::terminate）
//
// 只引入 <stdio.h> 取得 printf；其餘型別工具全部自製，不使用 C++ 標準函式庫。
#include <stdio.h>

/* ================= 區塊 A：自製最小型別工具（取代 <type_traits>/<utility>） ================= */
template <class T> struct remove_ref      { using type = T; };
template <class T> struct remove_ref<T&>  { using type = T; };
template <class T> struct remove_ref<T&&> { using type = T; };

// 等價於 std::move：只做型別轉換成右值參考，本身不搬移任何資料
template <class T>
constexpr typename remove_ref<T>::type&& my_move(T&& t) noexcept {
    return static_cast<typename remove_ref<T>::type&&>(t);
}

template <bool B, class T, class F> struct conditional              { using type = T; };
template <class T, class F>         struct conditional<false, T, F> { using type = F; };

template <class T, class U> struct is_same       { static constexpr bool value = false; };
template <class T>          struct is_same<T, T> { static constexpr bool value = true;  };

// 只宣告、不定義：僅能用在 noexcept()/sizeof/decltype 這類「不求值」的運算元中
template <class T> T&& declval() noexcept;

/* ================= 區塊 B：noexcept 說明符（specifier）的各種寫法 ================= */
void f_plain() {}                          // 沒寫 → 編譯器視為「可能丟例外」
void f_noexcept() noexcept {}              // 等同 noexcept(true)
void f_cond_true()  noexcept(true)  {}
void f_cond_false() noexcept(false) {}     // 明確表示「可能丟例外」

// 條件式 noexcept：T 的搬移建構不會丟例外時，這個函式才是 noexcept
template <class T>
void f_tmpl(T&&) noexcept(noexcept(T(declval<T>()))) {}

/* ================= 區塊 C：用 noexcept 運算子在編譯期查詢 ================= */
template <class T>
constexpr bool nothrow_move_v = noexcept(T(declval<T>()));        // 搬移建構是否 noexcept

template <class T>
constexpr bool nothrow_dtor_v = noexcept(declval<T&>().~T());     // 解構是否 noexcept

struct DtorDefault { ~DtorDefault() {} };                // 解構子預設隱含 noexcept
struct DtorFalse   { ~DtorFalse() noexcept(false) {} };  // 手動關掉

/* ================= 區塊 D：搬移建構子是否 noexcept 影響「擴容時選搬移或複製」 ================= */
struct GoodMove {
    GoodMove() {}
    GoodMove(const GoodMove&)     { printf("    [GoodMove] copy ctor\n"); }
    GoodMove(GoodMove&&) noexcept { printf("    [GoodMove] move ctor (noexcept)\n"); }
};
struct BadMove {
    BadMove() {}
    BadMove(const BadMove&) { printf("    [BadMove ] copy ctor\n"); }
    BadMove(BadMove&&)      { printf("    [BadMove ] move ctor (may throw)\n"); }
};

// 等價於 std::move_if_noexcept 的精神：
//   搬移不會丟例外 → 轉成右值參考(搬移)；否則 → 轉成 const 左值參考(複製，保住強例外保證)
template <class T>
T relocate_one(T& x) {
    using Ref = typename conditional<nothrow_move_v<T>, T&&, const T&>::type;
    return T(static_cast<Ref>(x));
}

/* ================= 區塊 E：虛擬函式覆寫規則與函式型別 ================= */
struct Base {
    virtual void run() noexcept {}
    virtual void op() {}                // 基底沒承諾
    virtual ~Base() {}
};
struct Derived : Base {
    void run() noexcept override {}     // 可以：同樣 noexcept
    void op()  noexcept override {}     // 可以：衍生類別可以「更嚴格」
    // void run() override {}           // ✗ 編譯錯誤：覆寫不可比基底寬鬆
};

using FnMayThrow = void (*)();
using FnNoThrow  = void (*)() noexcept;       // C++17 起 noexcept 是函式型別的一部分
static_assert(!is_same<FnMayThrow, FnNoThrow>::value, "兩者是不同型別");

/* ================= 區塊 F：違規示範（例外逃出 noexcept 函式） ================= */
void thrower() { throw 42; }
void wrapper_noexcept() noexcept { thrower(); }   // 例外逃出 → 直接 std::terminate

/* ================= main ================= */
#define SHOW(expr) printf("  %-34s -> %s\n", #expr, (expr) ? "true" : "false")

int main(int argc, char** argv) {
    printf("[B/C] noexcept 運算子：\n");
    SHOW(noexcept(f_plain()));
    SHOW(noexcept(f_noexcept()));
    SHOW(noexcept(f_cond_true()));
    SHOW(noexcept(f_cond_false()));
    SHOW(noexcept(f_tmpl(declval<GoodMove>())));
    SHOW(noexcept(f_tmpl(declval<BadMove>())));
    SHOW(nothrow_move_v<GoodMove>);
    SHOW(nothrow_move_v<BadMove>);
    SHOW(nothrow_dtor_v<DtorDefault>);
    SHOW(nothrow_dtor_v<DtorFalse>);
    SHOW(noexcept(thrower()));

    printf("\n[D] 擴容時的選擇：\n");
    GoodMove g; BadMove b;
    { GoodMove g2 = relocate_one(g); (void)g2; }
    { BadMove  b2 = relocate_one(b); (void)b2; }

    printf("\n[E] 函式指標轉換：\n");
    FnMayThrow p1 = f_noexcept;           // noexcept → 一般函式指標：允許
    // FnNoThrow p2 = f_plain;            // ✗ 反向不允許
    p1();

    printf("\n[F] try/catch 正常攔截一般函式：\n");
    try { thrower(); } catch (int e) { printf("  caught %d\n", e); }

    if (argc > 1 && argv[1][0] == 'c') {
        printf("\n[F] 即將呼叫 wrapper_noexcept()，預期 terminate...\n");
        fflush(stdout);   // abort 不會自動 flush stdout，先手動沖出
        wrapper_noexcept();
    }
    return 0;
}
