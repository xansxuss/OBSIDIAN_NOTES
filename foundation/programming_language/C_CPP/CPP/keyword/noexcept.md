---
title: C++ noexcept 完整整理
source: 
author: 
published: 
created: 2026-10-27
description: 整理 C++ noexcept 說明符與運算子的語法、違規後果、隱含規則、搬移語意影響與實務使用準則。
categorization: C++ / 例外處理 / 關鍵字 noexcept
tags:
  - CPP
  - noexcept
  - 例外處理
  - 搬移語意
  - move-semantics
  - 編譯期
  - 嵌入式
---

# C++ noexcept 完整整理

> 一句話：`noexcept` 是函式對呼叫端的**承諾**——「我不會讓例外逃出去」。承諾被打破時，程式不會有機會被 `catch`，而是直接 `std::terminate()`。

相關筆記：[[C++_常用程式終止方法比較表]]、[[std__move]]、[[std__vector]]、[[C++繼承技巧]]、[[template_base]]、[[GDB教學]]

---

## 1. 它到底是什麼

`noexcept` 在 C++ 裡有**兩種完全不同的身分**，名字一樣但用途不同，這是最容易混淆的地方：

| 身分 | 位置 | 寫法 | 作用 |
|---|---|---|---|
| 說明符 (specifier) | 函式宣告後面 | `void f() noexcept;` | **宣告**這個函式不會丟例外 |
| 運算子 (operator) | 運算式裡面 | `noexcept(f())` | **編譯期查詢**某個運算式會不會丟例外，回傳 `bool` |

兩者可以疊在一起，這就是「條件式 noexcept」：

```cpp
template <class T>
void f(T&&) noexcept(noexcept(T(declval<T>())));
//             ^說明符      ^運算子
```

---

## 2. 說明符語法

```cpp
void a();                    // 沒寫：視為「可能丟例外」
void b() noexcept;           // 等同 noexcept(true)
void c() noexcept(true);     // 明確承諾不丟
void d() noexcept(false);    // 明確表示可能丟（預設行為，通常用在要覆蓋隱含 noexcept 的時候）
void e() noexcept(sizeof(int) == 4);  // 括號內必須是編譯期常數運算式
```

### 歷史演進

| 標準 | 發生什麼事 |
|---|---|
| C++98 | 動態例外規格 `void f() throw(int, char);`（執行期檢查，效率差） |
| C++11 | 引入 `noexcept`；`throw(...)` 標記為 deprecated |
| C++17 | `throw(型別)` 移除；`throw()` 變成 `noexcept(true)` 的別名；**noexcept 成為函式型別的一部分** |
| C++20 | `throw()` 也移除 |

### 其他可以放 noexcept 的地方

```cpp
auto lam = []() noexcept { return 1; };      // lambda
struct S { S(S&&) noexcept = default; };     // = default 的特殊成員函式
void (*fp)() noexcept = &b;                  // 函式指標型別（C++17 起）
```

---

## 3. noexcept 運算子

```cpp
noexcept(expr)   // 回傳 bool，expr「不會被求值」(unevaluated operand)
```

規則：只要運算式裡**呼叫到任何一個沒有 noexcept 承諾的函式**（包含建構子、解構子、運算子多載），結果就是 `false`——即使那個函式實際上不會丟例外。編譯器只看宣告，不看實作。

```cpp
void f_plain() {}
void f_noexcept() noexcept {}
noexcept(f_plain());      // false（沒承諾）
noexcept(f_noexcept());   // true
```

> ⚠️ 陷阱：`noexcept(f_tmpl(GoodMove()))` 會是 `false`，因為 `GoodMove()` 的**預設建構子**沒標 noexcept，整個運算式就被拖累了。要查詢單一操作請用 `declval<T>()`，不要真的建構物件（見程式碼區塊 C）。

標準庫對應的 type traits：`std::is_nothrow_move_constructible<T>`、`std::is_nothrow_destructible<T>`、`std::is_nothrow_invocable<F, Args...>` 等，底層都是 noexcept 運算子。

---

## 4. 違反承諾會怎樣

```cpp
void thrower() { throw 42; }
void wrapper() noexcept { thrower(); }   // 例外要逃出 wrapper
```

- 例外抵達 noexcept 函式邊界 → 呼叫 `std::terminate()`（預設 `abort()`）
- **不會**被外層 `catch` 接住
- 是否先做 stack unwinding（解構區域物件）：**由實作決定**（implementation-defined），不能依賴 RAII 清理一定有跑
- 實際輸出：`terminate called after throwing an instance of 'int'`

重點：**noexcept 不是編譯期檢查**。編譯器不會因為你在 noexcept 函式裡呼叫會丟例外的函式而報錯（頂多 GCC 的 `-Wterminate` 對「直接 throw」給警告）。這是承諾而非證明，責任在寫程式的人。

---

## 5. 隱含的 noexcept 規則

不用自己寫，編譯器就會幫你加：

| 對象 | 預設行為 |
|---|---|
| 解構子 | 隱含 `noexcept(true)`；除非基底類別或成員的解構子是 `noexcept(false)` |
| `operator delete` / `delete[]` | 隱含 `noexcept(true)` |
| 編譯器自動產生的建構/賦值/搬移 | 若它呼叫的所有操作都 noexcept，則它也 noexcept |
| `= default` 的特殊成員函式 | 同上，依成員推導 |

**重點**：解構子預設就是 noexcept，所以在解構子裡丟例外 = 直接 terminate。這是刻意設計，因為「stack unwinding 期間又丟新例外」本來就會 terminate。

---

## 6. 為什麼搬移建構子一定要標 noexcept

這是 noexcept **最實際、效能影響最大**的用途。

`std::vector` 擴容時要把舊元素搬到新記憶體，同時要維持**強例外保證**（失敗時原容器不變）：

- 搬移建構子 `noexcept` → 放心用**搬移**（便宜）
- 搬移建構子**可能丟例外**，且型別可複製 → 退回用**複製**（昂貴，但舊資料還在，能回復）
- 搬移可能丟例外，但型別不可複製（如 `unique_ptr` 類）→ 仍然搬移，只提供基本保證

標準庫用 `std::move_if_noexcept` 做這個選擇。程式碼區塊 D 自製了等價版本，執行後可以看到：

```text
[GoodMove] move ctor (noexcept)   ← 被選中搬移
[BadMove ] copy ctor              ← 退回複製
```

**實務結論**：自己寫的類別，搬移建構、搬移賦值、`swap` 幾乎都該加 `noexcept`；否則放進 vector 會悄悄變成一次次的深複製。

---

## 7. 虛擬函式與函式型別

### 覆寫規則

衍生類別的覆寫函式**不能比基底寬鬆**：

| 基底 | 衍生 | 結果 |
|---|---|---|
| `noexcept` | `noexcept` | ✅ |
| `noexcept` | 沒寫 | ❌ 編譯錯誤 |
| 沒寫 | `noexcept` | ✅ 可以更嚴格 |

### C++17 函式型別

`void(*)()` 與 `void(*)() noexcept` 是**不同型別**：

- `noexcept` → 一般函式指標：✅ 隱含轉換
- 一般 → `noexcept` 函式指標：❌ 不允許
- 兩個多載**不能只差在 noexcept**

---

## 8. 什麼時候該用、什麼時候不該用

### 該加

- 搬移建構子 / 搬移賦值 / `swap`
- 解構子（其實預設已是）
- 純運算的小函式：取 getter、位元運算、整數算術、指標存取
- 傳給 C 函式庫的**回呼函式**（`qsort` 比較函式、signal handler、`pthread` 啟動函式）。例外穿過 C 堆疊框是未定義行為，加 `noexcept` 可以把 UB 變成明確的 terminate。可參考 [[POSIX_Threads(pthread)]]

### 不要加

- 會 `new`、開檔、做 I/O，而且你不打算接受 terminate 的函式
- 有前置條件（narrow contract）的函式。函式庫設計上建議由使用者違反前置條件時才丟例外的函式不要標 noexcept（Lakos Rule）
- 還在大幅改動的 API：**拿掉 noexcept 屬於破壞相容性**（C++17 起連型別都變了），加比拿掉容易

### 判斷口訣

> 如果這個函式失敗了，你**寧願整個程式死掉**也不想讓呼叫端繼續處理 → 才標 noexcept。

---

## 9. 效能與編譯器行為

- 編譯器知道不會有例外逃出來，可以**省略部分例外處理的展開表 (unwind tables) 與 landing pad**，減少程式碼大小
- 在 zero-cost exception（Itanium ABI）模型下，**正常路徑本來就沒有額外成本**，所以直接速度提升通常不大
- 真正的收益來自**函式庫的路徑選擇**（例如第 6 節的 vector 搬移）以及**程式碼大小**
- 不是白吃午餐：違規時要走 terminate 的路徑，編譯器仍須產生少量處理程式碼

### 嵌入式 / 無例外環境

- `-fno-exceptions`：整個專案關閉例外，此時 `throw` 在 GCC 會直接編譯錯誤
- 這種專案裡 `noexcept` 仍有意義：維持與函式庫（尤其 vector 的搬移選擇）一致，以及維持介面承諾
- 相關警告：`-Wterminate`（noexcept 函式裡直接 throw）、`-Wnoexcept`
- 靜態分析：clang-tidy 的 `performance-noexcept-move-constructor`、`bugprone-exception-escape`

---

## 10. 常見陷阱

| 陷阱 | 說明 |
|---|---|
| 以為會編譯期檢查 | 不會，錯誤要到執行期才 terminate |
| 在 noexcept 函式裡呼叫 `new` | 記憶體不足時 `std::bad_alloc` 逃出 → terminate |
| `noexcept(expr)` 結果意外為 false | 運算式裡任何一個沒標 noexcept 的建構子都會拖累 |
| `noexcept` 當成 inline 的暗示 | 兩者無關 |
| 以為 try/catch 能救 | 例外要逃出 noexcept 邊界前，必須在**函式內部**就接住 |
| 把 noexcept 當文件使用 | 它是強制承諾，不是註解 |
| 執行緒函式 | 例外逃出執行緒入口函式本來就會 terminate，與 noexcept 無關 |

### 正確的防禦寫法

```cpp
void worker() noexcept {
    try {
        do_risky_work();        // 可能丟例外
    } catch (...) {
        // 在邊界內自行處理：記錄、設定錯誤碼
    }
}
```

---

## 11. 速查表

| 想做的事 | 寫法 |
|---|---|
| 宣告不丟例外 | `void f() noexcept;` |
| 條件式 | `void f() noexcept(條件);` |
| 查詢是否不丟 | `noexcept(運算式)` |
| 查詢搬移是否不丟 | `noexcept(T(declval<T>()))` 或 `std::is_nothrow_move_constructible_v<T>` |
| 擴容時依情況搬移或複製 | `std::move_if_noexcept(x)` |
| 查詢解構是否不丟 | `noexcept(declval<T&>().~T())` |
| 關閉整個專案的例外 | 編譯選項 `-fno-exceptions` |

---

## 12. 完整範例程式碼

> 設計：只引入 `<stdio.h>` 取得 `printf`，`move`、`conditional`、`is_same`、`declval` 全部自製，不使用 C++ 標準函式庫。
> 編譯：`g++ -std=c++17 -Wall -Wextra noexcept_demo.cpp -o noexcept_demo`
> 觸發違規：`./noexcept_demo crash`

```cpp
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
```

### 區塊功能對照

| 區塊 | 功能 |
|---|---|
| A | 自製型別工具：`my_move`、`conditional`、`is_same`、`declval` |
| B | 說明符的各種寫法與條件式 noexcept |
| C | 用 noexcept 運算子在編譯期查詢（搬移、解構） |
| D | 搬移是否 noexcept 影響擴容時的搬移或複製選擇 |
| E | 虛擬函式覆寫規則與 C++17 函式型別差異 |
| F | 違規示範：例外逃出 noexcept 函式 → terminate |

### 實測輸出（節錄）

```text
noexcept(f_plain())                   -> false
noexcept(f_noexcept())                -> true
nothrow_move_v<GoodMove>              -> true
nothrow_move_v<BadMove>               -> false
nothrow_dtor_v<DtorDefault>           -> true
nothrow_dtor_v<DtorFalse>             -> false
[GoodMove] move ctor (noexcept)
[BadMove ] copy ctor
terminate called after throwing an instance of 'int'
```

---

## 相關筆記

- [[C++_常用程式終止方法比較表]]：terminate / abort / exit 的差異
- [[std__move]]、[[std__vector]]：搬移語意與擴容行為
- [[C++繼承技巧]]、[[C++多載與多型差異]]：虛擬函式覆寫
- [[template_base]]：條件式 noexcept 需要的模板基礎
- [[C&CPP_斷言指令]]：前置條件檢查的另一種手段
- [[GDB教學]]：用 `bt` 追查 terminate 當下的呼叫堆疊
- 可考慮新建：`C++例外處理`、`RAII`、`例外安全保證`
