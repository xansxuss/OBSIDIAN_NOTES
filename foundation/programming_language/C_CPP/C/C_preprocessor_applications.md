---
title: "你所不知道的 C 語言：前置處理器應用篇"
source: https://hackmd.io/@sysprog/c-preprocessor
author: 宅色夫 (jserv)
published:
created: 2026-10-21
description: 整理 C99/C11/C23 前置處理器特徵，以及以巨集達成泛型、物件導向、元程式設計與 Linux 核心等實務應用的技巧與陷阱。
categorization: foundation/programming_language/C_CPP/C
tags:
  - C語言
  - preprocessor
  - macro
  - _Generic
  - C11
  - C23
  - metaprogramming
  - Linux-kernel
  - DYKC
---

# 你所不知道的 C 語言：前置處理器應用篇

> [!info] 核心觀念
> 前置處理器只認得**語彙單元 (token)**，做的是純文字層級的替換，沒有型別、變數、迴圈。「巨集的實際作用是**產生程式碼**」，這是理解一切技巧的起點。

相關系列筆記：[[物件導向程式設計篇]]、[[函式呼叫篇]]、[[鏈結串列和非連續記憶體篇]]、[[連結器和執行檔資訊篇]]、[[goto 和流程控制篇]]、[[開發工具和規格標準篇]]、[[編譯器和最佳化原理篇]]、[[compiler_optimization]]、[[head_file]]、[[container_of]]、[[design_pattern]]

---

## 1. 歷史與定位

- 最早的 C 編譯器（約 1972–73，Primeval C）原始碼裡**沒有 `#include` / `#define`**，數值常數直接散落程式各處。
- 前置處理器後來才加入，起初只有 `#include` 與無參數 `#define`，之後由 Mike Lesk、John Reiser 擴充出帶參數巨集與條件編譯；一開始被視為語言外的「選用附件」，所以語法與 C 本體整合不完整。
- **隱式函式宣告**（未宣告識別字後接 `(` 就當 `extern int f()`）延續到 C89，C99 移除，GCC 14 起預設視為錯誤。**函式原型**由 ANSI C 引入（語法借自 C++）。
- 現代 GCC 的 `cpp` 其實是整合在編譯器內（`gcc -E` 實際執行 `cc1 -E`），不是獨立程式。
- 觀察巨集展開結果：`gcc -E -P file.c`（只做前置處理、省略行號標記）。

### 趣味：希臘問號
- `;`（U+037E GREEK QUESTION MARK）與 `;`（U+003B）外觀幾乎相同，編譯器視為不同字元。
- 巨集名稱必須是識別字，`-D';'=';'` 會報 `macro names must be identifiers`。

---

## 2. 兩個關鍵運算子：`#` 與 `##`

| 運算子 | 名稱 | 作用 |
|---|---|---|
| `#` | 字串化 (stringizing) | 把巨集參數轉成字串常數（`assert` 失敗時印出條件式即靠它） |
| `##` | 語彙單元串接 (token pasting) | 把兩個 token 黏成一個，常用於組出識別字 |

### 2.1 用巨集模擬泛型：`DECLARE_OBJECT`

```c
#define DECLARE_OBJECT(name) \
    struct __##name##_node; \
    typedef struct __##name##_node *name##_node; \
    struct __##name##_node { \
        name element; \
        name##_node next; \
    }; \
    void append_##name(const name *X, name##_node *list); \
    void delete_##name##_list(name##_node *list);

DECLARE_OBJECT(light)
DECLARE_OBJECT(sphere)
```

**說明**
- `name` 被實際參數取代，`##` 將 `__`、`name`、`_node` 串接成 `__light_node`。
- 同一份巨集為每種型別各產生一組「串列節點型別 + 操作函式宣告」，這是 C 模擬泛型的基本手法。
- 注意：底線開頭 + 大寫字母，或雙底線開頭的識別字保留給實作使用（C99 7.1.3），自己的程式應避免 `__light_node` 這類命名。

### 2.2 原型物件 (prototype) + 巨集

```c
#define NEW(T, N) Object_new(sizeof(T), T##Proto, N)
#define _(N) proto.N
```

**說明**
- 每個型別 `T` 有一個預設方法表 `TProto`；`Object_new` 配置記憶體後複製原型，再由型別覆寫需要的方法。
- 概念等同 JavaScript 的 prototype-based inheritance。
- `_(describe)` 把 `obj->proto.describe` 縮寫，少打字。

### 2.3 條件編譯改變行為
glibc 以 **feature test macro**（`_POSIX_C_SOURCE`、`_GNU_SOURCE`）決定標頭檔公開哪些宣告，必須在引入任何標頭之前定義。

---

## 3. `_Generic`（C11）：以型別選擇函式

規格：C11 6.5.1.1（C23 為 6.5.2.1）。

```c
#include <stdio.h>
#include <math.h>

#define cbrt(X) \
    _Generic((X),          \
             long double: cbrtl, \
             default:     cbrt,  \
             float:       cbrtf  \
    )(X)

int main(void)
{
    double x = 8.0;
    const float y = 3.375;
    printf("cbrt(8.0) = %f\n", cbrt(x));
    printf("cbrtf(3.375) = %f\n", cbrt(y));
}
```

**說明**
- `_Generic((X), 型別: 函式, ...)` 依 `X` 的型別選出函式名稱，後面的 `(X)` 才是實際呼叫。
- 巨集與函式同名不會無限展開：巨集在自身的替換結果中不會再展開（C99 6.10.3.4 §2）。
- `const float y` 選中 `float` 而非 `const float`：比對的是經過 **lvalue conversion** 後的型別，限定詞 (qualifier) 會被丟棄。**關聯型別不必也不應加 `const`**（Clang 會警告 never be selected）。

### 3.1 與 C++ template 的差異
```c
#define func(X) _Generic((X), int: funci, char: funcc, default: funcdef)(X)
func('a');   // C：字元常數型別是 int → 呼叫 funci，輸出 97
```
- C 的字元常數型別是 `int`（C99 6.4.4.4 §10），C++ 則是 `char`。要選 `funcc` 須寫 `func((char) 'a')`。
- `_Generic` 只依型別挑選，引數仍會依被選函式的參數型別轉換。

### 3.2 相關實例
- **`<tgmath.h>`**：`sqrt(x)` 依型別呼叫 `sqrtf` / `sqrt` / `sqrtl`，複數則呼叫 `csqrt` 系列。
- **vastringify**：每個引數各自通過 `_Generic` 選格式化函式，避開 `...` 可變參數，格式字串不再承載型別資訊（需 C11 + GCC 擴充）。
- **dbg.h**：仿 Rust `dbg!`，`dbg(expr)` 依型別選函式印出「檔名:行號: 運算式 = 值」並**回傳原值**，可嵌入其他運算式。
- **parametric constness**（Tony Finch）：`strchr` 傳入 `const char *` 卻回傳 `char *`，暗藏去除 `const`。以 `_Generic` 包裝讓回傳型別的 `const` 與引數一致；C23 已將 `strchr`、`strstr`、`memchr`、`bsearch` 等改為保留限定詞的 generic function（WG14 N3020）。

---

## 4. 巨集的陷阱與防禦寫法

### 4.1 重複求值 → statement expression

```c
#define DOUBLE(a) ((a) + (a))            // foo() 被呼叫 2 次

#define DOUBLE(a) ({                      \
    __typeof__(a) _x_in_DOUBLE = (a);     \
    _x_in_DOUBLE + _x_in_DOUBLE;          \
})                                        // 引數只求值 1 次
```

**說明**
- `({ ... })` 是 GNU extension，值為最後一個敘述的值；`__typeof__` 讓區域變數型別與引數一致。
- 區域變數取怪名字（`_x_in_DOUBLE`）是為了避免與呼叫端變數同名（Linux 核心 `min`/`max` 用 `__UNIQUE_ID`）。
- C23 已有 `typeof`，但 statement expression 仍是 GNU extension（`-pedantic` 會警告）。
- Clang 另支援 Blocks（`-fblocks`，僅 Clang）。

### 4.2 `do { ... } while (0)`

```c
#define SWAP_BAD(a, b) { int t = a; a = b; b = t; }
#define SWAP(a, b) do { int t = a; a = b; b = t; } while (0)
```
- `if (c) SWAP_BAD(x,y); else ...` 會變成 `{...}; else`，多出的分號結束 `if`，造成 `else` 無對應 → 編譯錯誤。
- `do-while(0)` 讓整個巨集成為**單一敘述**且必須以分號結尾，行為像函式呼叫，最佳化後不留痕跡。Linux 核心多敘述巨集幾乎都用它。

### 4.3 `ARRAY_SIZE`：避免指標冒充陣列

```c
#define NAIVE_ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
```
- 函式參數 `int a[5]` 會被調整成 `int *`（C11 6.7.6.3 §7），`sizeof(a)` 變指標大小 → 悄悄算錯。
- `int (*a)[5]` 的 `ARRAY_SIZE(*a)` 反而正確（`*a` 型別是 `int[5]`）。

**Linux 核心作法**
```c
#define ARRAY_SIZE(arr) (sizeof(arr) / sizeof((arr)[0]) + __must_be_array(arr))
#define __same_type(a, b) __builtin_types_compatible_p(typeof(a), typeof(b))
#define __is_array(a) (!__same_type((a), &(a)[0]))
#define __BUILD_BUG_ON_ZERO_MSG(e, msg, ...) ((int)sizeof(struct {_Static_assert(!(e), msg);}))
#define __must_be_array(a) __BUILD_BUG_ON_ZERO_MSG(!__is_array(a), "must be array")
```

**說明（邏輯）**
1. 若 `a` 是 `int[5]`，`&a[0]` 是 `int *`，兩型別不同 → `__is_array` 為 1。
2. 若 `a` 本身是 `int *`，`&a[0]` 仍是 `int *`，型別相同 → `__is_array` 為 0。
3. `_Static_assert` 在條件不成立時**編譯失敗**；成立時整個運算式是空結構的 `sizeof`（GNU C 視為 0），不影響 `ARRAY_SIZE` 的值，且對非 VLA 仍是整數常數運算式。
4. 依賴 `typeof` 與 `__builtin_types_compatible_p` 兩項 GNU 擴充。

**C2y 標準解法**：`_Countof` 運算子與 `<stdcountof.h>` 的 `countof` 巨集，只接受陣列型別，傳指標屬 constraint violation（編譯器必須診斷）。MSVC 的 `_countof` 在 C 中仍只是 `sizeof` 除法。

---

## 5. C23 前置處理器新特徵

| 特徵 | 用途 | 取代的舊作法 |
|---|---|---|
| `__VA_OPT__(...)` | 可變引數非空時才保留括號內容 | GCC 的 `, ## __VA_ARGS__` |
| `#embed` | 將檔案內容展開成整數常數序列 | `xxd -i`、`.incbin` |
| `#elifdef` / `#elifndef` | `#elif defined(X)` / `#elif !defined(X)` 簡寫 | — |
| `#warning` | 只發診斷、不中止編譯 | 原為 GCC/Clang 擴充 |
| `__has_include` | 檢查標頭是否存在 | 以編譯器版本比對 |
| `__has_c_attribute` | 檢查 attribute 是否支援 | 以編譯器版本比對 |

```c
#define LOG(fmt, ...) printf(fmt __VA_OPT__(,) __VA_ARGS__)
LOG("a");        // printf("a" );
LOG("b %d", 1);  // printf("b %d" , 1);
```
**說明**：`__VA_ARGS__` 為空時 `__VA_OPT__(,)` 不產生任何 token，逗號因此消失。

```c
static const char head[] = {
#embed "msg.bin" limit(4) suffix(, 0)
};
```
**說明**：`limit` 限制讀取位元組數；`suffix`/`prefix` 在資源非空時附加；`if_empty` 在資源為空時取代。Clang 19 與 GCC 15 起支援，舊工具鏈仍需 `xxd -i`。

```c
#ifndef __has_include
# define __has_include(x) 0     // 為舊編譯器補預設值
#endif
```
- `__has_c_attribute(nodiscard)` 在 GCC 16 回傳 `202311`，Clang 21 卻回傳 `202003`。**判斷時只檢查非零，不要寫 `>= 202311L`**。
- 嚴格模式 `-std=c17` 下 GCC 會忽略被略過群組內的 `#elifdef`，新指引不宜搭配 `-std=c17`。

---

## 6. 實務應用範例

### 6.1 String switch（lwan）
- `switch` 只能比對整數，但 ≤4 位元組的字串可整個讀成 32 位元整數，`case` 標籤用巨集在編譯時期組成同樣的整數。
- 舊寫法 `*((int32_t *)(s))` 有**對齊**與 **strict aliasing** 問題；現行改用 `memcpy`：

```c
static ALWAYS_INLINE uint32_t string_as_uint32(const char *s)
{
    uint32_t u;
    memcpy(&u, s, sizeof(u));   // 避開對齊與 aliasing 問題，編譯器會優化成單一載入指令
    return u;
}
#define LOWER4(s) ((s) | (uint32_t)0x20202020)   // OR 0x20 把 ASCII 大寫轉小寫
#define STRING_SWITCH_L(s) switch (LOWER4(string_as_uint32(s)))
```
- 位元組順序以 `__BYTE_ORDER__` 區分，定義 `STR4_INT`、`STR8_INT` 等。
- 限制：一律讀 4 或 8 位元組，呼叫端要確保緩衝區夠長。

### 6.2 靜態鏈結串列：compound literal

```c
#define cons(x, y) (struct llist[]){{x, y}}
struct llist *list = cons(9, cons(5, cons(4, cons(7, NULL))));
```
**說明**
- 建立只有一個元素的匿名陣列，陣列轉為指標後恰好當作上一節點的 `next`；沒有 `malloc`。
- 生命週期與所在區塊相同（C99 6.5.2.5 §6），**不能從函式回傳**。
- Linux 核心的 `list_add` 其實是 `static __always_inline` 函式，效能實測巨集與 inline 函式無差異。

### 6.3 單元測試框架
- **Unity**：用 `##` 從群組與名稱組出 `TEST_Stack_PushThenPop_run`，`#group` 字串化給報告用。
- **GoogleTest / gMock**：以巨集為介面產生類別（概念接近 metaclass）。
- **snow**：RSpec 風格；用 `__VA_ARGS__` 接含逗號的區塊、巢狀 `_Generic` 區分指標/整數、GCC local label 實作 `defer`、`__attribute__((constructor))` 自動註冊測試。

### 6.4 `for` 迴圈技巧：自動在區塊前後插入程式碼

```c
#define TAG(t) \
    for (int _once = (tag_open(t), 1); _once; \
         _once = 0, tag_close(t))

TAG("ul") { TAG("li") printf("one"); }   // <ul><li>one</li></ul>
```
**說明**
- 初始化只執行一次（呼叫 `tag_open`），條件為真執行一輪，遞增部分執行收尾（`tag_close`）。
- **弱點**：區塊內的 `break` 會跳過收尾，`continue` 只作用於這個隱形迴圈。若收尾是釋放 lock/關閉檔案就會洩漏資源。

### 6.5 以 `setjmp`/`longjmp` 模擬例外（libextc）
- `try` 是巢狀 `for`，每層宣告一個只跑一次的區域變數，最內層呼叫 `setjmp` 記錄返回點；`raise` 以 `longjmp` 回來。
- 限制：`try` 內修改且未宣告 `volatile` 的自動變數，例外後值不確定；`setjmp` 放在 `for` 的初始化嚴格說來不符合 C99 7.13.1.1 §4（實務上能運作）。

### 6.6 ADT：klib
`KSORT_INIT(name, type, lt)` 依元素型別與比較運算產生專屬排序函式，比較直接展開在迴圈中，不經函式指標，效果等同 C++ template 特化。

---

## 7. 前置處理器元程式設計 (metaprogramming)

### 7.1 為何不能遞迴
- C99 6.10.3.4 §2：重新掃描時，遇到**正在替換**的巨集名稱不再替換，且之後也不會再有機會（painted blue）。
- 因此展開步驟總數取決於原始碼文字，無法表達無界迴圈 → **不是 Turing 完備**。

### 7.2 繞過手法（Cloak 專案整理）
| 技巧 | 作用 |
|---|---|
| `CAT` / `PRIMITIVE_CAT` | 多一層間接，讓引數先展開再 `##` |
| `IIF_0` / `IIF_1` | 以樣式比對依條件選分支 |
| `CHECK` / `PROBE` | 以引數個數變化偵測 token 或括號 |
| `DEFER` / `OBSTRUCT` | 延後展開一至二輪 |
| `EVAL` | 巢狀呼叫自身，強迫反覆重新掃描 |

```c
#define REPEAT(count, macro, ...) \
    WHEN(count) \
    ( \
        OBSTRUCT(REPEAT_INDIRECT)()(DEC(count), macro, __VA_ARGS__) \
        OBSTRUCT(macro)(DEC(count), __VA_ARGS__) \
    )
#define REPEAT_INDIRECT() REPEAT
#define SQUARE(i, _) (i) * (i),
static const int squares[] = { EVAL(REPEAT(8, SQUARE, ~)) };   // 0 1 4 9 16 25 36 49
```

**說明**
- `REPEAT` 不直接寫自己的名稱，而寫 `REPEAT_INDIRECT`，並延後兩輪展開；本輪結束時留下 `REPEAT_INDIRECT ()(7, ...)`，此刻 `REPEAT` 的停用脈絡已結束，下一輪掃描（由外層 `EVAL` 引發）就能展開成新的 `REPEAT(7, ...)`。
- **兩道天花板**：`DEC` 以查表實作（`count` 只能 0–9）；`EVAL` 掃描次數寫死（五層 × 三次巢狀）。模擬的是「有上限的遞迴」。

### 7.3 相關工具與文章
- **Metalang99**：在 C99 前置處理器上實作 continuation-passing style 直譯器；提供遞迴、自然數、串列、樣式比對、ADT、currying。應用：**Datatype99**（tagged union + `match`）、**Interface99**（自動產生 vtable）。
- **binarycpp**：以前置處理器做二進位算術，`number.h` 約 6 MB（以窮舉代替計算，已封存）。
- **awesome-c-preprocessor**（Hirrolot）：延伸閱讀索引。

### 7.4 代價（不可忽視）
1. **編譯時間**：`EVAL` 每次都付出固定數百輪掃描（實測重複 1000 次，GCC 約 2.6 秒、Clang 約 11 秒，對照組 < 0.2 秒）。
2. **錯誤訊息**：常停在展開十數層後的內部巨集；可用 `-ftrack-macro-expansion=0`（GCC）、`-fmacro-backtrace-limit=1`（Clang）抑制，並用靜態斷言補人類可讀訊息。
3. **除錯與維護**：巨集內無法設中斷點，只能靠 `gcc -E -P`；IDE 補完與標示失效。

---

## 8. Linux 核心的前置處理器技巧

核心以 `-std=gnu11` 編譯，大量依賴 GNU C 擴充。

### 8.1 `IS_ENABLED`：把「是否定義」轉成 C 運算式

```c
#define __ARG_PLACEHOLDER_1 0,
#define __take_second_arg(__ignored, val, ...) val
#define __is_defined(x) ___is_defined(x)
#define ___is_defined(val) ____is_defined(__ARG_PLACEHOLDER_##val)
#define ____is_defined(arg1_or_junk) __take_second_arg(arg1_or_junk 1, 0)
#define IS_BUILTIN(option) __is_defined(option)
#define IS_MODULE(option)  __is_defined(option##_MODULE)
#define IS_ENABLED(option) __or(IS_BUILTIN(option), IS_MODULE(option))
```

**展開邏輯（`CONFIG_FOO` 定義為 1）**
1. `__is_defined(CONFIG_FOO)`：引數先展開成 `1`，得 `___is_defined(1)`。
2. `##` 接成 `__ARG_PLACEHOLDER_1`，再展開為 `0,`。
3. 得 `__take_second_arg(0, 1, 0)` → 逗號成為分隔符，取第二個引數 `1`。
4. 若**未定義**：接成無對應巨集的識別字，結果 `__take_second_arg(__ARG_PLACEHOLDER_CONFIG_BAZ 1, 0)` → 取到 `0`。

**重點**
- 中間多一層 `__is_defined` 是為了讓引數先展開（`##` 會抑制預先展開）。`IS_MODULE` 則刻意反過來利用 `option##_MODULE` 先接合。
- 結果是整數常數，可用於 `#if` 與一般 `if (IS_ENABLED(CONFIG_X))`；後者在編譯時期折疊，被關閉的區塊仍會做語法與型別檢查。限制：若區塊參照的符號在選項關閉時不存在，仍須用 `#ifdef`。
- `-std=c11 -pedantic` 會警告（`...` 無對應引數），C23 放寬後不再警告。

### 8.2 `list_for_each_entry` 為何是巨集

- 增刪操作（`list_add`、`list_del`）是 `static inline` 函式；`__always_inline` 的理由與呼叫成本無關（確保可安全以 initdata 引數呼叫）。
- **走訪非用巨集不可**：
  1. `member` 是成員名稱、`type` 是型別，皆非值，函式參數無法傳遞；`container_of` 靠 `offsetof(type, member)`。
  2. 展開成 `for` 敘述開頭，呼叫端直接接迴圈本體，保有 `break`/`continue`。
  3. `pos` 型別隨呼叫端而變，等同泛型。
- 所以「核心為了速度用巨集實作鏈結串列」並不精確。

### 8.3 X-macro 與重複引入：`TRACE_EVENT`

**X-macro 基本形式**：資料清單寫成巨集，用不同的 `X` 定義展開多次。

```c
#define COLOR_LIST(X) \
    X(RED,   0xff0000) \
    X(GREEN, 0x00ff00) \
    X(BLUE,  0x0000ff)

enum color {
#define X(name, rgb) COLOR_##name,
    COLOR_LIST(X)
#undef X
    COLOR_COUNT
};
static const char *const color_name[] = {
#define X(name, rgb) [COLOR_##name] = #name,
    COLOR_LIST(X)
#undef X
};
_Static_assert(sizeof(color_name)/sizeof(color_name[0]) == COLOR_COUNT, "out of sync");
```
**說明**：列舉、名稱表、RGB 表都由同一份清單產生，新增顏色只改 `COLOR_LIST` 一處，不會彼此脫節。

**tracepoint 把它推到檔案層級**
- 同一個事件標頭（如 `trace/events/sched.h`）被反覆 `#include`，每次搭配不同的 `TRACE_EVENT` 定義。
- 標頭防護寫成 `#if !defined(_TRACE_SCHED_H) || defined(TRACE_HEADER_MULTI_READ)` 允許重讀。
- 某個 `.c` 檔先 `#define CREATE_TRACE_POINTS`，`define_trace.h` 開始多階段重讀：第一階段展開成結構欄位，後續分別展開成偏移量、輸出函式、欄位描述表、perf/BPF 介接程式。
- 開發者只寫一次 `TRACE_EVENT`。

### 8.4 `module_init` 與 initcall：把函式指標放進連結器區段

```c
#define ____define_initcall(fn, __unused, __name, __sec) \
    static initcall_t __name __used                      \
    __attribute__((__section__(__sec))) = fn;
```

**說明**
- `module_init(x)` → `__initcall(x)` → `device_initcall(x)`（第 6 級）→ 產生一個放在 `.initcall6.init` 區段的靜態函式指標變數。
- 變數名稱用 `__COUNTER__`、`__LINE__`、模組名稱以 `__PASTE` 組成，避免撞名。
- 連結器腳本以 `__initcallN_start = .;` 等符號標出各級邊界，`KEEP()` 防止被當死碼移除。
- `init/main.c` 的 `do_initcall_level` 只需走訪邊界符號之間的陣列，**新增驅動不必改 `main.c`**。
- 若以可載入模組編譯（定義 `MODULE`），`module_init` 改為宣告別名 `init_module`。
- 相關：[[連結器和執行檔資訊篇]]、[[Linux 核心模組運作原理]]。

---

## 9. 其他開放原始碼專案

### 9.1 CPython：同一份指令，三種分派方式
- 指令語意寫在 `Python/bytecodes.c`，由腳本產生 `generated_cases.c.h` 等。
- 以 `TARGET(op)` / `DISPATCH_GOTO()` 依組態展開成：
  1. **switch**：`case op:`（可移植）
  2. **computed goto**：標籤 + `goto *opcode_targets[opcode]`，每道指令結尾各自一個間接跳躍，有利分支預測
  3. **tail call**：每道指令是獨立函式，以 `musttail` 保證尾端呼叫不增長堆疊
- 指令語意只寫一次，分派策略由巨集切換。

### 9.2 SQLite：為測試覆蓋率服務
| 巨集 | 正式版 | 除錯版 | 覆蓋率測試 |
|---|---|---|---|
| `testcase(X)` | 空 | — | 累加行號到全域計數器，保留分支 |
| `ALWAYS(X)` | `(X)` | `X` 為假則 `assert` 失敗 | 硬編碼 `(1)` |
| `NEVER(X)` | `(X)` | `X` 為真則 `assert` 失敗 | 硬編碼 `(0)` |

**說明**：包住「理論上必真/必假」的防禦性檢查；正式版仍保留檢查以回傳錯誤，覆蓋率測試時則不把無法觸及的分支算作未測試。

### 9.3 glibc `<tgmath.h>`
- GCC 8+ 使用 `__builtin_tgmath(cbrtf, cbrt, cbrtl, ..., (x))`，每個引數只展開一次。
- 舊 GCC 用 `sizeof` / `__builtin_classify_type` / `__typeof__` 組條件運算式，引數出現多次，**巢狀呼叫的展開結果會呈指數成長**。
- 以 `__GNUC_PREREQ(8, 0)` 比對版本——C23 的 `__has_include` 等特徵偵測可取代這種作法。

### 9.4 BSD `<sys/queue.h>`：全巨集鏈結串列

| 比較 | Linux `list_head` | BSD `LIST_ENTRY` |
|---|---|---|
| 指標指向 | 另一個 `list_head`，需 `container_of` 推回外層 | 直接是 `struct type *` |
| 型別檢查 | 弱 | 編譯器完整檢查 |
| 代價 | — | 每種型別需宣告專屬串列頭；操作全是巨集 |

- `le_prev` 是「指向前一元素 `le_next` 的指標」，所以 `LIST_REMOVE` 不需串列頭參數，刪除首元素也不用特例（同間接指標思想，見 [[鏈結串列和非連續記憶體篇]]）。
- 同一個結構體可用多個 `LIST_ENTRY` / `TAILQ_ENTRY` 同時掛在多條串列。

### 9.5 BSD `<sys/tree.h>`：巨集產生型別專屬紅黑樹
- `RB_HEAD` / `RB_ENTRY` 宣告；`RB_PROTOTYPE`（標頭檔）+ `RB_GENERATE`（只在一個 `.c` 檔）產生一整組函式，等同 C++ 的宣告與顯式具現化。
- 比較函式 `cmp` 直接寫進函式本體，可被行內展開。
- **代價**：每種節點型別具現化一次，程式碼就多一份（實測 2064 → 4128 位元組）。
- OpenBSD 另有 `RBT_*`：演算法放一般函式，巨集只產生 `rb_type`（含比較函式與 `offsetof`），程式碼一份、比較改經函式指標。

### 9.6 Zephyr devicetree：硬體描述變編譯時期常數
- 建置階段由 `gen_defines.py` 產生 `devicetree_generated.h`，節點、屬性、標籤都成為巨集（`/soc/serial@40001000` → `DT_N_S_soc_S_serial_40001000`）。
- `DT_PROP(node, prop)` 以 `DT_CAT3(node_id, _P_, prop)` 接合；`node_id` 不緊鄰 `##`，所以會先完整展開（與 `IS_ENABLED` 同一道理）。
- `DT_INST_FOREACH_STATUS_OKAY(fn)`：只對 `status = "okay"` 的節點展開，有幾個啟用的裝置就產生幾組 `_0`、`_1` 結尾的設定結構與裝置物件；停用的不產生程式碼。
- `SYS_INIT` 把等級與優先序字串化寫進區段名稱，連結器以 `SORT` 依位數再依字典序排列；因此 `prio` 必須是無前導零的十進位字面常數。

### 9.7 GLib `G_DEFINE_TYPE`

`G_DEFINE_TYPE(MyCounter, my_counter, G_TYPE_OBJECT)` 展開出：
- `my_counter_init` / `my_counter_class_init` 的 `static` 原型（漏寫實作 → 連結失敗，等同強制介面）
- `my_counter_parent_class` 與 `MyCounter_private_offset`
- `my_counter_class_intern_init`：先填好 parent class 再呼叫使用者的 `class_init`，衍生類別才能呼叫親代版本
- `my_counter_get_type()`：只做一次原子載入與比較；實際註冊拆到 `get_type_once()`（`G_NO_INLINE`），`g_once_init_enter` 保證多執行緒只註冊一次

**設計重點**
- 前置處理器沒有大小寫轉換，所以要同時傳入 `MyCounter` 與 `my_counter`。
- `_G_DEFINE_TYPE_EXTENDED_BEGIN` 結尾留未閉合的 `{`，由 `..._END()` 補上，使 `G_ADD_PRIVATE`、`G_IMPLEMENT_INTERFACE` 能引用區域變數 `g_define_type_id`。
- 這**違反 macro hygiene**（巨集內外名稱互不干擾），換得可任意組合的寫法。

---

## 10. 重點整理

- 巨集 = 產生程式碼的工具；遇到 `##` 或 `#` 相鄰的參數**不會預先展開**，需要多一層間接巨集。
- 需要型別安全或單次求值時，優先順序：inline 函式 → `_Generic` → statement expression。
- 真正必須用巨集的情境：參數是型別或成員名稱、要產生宣告/定義、要操作控制流程（如 `for` 開頭）。
- C23 把許多擴充標準化：`__VA_OPT__`、`#embed`、`#elifdef`、`#warning`、`__has_include`、`__has_c_attribute`；C2y 加入 `_Countof`。
- 元程式設計的代價（編譯時間、錯誤訊息、除錯）要與消除的重複程式碼互相權衡。
- 常用除錯指令：`gcc -E -P x.c`、`-ftrack-macro-expansion=0`、`-fmacro-backtrace-limit=1`。
