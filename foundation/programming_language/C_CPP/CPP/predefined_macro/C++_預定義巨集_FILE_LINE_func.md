---
title: C/C++ 預定義巨集 __FILE__ / __LINE__ / __func__ / __FUNCTION__
source: 
author: 
published: 
created: 2026-10-21
description: 說明 C/C++ 除錯與日誌常用的 __FILE__、__LINE__、__func__、__FUNCTION__ 差異、用法與常見陷阱。
categorization: foundation/programming_language/C_CPP/CPP/predefined_macro
tags:
  - C-CPP
  - 預定義巨集
  - 前置處理器
  - 除錯
  - 日誌
  - Python
---

# C/C++ 預定義巨集：`__FILE__`、`__LINE__`、`__func__`、`__FUNCTION__`

## 概述

編譯器在前置處理或編譯階段自動提供的位置資訊，主要用於除錯與日誌。
相關筆記：[[C&CPP_斷言指令]]、[[GDB教學]]、[[C++_中的inline_用法]]、[[static函式]]、[[C++_reference]]

## 各名稱比較

| 名稱 | 內容 | 型別 | 標準 |
|---|---|---|---|
| `__FILE__` | 目前原始檔路徑 | 字串常值 | C/C++ 標準 |
| `__LINE__` | 目前行號 | 整數常值 | C/C++ 標準 |
| `__func__` | 目前函式名稱 | `static const char[]` | C99 / C++11 |
| `__FUNCTION__` | 目前函式名稱 | 依編譯器 | 非標準（GCC / Clang / MSVC 皆支援） |
| `__PRETTY_FUNCTION__` | 含回傳型別與參數的完整簽名 | `const char[]` | GCC / Clang 擴充 |

### 關鍵觀念

- `__FILE__`、`__LINE__` 是**前置處理器巨集**，前置處理階段直接文字替換。
- `__func__`、`__FUNCTION__` **不是巨集**，是編譯器在函式內隱含宣告的變數（等同 `static const char __func__[] = "函式名";`），在函式外使用會編譯失敗。
- 優先使用標準的 `__func__`，可攜性最好。

### 函式名稱類巨集的行為差異

| 情境 | `__func__` | `__FUNCTION__` | `__PRETTY_FUNCTION__` |
|---|---|---|---|
| 一般函式 | `foo` | `foo` | `void foo()` |
| 類別成員 | `run` | `run` | `void Bar::run()` |
| 樣板函式 | 僅函式名 | 僅函式名 | 含樣板參數 |

## 程式碼範例（C++，不使用標準函式庫）

### 功能分類

1. **基礎工具**：`my_strlen`、`print_str`、`print_int`（以 POSIX `write()` 取代 `printf`）
2. **日誌巨集**：`LOG`（在呼叫處展開）與 `log_impl`
3. **測試**：`foo()`、`Bar::run()`、`main()`

```cpp
// demo_macro.cpp
// 編譯：g++ -o demo_macro demo_macro.cpp
// 不使用 C++ 標準函式庫，僅使用 POSIX write() 輸出

#include <unistd.h>   // write()：POSIX 系統呼叫，非 C++ 標準函式庫

// ===== 第一部分：基礎工具函式 =====

// 自行實作 strlen：逐字元走到 '\0'
static unsigned long my_strlen(const char* s)
{
    unsigned long n = 0;
    while (s[n] != '\0') {
        ++n;
    }
    return n;
}

// 輸出字串到標準輸出（fd = 1）
static void print_str(const char* s)
{
    write(1, s, my_strlen(s));
}

// 自行實作 itoa 並輸出（僅處理非負數）
static void print_int(int value)
{
    char buf[16];
    int  i = 15;
    buf[i] = '\0';

    if (value == 0) {
        buf[--i] = '0';
    }
    while (value > 0) {
        buf[--i] = '0' + (value % 10);  // 取最低位轉字元，由後往前填
        value /= 10;
    }
    print_str(&buf[i]);
}

// ===== 第二部分：日誌巨集 =====

// 巨集必須在「呼叫處」展開，__FILE__ / __LINE__ 才會是呼叫端位置
#define LOG(msg) log_impl(__FILE__, __LINE__, __func__, msg)

static void log_impl(const char* file, int line, const char* func, const char* msg)
{
    print_str("[");  print_str(file);  print_str(":");
    print_int(line); print_str("] ");
    print_str(func); print_str("() - ");
    print_str(msg);  print_str("\n");
}

// ===== 第三部分：測試 =====

void foo()
{
    LOG("進入 foo");
}

class Bar {
public:
    void run()
    {
        LOG("進入 Bar::run");   // __func__ 只會是 "run"，不含類別名稱
    }
};

int main()
{
    LOG("程式開始");
    foo();

    Bar b;
    b.run();

    print_str(__FUNCTION__);    // GCC/Clang/MSVC 行為與 __func__ 相同
    print_str("\n");
    return 0;
}
```

## 常見陷阱

### 1. 不能把取值包在函式裡再呼叫

```cpp
// ❌ 錯誤：永遠印出 log_wrapper 內部的行號
void log_wrapper(const char* msg)
{
    log_impl(__FILE__, __LINE__, __func__, msg);
}

// ✅ 正確：用巨集，讓展開發生在呼叫處
#define LOG(msg) log_impl(__FILE__, __LINE__, __func__, msg)
```

### 2. `__FILE__` 會洩漏完整路徑

字串內容取決於編譯時給的路徑。可自行取檔名：

```cpp
// 取出最後一個分隔符號之後的檔名
static const char* base_name(const char* path)
{
    const char* last = path;
    while (*path != '\0') {
        if (*path == '/' || *path == '\\') {
            last = path + 1;   // 記住分隔符號的下一個位置
        }
        ++path;
    }
    return last;
}
```

GCC 也可用編譯選項 `-fmacro-prefix-map=/絕對路徑/=` 在編譯期移除前綴。

### 3. 字串化 `__LINE__` 需要兩層巨集

```cpp
#define STR_(x) #x
#define STR(x)  STR_(x)   // 多包一層，才會先展開 __LINE__ 再字串化

const char* where = __FILE__ ":" STR(__LINE__);   // 編譯期字串串接
```

只用一層 `#define STR(x) #x` 會得到字面上的 `"__LINE__"`。

## Python 對應做法

```python
import inspect

def log(msg):
    # 索引 1 是「呼叫者」的堆疊框；索引 0 是 log 自己
    frame = inspect.stack()[1]
    print(f"[{frame.filename}:{frame.lineno}] {frame.function}() - {msg}")

def foo():
    log("進入 foo")

foo()
```

## 實務建議

1. 日誌優先用 `__func__`（標準），需要類別名稱時用 `__PRETTY_FUNCTION__`。
2. 一律用巨集包裝，不要手動傳 `__FILE__`、`__LINE__`。
3. 正式發佈版注意 `__FILE__` 路徑洩漏。
4. C++20 的 `std::source_location` 可取代這些巨集，但屬標準函式庫。

## 語言學習

**英文**：predefined macros（預定義巨集）、preprocessor（前置處理器）、*expanded at the call site*（在呼叫處展開）。

**日文**：定義済みマクロ、前処理（まえしょり）、行番号（ぎょうばんごう）、関数名（かんすうめい）、デバッグ出力。
例句：`__LINE__ は現在の行番号に展開されます。`
