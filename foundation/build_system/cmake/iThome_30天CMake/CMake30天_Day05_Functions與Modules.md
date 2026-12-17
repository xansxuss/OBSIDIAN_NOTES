---
title: CMake30天 Day 05 Functions 和 Modules
source: https://ithelp.ithome.com.tw/articles/10315275
author: erichung0404
published: 2023-09-05
created: 2026-11-04
description: 說明 CMake 的 variable scope、variable expansion，並以 function、cmake_parse_arguments 與 module 組織可重用的 CMake 程式碼。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - function
  - module
  - variable-scope
  - cmake_parse_arguments
  - ithome-ironman
---

# CMake30天 Day 05 Functions 和 Modules

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day04_Variables類型]]｜下一篇：[[CMake30天_Day06_Generators]]

## 本日脈絡

先搞懂 **variable scope** 與 **variable expansion**，才能理解 function 的運作方式，再用 **module** 集中管理。

## Variable Scope（變數作用範圍）

- 在某個 scope 內建立的變數，不會影響外面，外面也看不到它。
- `block()` 會建立新的 scope（補充：`block()` 需 CMake 3.25 以上）。

```cmake
set(x 1)
block()
  set(x 2)                    # 內層覆蓋的是「複製進來」的 x，不影響外層
  set(y 3)                    # y 只存在於 block 內
  message("inner x: ${x}")    # inner x: 2
  message("inner y: ${y}")    # inner y: 3
endblock()
message("outer x: ${x}")      # outer x: 1
message("outer y: ${y}")      # outer y: （空）
```

- 想讓內層更新外層，可用 `block(PROPAGATE ...)` 或 `return(PROPAGATE ...)`。
- 但「回傳變數、修改外層變數」違背 CMake 3.0 之後主打的 **target-centered** 設計理念，作者不深入介紹。Target 觀念見 Day 8：[[CMake30天_Day08_Target類型]]。

## Variable Expansion（變數展開）

- 用 `${varName}` 取值的行為，就是 variable expansion（也叫 variable replacement）。
- 承 Day 4：設定 normal variable 時，所有值都是字串；多個以空白分隔的值會以 `;` 合併。
- 有趣的問題：把含空白的字串賦值給另一個變數，會變成 List 還是字串？

```cmake
set(name "ItHome Ironman 2023")
set(it_home_name ${name})
message("it_home_name: ${it_home_name}")   # ItHome Ironman 2023（仍是一個字串）
```

- 結論：CMake 會**先**處理空白分隔，**再**進行 variable expansion。

## Functions

- 每次呼叫 function 都會建立新的 variable scope，所以能封裝邏輯而不污染呼叫者（caller）。

```cmake
function(hello name)
  message("Hello ${name}!")
endfunction()

hello(Eric)   # Hello Eric!
```

### function 內自動產生的變數

| 變數 | 意義 |
|---|---|
| `ARGC` | 傳入的引數個數 |
| `ARGV` | 所有引數（以 `;` 串成 List） |
| `ARGV0`、`ARGV1`… | 第 n 個引數 |
| `ARGN` | 超出「具名參數」之外的其餘引數 |

```cmake
function(hello firstNamed surName)
  message("ARGN: ${ARGN}")     # unnamedVariable1;unnamedVariable2
  message("ARGV: ${ARGV}")     # eric;hung;unnamedVariable1;unnamedVariable2
  message("ARGV0: ${ARGV0}")   # eric
endfunction()
hello(eric hung unnamedVariable1 unnamedVariable2)
```

### Keyword arguments：`cmake_parse_arguments()`

用來讓 function 支援關鍵字參數，且**傳入順序不影響結果**。

```cmake
cmake_parse_arguments(
  <prefix>
  <options> <one_value_keywords> <multi_value_keywords>
  <args>...
)
```

| 參數 | 說明 |
|---|---|
| `prefix` | 解析結果變數的前綴，結果會變成 `${prefix}_<關鍵字>` |
| `options` | 開關型關鍵字：有給為 `true`，沒給為 `false` |
| `one_value_keywords` | 後面接**一個**值的關鍵字 |
| `multi_value_keywords` | 後面接**多個**值的關鍵字 |
| `args` | 待解析的引數，通常傳 `${ARGN}` |

- 原文先 `include(CMakeParseArguments)`；補充（非原文）：CMake 3.5 之後 `cmake_parse_arguments` 已內建，新版通常不需 include。
- `include(moduleName)` 會把 module 內容載入目前環境。

範例重點（精簡版）：

```cmake
function(func)
  set(prefix FOO)
  set(options OPTION1 OPTION2)
  set(keywordOneValue KEYWORD_ONE_VALUE)
  set(keywordMultiValue KEYWORD_MULTI_VALUE)

  cmake_parse_arguments(
    ${prefix}
    "${options}"
    "${keywordOneValue}"
    "${keywordMultiValue}"
    ${ARGN}                      # 把呼叫時的引數交給它解析
  )
  # 解析後可用 FOO_OPTION2、FOO_KEYWORD_ONE_VALUE、FOO_KEYWORD_MULTI_VALUE
endfunction()

func(
  KEYWORD_ONE_VALUE keyword_one_value
  KEYWORD_MULTI_VALUE keyword multi value
  OPTION2
  rest arg1 arg2
)
```

- 結果：`OPTION2` 為 enabled、`OPTION1` 為 disabled；`FOO_KEYWORD_MULTI_VALUE` 為 `keyword;multi;value`。

## Modules

- 把 function 集中放進 `*.cmake` 檔，統一放在 `cmake/` 資料夾管理。
- 透過 `CMAKE_MODULE_PATH` 讓 CMake 找得到。

專案結構：

```text
cmake-example/
├─ cmake/
│  └─ Func.cmake      # 放 func() 的定義
├─ src/
├─ build/
└─ CMakeLists.txt
```

```cmake
cmake_minimum_required(VERSION 3.27)
project(ItHome2023)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")  # 告訴 CMake 去哪找 module
include(Func)                                                       # 載入 Func.cmake
func(KEYWORD_ONE_VALUE keyword_one_value OPTION2 rest arg1 arg2)
```

- **命名慣例**：module 的名稱對應它提供的 function，例如 `CMakeParseArguments` 提供 `cmake_parse_arguments()`、`Func` 提供 `func()`。這不是硬性規定，但讓使用者能預期 module 內容。

## 重點整理

- function 與 `block()` 都有獨立 scope；跨 scope 傳值不是 CMake 3.0 之後推薦的做法。
- 需要彈性參數就用 `cmake_parse_arguments()`。
- 可重用邏輯放 `cmake/*.cmake`，用 `CMAKE_MODULE_PATH` + `include()` 載入。
- 關聯：變數基礎見 [[CMake30天_Day04_Variables類型]]；下一篇進入 [[CMake30天_Day06_Generators]]。
