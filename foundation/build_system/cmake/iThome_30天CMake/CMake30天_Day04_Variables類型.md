---
title: CMake30天 Day 04 Variables 類型
source: https://ithelp.ithome.com.tw/articles/10315042
author: erichung0404
published: 2023-09-04
created: 2026-11-04
description: 整理 CMake 的 predefined、normal、cache、environment 四種變數的差異、語法與使用時機。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - variables
  - cache-variable
  - CMakeLists
  - ithome-ironman
---

# CMake30天 Day 04 Variables 類型

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day03_CMake介紹]]｜下一篇：[[CMake30天_Day05_Functions與Modules]]

> [!note] 完整度
> 抓取到的原文有部分段落遺失（例如最後的使用時機總結），該段依原文脈絡與 CMake 慣例整理，已標註。

## 四種變數

### 1. Predefined variables（預先定義變數）

CMake 執行時自動產生。本篇先介紹會用到的路徑類變數：

- CMake 解讀 `CMakeLists.txt` 內的**相對路徑**，是依該檔案所在位置決定：
  - 讀 source：`main.cpp` 會被解讀為 `/path/to/project-root/src/main.cpp`
  - 寫輸出：相對路徑會加上 build directory 前綴，例如 `/path/to/project-root/build/main`
- 有關 `*_SOURCE_DIR`、`*_BINARY_DIR` 的變數很多（`*` 為 wildcard），依「由誰改變」分類：

| 變數 | 何時改變 | 備註 |
|---|---|---|
| `PROJECT_SOURCE_DIR` / `PROJECT_BINARY_DIR` | 被 `project()` 指令改變 | 專案被別人當子專案引入時會受影響 |
| `<PROJECT-NAME>_SOURCE_DIR` / `<PROJECT-NAME>_BINARY_DIR` | 同上，名稱含 projectName | 所以 projectName 最好不要撞名 |
| `CMAKE_CURRENT_SOURCE_DIR` / `CMAKE_CURRENT_BINARY_DIR` | 被 `add_subdirectory()` 改變 | 有多個子資料夾各自 build 時會用到 |
| `CMAKE_SOURCE_DIR` / `CMAKE_BINARY_DIR` | 最上層 `CMakeLists.txt` 的路徑 | 可簡單當成 project root |

- 其他重要變數之後陸續介紹；其餘可查官方文件 `cmake-variables(7)`。

### 2. Normal variables（一般變數）

自己定義的變數：

```cmake
set(varName value)     # 設定變數
message("${varName}")  # 以 ${} 取值
```

重點是 **List 與字串的存法**：

- 以空白分隔的多個值，CMake 會用分號 `;` 合併成一個字串。
- 若是被引號包起來的字串，則保留原樣。

```cmake
set(myVar a b c)       # myVar = "a;b;c"      （List）
set(myVar "a b c")     # myVar = "a b c"      （單一字串）
set(myVar a b;c)       # myVar = "a;b;c"
set(myVar a "b c")     # myVar = "a;b c"
```

### 3. Cache variables（快取變數）

兩種設定方式：

```cmake
set(varName value CACHE <type> "" [FORCE])   # 在 CMakeLists.txt 內設定
```

```bash
cmake -D varName:type=value ...              # 執行 cmake 時用 -D 傳入
```

- 取值：`$CACHE{varName}`。
- 與 normal variable 的差別：
  - normal variable：**每次**執行 `cmake` 都重新初始化。
  - cache variable：**只有第一次**執行 `cmake` 才初始化，之後不再更新。
- 設計目的：作為專案的**預設值**。別人把你的專案引入自己的專案時，可用 normal variable 覆蓋；同名時 normal 會蓋過 cache（除非用 `$CACHE{}` 取出 cache 版本）。
- 要更新 cache variable 的做法：
  - `FORCE` 選項：可強制更新，但違背「cache 作為預設值」的設計理念，不建議常用。
  - `--fresh`：`cmake -S <source-dir> -B <build-dir> --fresh`，重新跑一遍不沿用舊 cache（補充：此選項需 CMake 3.24 以上）。

### 4. Environment variables（環境變數）

使用機會較少，基本用法：

```cmake
set(ENV{PATH} "$ENV{PATH}:/path/to/something")   # 設定（在原 PATH 後面追加）
message("$ENV{PATH}")                            # 取值
```

> [!bug] 原文疑似筆誤
> 原文範例寫成 `"ENV{PATH}:..."`，少了 `$`，上面已修正為 `"$ENV{PATH}:..."`。

## 該用哪一種？（依設計初衷整理）

- Normal variable：在單次 `cmake` 執行期間暫存值，下次執行就恢復。
- Cache variable：提供可調整的預設值，使用者可在 configure 時用 `-D` 自訂。
- Environment variable：與外部環境互動時才用，通常不是主要選項。
- 多數情況用 normal 與 cache 就夠了。

## 關聯筆記

- 下一篇會用到本篇觀念：[[CMake30天_Day05_Functions與Modules]]
- Day 9 專案會實際使用這些路徑變數：[[CMake30天_Day09_第一個CMake專案]]
