---
title: CMake30天 Day 07 如何 Debug
source: https://ithelp.ithome.com.tw/articles/10315729
author: erichung0404
published: 2023-09-07
created: 2026-11-04
description: 整理除錯 CMakeLists.txt 的方法，包含 message log level、縮排與 context、variable_watch 以及 configure 階段的 profiling。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - debug
  - message
  - variable_watch
  - profiling
  - ithome-ironman
---

# CMake30天 Day 07 如何 Debug

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day06_Generators]]｜下一篇：[[CMake30天_Day08_Target類型]]

## 本日重點

CMake 沒有互動式 debugger（見補充），主要靠 `message()` 輸出狀態，再搭配縮排、context、變數追蹤與 profiling。

## 1. `message()` 與 Log Level

```cmake
message([mode] msg1 [msg2]...)
```

由嚴重到輕微：

| mode | 說明 |
|---|---|
| `FATAL_ERROR` | 立即終止 |
| `WARNING` | 不終止 |
| `DEPRECATION` | 依 `CMAKE_ERROR_DEPRECATED`（true 時等同 FATAL_ERROR）、`CMAKE_WARNING_DEPRECATED`（true 時等同 WARNING）決定；兩者都沒設，CMake 3.5 前不印 |
| `STATUS` | 整個程式的狀態 |
| `VERBOSE` | 處理進度，比 STATUS 細 |
| `DEBUG` | 實作細節，給 CMakeLists.txt 作者看 |
| `TRACE` | 開發 debug 用，不建議留在程式碼裡 |

- `STATUS` 以下輸出到 stdout，其餘到 stderr。未過濾時預設印 `STATUS` 以上。
- **不建議使用**：
  - `SEND_ERROR`：configure 結束後才停止，generate 階段不再執行，容易讓人困惑。
  - `AUTHOR_WARNING`：通常是 CMake 自己內部用，需開 developer warnings 才看得到，可用 `-Wno-dev` 關掉。
  - `NOTICE`：輸出到 stderr，但語意偏 info，與 error message 的情境不符。

### 依 log level 過濾

```bash
cmake --log-level=VERBOSE -S <src-dir>                 # 命令列旗標
cmake -DCMAKE_MESSAGE_LOG_LEVEL=VERBOSE -S <src-dir>   # 或用 cache variable
```

- 例如設成 `WARNING` 就不會印出 `STATUS` 等級的訊息。

## 2. 縮排：`CMAKE_MESSAGE_INDENT`

```cmake
function(foo1)
  list(APPEND CMAKE_MESSAGE_INDENT "  ")          # 進入 function 時加一層縮排
  message("${CMAKE_CURRENT_FUNCTION}")             # 印出目前 function 名稱
endfunction()
```

- 在 function 內修改很方便：function 有自己的 variable scope（見 [[CMake30天_Day05_Functions與Modules]]），離開時縮排自動還原，不影響外層。
- 巢狀呼叫（foo3 → foo2 → foo1）時，輸出會依層級逐層縮排。

## 3. Message Context：`CMAKE_MESSAGE_CONTEXT`

- 在訊息前加上 `[<context>]`，多資料夾或多 module 專案能快速分辨 log 來源。
- 建議在最上層 `CMakeLists.txt` 的 `project()` **之前**設定，連 compiler 檢查訊息也能帶 context。

```cmake
cmake_minimum_required(VERSION 3.27)
list(APPEND CMAKE_MESSAGE_CONTEXT ItHome2023)   # 必須在 project() 之前
project(ItHome2023)

add_subdirectory(foo)   # foo/CMakeLists.txt 內 list(APPEND CMAKE_MESSAGE_CONTEXT foo)
add_subdirectory(bar)
```

```bash
cmake --log-context -S ../src      # 需加 --log-context 才會顯示
```

- 輸出會變成 `[ItHome2023.foo] foo`、`[ItHome2023.bar] bar` 這種階層格式。

### 補充：`project()` 做了什麼

- 設定 `PROJECT_SOURCE_DIR`、`PROJECT_BINARY_DIR`、`PROJECT_IS_TOP_LEVEL` 等變數（含 `<PROJECT-NAME>_...` 版本）。
- 檢查當前系統的 compiler、linker 能否使用。
- 詳細留待 Day 9：[[CMake30天_Day09_第一個CMake專案]]。

## 4. 檢查狀態：`message(CHECK_*)`

```cmake
message(CHECK_START "Checking things")    # 開始
message(CHECK_PASS "ok")                  # 通過
message(CHECK_FAIL "failed")              # 失敗
```

- `CHECK_PASS`、`CHECK_FAIL` 會先重複 `CHECK_START` 的訊息，最後才接 `- <訊息>`。
- 可巢狀使用，搭配 `CMAKE_MESSAGE_INDENT` 縮排，用 `list(POP_BACK CMAKE_MESSAGE_INDENT)` 還原一層。

## 5. 上色：`CMAKE_COLOR_DIAGNOSTICS`

```bash
cmake -DCMAKE_COLOR_DIAGNOSTICS:BOOL=ON -S <src-dir>
```

- 這其實是 compiler 的功能，CMake 只是用變數去控制（呼應「CMake 是 build tool 的管理工具」）。compiler 不支援就沒效果。

> [!bug] 原文疑似筆誤
> 原文寫成 `CMAKE_COLOR_DIAGNOSITICS`（拼錯），正確是 `CMAKE_COLOR_DIAGNOSTICS`。

## 6. 追蹤變數：`variable_watch()`

```cmake
variable_watch(<variable> [<command>])
```

- 找出「誰讀了、誰改了」某個變數。通常只用 `variable_watch(<variable>)` 即可，很少加 command。
- 若指定 command（必須是 CMake function），會收到：`variable`、`access`、`value`、`current_list_file`、`stack`。
- `access` 的類型：`READ_ACCESS`、`UNKNOWN_READ_ACCESS`、`MODIFIED_ACCESS`、`UNKNOWN_MODIFIED_ACCESS`、`REMOVED_ACCESS`（`UNKNOWN_` 只在操作未定義變數時出現）。
- 輸出很占版面，**僅限開發時使用**，debug 完要刪掉。

## 7. Configure 階段 profiling

```bash
cmake --profiling-output=prof-test.json \
      --profiling-format=google-trace \
      -S ../src -B .
```

- 目前 `--profiling-format` 只支援 `google-trace`，輸出建議用 `.json` 副檔名。
- 用 Chrome 開 `chrome://tracing` 載入結果（也可用 Qt Creator 等 IDE）。
- `try_compile()`、`execute_process()` 常占大宗，但那是 CMake 內部指令，應往上看 call stack，找出是誰頻繁觸發它們。
- 加速方法見 Day 24。

## 補充（非原文）

- CMake 社群也有人表示沒有互動式 debugger，實務上就是 `message()` 輸出變數與流程。
- 其他可搭配的旗標：`--trace`、`--debug-output`（可參考 [[cmake_reference]]）。
