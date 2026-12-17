---
title: CMake30天 Day 08 Target 類型
source: https://ithelp.ithome.com.tw/articles/10316053
author: erichung0404
published: 2023-09-08
created: 2026-11-04
description: 介紹 CMake 的 property 與各種 scope，並整理 target 的類型（executable、library、imported、exported、custom target）。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - target
  - property
  - library
  - add_custom_target
  - ithome-ironman
---

# CMake30天 Day 08 Target 類型

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day07_如何Debug]]｜下一篇：[[CMake30天_Day09_第一個CMake專案]]

> [!note] 完整度
> 本篇是概念介紹，沒有 Colab。部分條列在擷取時有遺漏，已依原文脈絡整理，各項細節會在後續對應天數實作。

## 為什麼 Target 重要

- target 是 CMake 的核心：依賴管理、測試、安裝、打包都以 target 為中心，可事半功倍並減少不預期錯誤。
- CMake 3.0 起建議**以 target 為中心**設定 properties，而不是從 global scope、directory scope 繼承。

## Properties（屬性）

- property 是用來控制 CMake configure、build 行為的變數。
- 執行 `cmake` 時會自動建立一些 scope（可視為物件，各有自己的 properties）：
  - Global scope
  - Directory scope
  - Source scope
  - Target scope
  - Cache variable scope
- 下層某些 property 的預設值會從外層取得（例如 target 會用 directory 的 property 初始化），但這樣太隱晦，建議明確寫出來。

### 設定與取得

```cmake
set_property(<entitySpecific> [APPEND | APPEND_STRING]
  PROPERTY propertyName values...)
# entitySpecific 可為 GLOBAL / DIRECTORY [dir] / TARGET targets... /
#                      SOURCE sources... / INSTALL files... / TEST tests... / CACHE vars...
```

- `APPEND` 會把值以 `;` 合併成 List，`APPEND_STRING` 則直接串成字串。
- 自訂 property 建議用專案名稱作 prefix，例如 `MYPROJ_CUSTOM_PROP`。
- 取值用 `get_property(resultVar <entitySpecific> PROPERTY propertyName)`；`VARIABLE` 這個 entity 比較特別，要取的變數名稱是接在 `PROPERTY` 後面的 `propertyName`。
- `define_property()` 只定義 property（如何初始化、繼承），不給值；`BRIEF_DOCS`、`FULL_DOCS` 在 CMake 3.22 以前是必填，3.23 起可用 `INITIALIZE_FROM_VARIABLE`（只能用在 TARGET property，且變數名稱不能以 `CMAKE_` 或 `_CMAKE_` 開頭）。
- 若該 scope 有專屬指令，優先用專屬指令，不要用 `set_property()`。

### 各 scope 的 property

| Scope | 重點 | 指令 |
|---|---|---|
| Global | 最外層，控制 build tool 行為、專案架構、提供 build-level 資訊 | `get_cmake_property(resultVar property)` |
| Directory | 處理到含 `CMakeLists.txt` 的資料夾時初始化，會影響 target property | `set_directory_properties()`、`get_directory_property()` |
| Source | 單一 source file 的屬性；**不建議使用**，容易讓 build 效能變差 | `set_source_files_properties()`、`get_source_file_property()` |
| Target | 最重要，見下表 | 專用指令（見下） |
| Cache variable | 只給 IDE 顯示用，本系列不介紹 | - |

- Global 的 pseudo properties 可取得變數清單、`COMMANDS`、`MACROS`、install components 清單等。

### 常見 Target 專用指令

| 指令 | 用途 |
|---|---|
| `target_link_libraries` | 要 link 的 libraries |
| `target_link_options` | 給 linker 的 options |
| `target_include_directories` | include 路徑，通常放該 target 的 headers |
| `target_compile_options` | 給 compiler 的 options |
| `target_compile_definitions` | 給 compiler 的 definitions |
| `target_sources` | 通常是給 IDE 顯示 header files 才用 |

## Target 是什麼

- 嚴格來說，target scope 不屬於上述任何一層，它橫跨所有路徑，只是部分 property 會以 directory property 當預設值。
- target 就是「要 build 的最終目標」。

## Target 的類型

### Executable

```cmake
add_executable(targetName [WIN32] [MACOSX_BUNDLE] source1 [source2 ...])
```

- 不給選項時，Linux 上預設產生 ELF。
- `WIN32`：在 Windows 產生 GUI app，進入點變成 `WinMain()`，link 時自動帶 `/SUBSYSTEM:WINDOWS`，其他平台忽略。
- `MACOSX_BUNDLE`：名稱有點誤導，所有 Apple 平台（macOS、iOS 等）都適用，會產生 app bundle。
- CMake 預設有 `ALL` target（Xcode 則是 `ALL_BUILD`）會 build 所有資料夾的目標，可用 `EXCLUDE_FROM_ALL` 排除。
- 也可建立 alias（`add_executable(<name> ALIAS <target>)`），Day 11 介紹。

### Normal Libraries

```cmake
add_library(<name> [STATIC | SHARED | MODULE] ...)
```

| 類型 | 特性 | 副檔名 |
|---|---|---|
| Shared | symbols 被其他 target 共用 | Unix `.so`；Windows `.dll` 加對應 `.lib` |
| Static | symbols 加進 link 它的 target | Unix `.a`；Windows `.lib` |
| Module | 當 plugin，不被 link，而是 runtime 載入（如 Linux 的 `dlopen()`） | - |

### Object Libraries

- 嚴格說不算 library，只是一堆 object files 的集合；CMake 3.12 前還不能被 link。
- 除非必要不建議用：容易混淆，且 object files 有重複 symbol 會導致 link failed（link 其他類型的 library 時，linker 遇到重複 symbol 會採用第一個）。
- 能用 static library 就用 static library。

### Imported Libraries

```cmake
add_library(<name> <type> IMPORTED [GLOBAL])
```

- 把外部 library 納入 CMake 已知的 target，之後就能用 `target_link_libraries(<name>)` 找到。

### Alias Libraries

```cmake
add_library(<name> ALIAS <target>)
```

- 給 target 取綽號，link 綽號與 link 本名效果相同，適合提供相容性。

### Imported Targets（Day 19 詳述）

- 比 imported libraries 更通用，涵蓋外部套件（如 GTest）。
- 套件有提供 `*Config.cmake`，用 `find_package()`：

```cmake
find_package(YourLibrary REQUIRED)
add_executable(MyApp main.cpp)
target_link_libraries(MyApp PRIVATE YourLibrary::YourLibrary)
```

- 套件有提供 `*.pc`，用 `pkg_check_modules()`（或 `pkg_search_modules()`）：

```cmake
find_package(PkgConfig REQUIRED)
pkg_check_modules(YOURLIB REQUIRED YourLibrary)
add_executable(MyApp main.cpp)
target_link_libraries(MyApp ${YOURLIB_LIBRARIES})
```

- 也可用更進階的 `FetchContent` module。

### Exported Targets（Day 20～23 詳述）

- 與 imported 對應，角色從「使用者」變成「套件提供者」。
- 使用者可能用不同方式引入，所以提供者要準備對應檔案：
  - `find_package()` 需要 `MyLibraryConfig.cmake`
  - `pkg_check_modules()` 需要 `MyLibrary.pc`
  - 從 GitHub 直接拉則需要特定專案架構
- 與你的 CMake 配置慣例直接相關，之後整理到 install、export 章節時可對照 [[cmake_install]]。

### Custom Targets

```cmake
add_custom_target(Name [ALL] [command1 [args1...]]
  [COMMAND command2 [args2...]]
  [DEPENDS depends1...]
  [BYPRODUCTS [files...]]
  [COMMENT comment]
  [USES_TERMINAL]
  [JOB_POOL poolName]
  [SOURCES source1 [source2...]])
```

- 抽象 target，可在 build 階段介入流程：只要有人 depend 它，底下的 command 就會優先執行。

| 選項 | 重點 |
|---|---|
| `ALL` | 讓 `ALL` / `all` target depend 這個 custom target |
| `COMMAND` | 可執行系統 script、executable，或 CMake 產生的 executable target（build 時會自動轉成對應路徑，所以不要寫死路徑） |
| `DEPENDS` | 通常只對 files 使用，且要用絕對路徑；依賴其他類型 target 用 `add_dependencies()` |
| `VERBATIM` | 懷疑需要 escape 就加，避免依賴 shell 特性（變數代換、重新導向等），也不要自己 escape |
| `WORKING_DIRECTORY` | 預設是 binary directory，相對路徑也相對於它 |
| `BYPRODUCTS` | 隨 custom target 指令產生的檔案，CMake 會標成 `GENERATED` 以追蹤相依（CMake 3.20 起建議用它） |
| `COMMENT` | 執行前印出訊息 |
| `USES_TERMINAL` | 直接存取 console，互動式輸入很有用；Ninja 會放進 console job pool |
| `JOB_POOL` | 丟給任意 job pool，只對有此功能的 build tool（如 Ninja）有效，與 `USES_TERMINAL` 擇一 |
| `SOURCES` | 讓 IDE 列出檔案，例如建一個 dummy custom target 僅為顯示檔案 |

```cmake
add_executable(Hasher hasher.cpp)
add_library(MyLib api.cpp)
add_custom_target(RunHasher ALL
  COMMAND Hasher $<TARGET_FILE:MyLib>   # 以 generator expression 取得 library 的實際路徑
  VERBATIM)
```

- executable target 被 custom target 使用時，CMake 會自動建立 dependency，先 build 好才執行。
- 可建立 dependency 的 generator expressions：`$<TARGET_FILE:…>`、`$<TARGET_PDB_FILE:…>`。
- 原文有一個選項標示「不建議使用，建議改用 `add_custom_command()`」，但擷取時遺漏了選項名稱，需對照原文確認。

## 小結

- 設定一律優先以 target 為單位，scope 關鍵字見 [[CMake30天_Day10_BuildBasics]]。
- 先備觀念：scope 見 [[CMake30天_Day05_Functions與Modules]]。
