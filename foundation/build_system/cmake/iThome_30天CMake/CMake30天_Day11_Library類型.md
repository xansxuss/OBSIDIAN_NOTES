---
title: CMake30天 Day 11 Library 類型
source: https://ithelp.ithome.com.tw/articles/10317010
author: erichung0404
published: 2023-09-11
created: 2026-11-04
description: 介紹 static、shared、object、module、interface 各類 library 的差異，並以 Link Seams 說明如何用 library 層級的依賴注入方便測試。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - library
  - static-library
  - shared-library
  - link-seams
  - ithome-ironman
---

# CMake30天 Day 11 Library 類型

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day10_BuildBasics]]｜下一篇：[[CMake30天_Day12_寫出我的第一個Library]]

## 本日範圍

- 回顧 Day 8（[[CMake30天_Day08_Target類型]]）的 library 類型，今天講 Normal、Object、Interface 與 Link Seams。
- Imported、Alias libraries 留到 Day 14。
- 範例專案依 library 類型分資料夾：`src/lib/{object,module,shared,static}/`，header 放 `src/include/<類型>/`。

## Normal Libraries

```cmake
add_library(targetName
  [STATIC | SHARED | MODULE]
  [EXCLUDE_FROM_ALL]
  source1 [source2 ...]
)
```

- **一定要寫類型關鍵字**：不寫的話，CMake 會依 directory scope 的 `BUILD_SHARED_LIBS` 決定（預設 STATIC），有點危險。

### Static Library

- 是 object files（`*.o`）的集合；build 時由 archiver（如 `ar`）打包成 `.a`。
- 在 CMake 只需寫 target 名稱，link 時 CMake 會自動轉成實際檔名（例如 `libMyApp_Static.a`）。
- link 它的 executable 或 shared library，compiler 會把需要的 symbols 直接塞進去，所以**產出檔案變大**。
- 好處：執行期間不再需要它，也就不用安裝。

```cmake
add_library(MyApp_Static STATIC static.cpp)
```

### Shared Library

- link 時不把 symbols 塞進 binary，而是**執行時才動態**去 `.dynsym` 找 symbols。
- 不同 binaries 可共用同一份，省空間。
- 查看 symbols：`nm` 較單純，只看 symbol 名稱、位址、類型；`readelf` 能看整個 `.so` 的結構（sections、program headers、入口點等），較適合看底層結構。

```cmake
add_library(MyApp_Shared SHARED shared.cpp)
```

### Module Library

- 同樣 build 出 `.so`，但是**程式的 plugin，不被 link**。
- runtime 用 `dlopen` 取得 handle，再用 `dlsym` 取得 symbols。

```cmake
add_library(MyApp_Module MODULE module.cpp)
```

## Object Library

```cmake
add_library(<name> OBJECT [<source>...])
```

- 只產出 `.o`，沒有經過 archiver 或 linker，所以**嚴格說不是 library**。
- 要 link 它，需用 generator expression：`$<TARGET_OBJECTS:MyApp_Object>`。
- 作者建議仍優先使用 static library，這裡只是示範。

## Interface Library

```cmake
add_library(<name> INTERFACE)
```

- 本身不會被 compile，是 CMake 的抽象，單純表達 target 間的依賴。
- 其 properties 可被 link 它的 targets **繼承**。
- 常用於 header-only library，或當作對外介面把實作隱藏，Link Seams 就是例子。

## Link Seams（library 層級的依賴注入）

### 問題

- CMake 發現 target A 需要 target B，會先 build B，這就是 CMake 3.0 target-centered 的核心（見 Day 8）。
- 依賴關係可畫成 dependency tree，例如 `Exe1 <- Middle <- Seam`。
- 想對 Middle 做 unit test，需要把 Seam mock 掉；用 build type 決定 link 哪個版本（例如 Debug 改 link `SeamStub`）在只有一個 executable 時可行，但有多個 executable 各自需要不同 Seam 實作時就不適用（build type 見 [[CMake30天_Day06_Generators]]）。

### 解法

- 把 Seam 拆成**沒有實作的 `SeamIface`** 和**實作它的 `SeamImpl`**。
- Middle 只 link `SeamIface`；`SeamImpl` 留給 dependency tree 頂端的 executable 去 link。
- 測試時，executable 改 link `SeamStub`（實作同一個 `SeamIface`）即可，不用動 Middle。
- 這就是 library 層級的 **dependency injection (DI)**。

### 簡化重複的 link 寫法

- 每個 `Exe#` 都要寫一次 `target_link_libraries(Exe# ... SeamImpl)`，很麻煩。
- 設定 `INTERFACE_LINK_LIBRARIES_DIRECT`：設定了該 property 的 target 會把該 library 的 object files 一路傳給 link dependency 上層的所有 libraries。
- 注意設定它的 target **自己並不會 link** 該 library，所以 Middle 的檔案大小也能小一點。
- 實作範例見 [[CMake30天_Day12_寫出我的第一個Library]]。

## 小結

- 好習慣：`add_library` 一定寫類型關鍵字。
- 優先用 static、shared；object、module 有特定用途才用。
- 需要抽象依賴、方便測試時，用 interface library 做 Link Seams。
