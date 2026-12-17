---
title: CMake30天 Day 16 管理 Library 版本
source: https://ithelp.ithome.com.tw/articles/10319283
author: erichung0404
published: 2023-09-16
created: 2026-11-04
description: 說明 shared library 的 VERSION、SOVERSION 與 symlink 機制，以及用 COMPATIBLE_INTERFACE 屬性在 configure 階段檢查 library 相容性。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - SOVERSION
  - shared-library
  - versioning
  - COMPATIBLE_INTERFACE
  - ithome-ironman
---

# CMake30天 Day 16 管理 Library 版本

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day15_加入OpenSourceLibrary]]｜下一篇：[[CMake30天_Day17_什麼是Symbols]]

## 本日脈絡

Day 11～13 學會寫各種 library，Day 14、15 學會引入外部套件，今天補上最重要的一塊：**管理 library 版本**，並稍微帶過 link 時要注意的地方。

## Shared Library Versioning

- Unix 上 shared library 檔名通常是 `<libname>.so`，但系統裡的 `.so` 大多只是 **symlink**，例如 `libgdal.so -> libgdal.so.30.0.3`。
- runtime 時 dynamic linker（`ld.so`）依 symlink 找到真正版本。好處：link 時只需寫 library 名稱，只要 API 版本沒變，即使內部函式改動也能向後相容。
- 因此建議替 library 設定 target properties `VERSION` 與 `SOVERSION`。

### Version 與 SO version

| 名稱 | 說明 |
|---|---|
| Version | 完整版本 `[major[.minor[.patch]]]` |
| major | 有 API 改動（breaking change）才增加 |
| minor | 新增或修改功能但向後相容 |
| patch | 不影響 spec 行為的修正，如 bug fix |
| SO version | 通常是 major，且是一個 symlink，指向同 major 底下最新版本 |

範例輸出（build directory）：

```text
libMessage.so   -> libMessage.so.1        # 開發用，link 時找的名稱
libMessage.so.1 -> libMessage.so.1.0.0    # soname，runtime 找的名稱
libMessage.so.1.0.0                       # 真正的檔案
```

- dynamic linker 會從 soname 一路找到真正的檔案配置記憶體；有了 SO version，就不必常改 link 的 library 版本。

## Library Compatibility

- 另一個影響相容性的 target property：`COMPATIBLE_INTERFACE_<type> <value>`。
  - type：`BOOL`、`NUMBER_MAX`、`NUMBER_MIN`、`STRING`。
  - value：給定的變數名稱，可作為 compiler definitions 傳給 compiler。
- 該 property 會產生 `INTERFACE_<value>`，用來比較各 library 設定是否一致。
- 情境：`libA.so.1` 升到 `.2` 並提供相容選項（如 `IS_OLD` 預設 true）；若 `libB.a` 已改用新版並設 `IS_OLD=false`，同一個 binary 同時 link 兩者時，CMake 會發現設定不一致而報錯。

```cmake
add_library(Message SHARED message.cpp)
add_library(Util STATIC util.cpp)

set_target_properties(Message PROPERTIES
  VERSION 1.0.0                          # 完整版本
  SOVERSION 1                            # ABI 版本（soname）
  COMPATIBLE_INTERFACE_BOOL IS_TEST      # 宣告 IS_TEST 這個 BOOL 必須一致
  INTERFACE_IS_TEST TRUE
)
set_target_properties(Util PROPERTIES
  VERSION 1.0.0
  SOVERSION 1
  COMPATIBLE_INTERFACE_BOOL IS_TEST
  INTERFACE_IS_TEST FALSE                # 與 Message 相反，故意製造不一致
)
```

- 結果：configure 階段出現 `The INTERFACE_IS_TEST property of "Util" does not agree with the value of IS_TEST already determined for "Main"`，generate 失敗。
- 補充（非原文，CMake 論壇說法）：`VERSION` 偏向給人看，`SOVERSION` 才是 runtime 判斷相容性的依據；實際上它反映的是 **ABI** 相容，而不只是 API。

## 小結

- 設 `VERSION` 與 `SOVERSION`，讓使用者清楚知道版本，且方便升級。
- 用 `COMPATIBLE_INTERFACE_*` 在 configure 階段就抓出 library 間設定衝突。
- 下一篇用 `nm`、`readelf` 更深入看 binary：[[CMake30天_Day17_什麼是Symbols]]。
