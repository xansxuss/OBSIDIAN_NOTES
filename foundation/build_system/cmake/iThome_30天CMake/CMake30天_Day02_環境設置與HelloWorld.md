---
title: CMake30天 Day 02 環境設置與 Hello World
source: https://ithelp.ithome.com.tw/articles/10314565
author: erichung0404
published: 2023-09-02
created: 2026-11-04
description: 用 make 建出第一支 Hello World，並說明為什麼 Linux 執行檔無法直接在 Windows 執行，引出 Cross Compile 與 CMake 的必要性。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - GNU-Make
  - Makefile
  - compile
  - cross-compile
  - ithome-ironman
---

# CMake30天 Day 02 環境設置與 Hello World

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day01_前言]]｜下一篇：[[CMake30天_Day03_CMake介紹]]

## 本日重點

1. 練習環境：Google Colab。
2. 用 `make` 建出第一支 Hello World。
3. 理解 compile 的各階段，以及 Linux 程式為何不能直接在 Windows 跑。
4. 結論：想跨平台，就需要 Cross Compile，也就是需要 CMake。

## 練習環境

- 系列提供 Google Colab，避免每個人環境、版本不一致。
- 若用 Docker、VM 或自己的電腦（macOS、Windows），要確保環境與 Colab 一致。
- 之後每篇的 Colab 連結都放在「本日內容」最後。

## Hello World 與 make

原文範例（`main.cpp`）：

```cpp
#include <iostream>   // 引入標準輸出串流的標頭檔

int main() {
  std::cout << "Hello World!" << std::endl;  // 印出訊息到 terminal
  return 0;                                  // 回傳 0 代表正常結束
}
```

- 執行 `make main` 就會產生執行檔 `main`，用 `./main` 執行即可看到輸出。
- `make` 是依照 Makefile 的規則，從 source file 產生執行檔等非原始碼檔案的工具。

### Makefile 範例與說明

```makefile
CXX = g++                    # 指定 C++ compiler
CXXFLAGS = -Wall -Wextra     # 開啟額外警告

main: main.cpp               # target: 相依檔案
	$(CXX) $(CXXFLAGS) -o $@ $<
```

- `main: main.cpp`：target 是 `main`，依賴 `main.cpp`；依賴檔案改動時才會重新 build。
- `$@` 代表 target 名稱（`main`），`$<` 代表第一個相依檔案（`main.cpp`）。
- 指令行前面必須是 Tab，不能用空白。
- 下 `make` 時會在同層找名為 `Makefile` 的檔案，也可用 `make -f <檔名>` 指定。
- 本系列不教 Makefile 寫法，看過即可。相關主題見 [[make_reference|Make]]。

## 什麼是 Compile

- 一般說的 compile 常涵蓋「source code 到 binary」整個流程，本系列統一稱為 **build**。
- build 由多個工具接力完成：
  - preprocessor（前置處理器）
  - compiler（編譯器，例如 `g++`）
  - assembler（組譯器）
  - linker（連結器）
- 產生的 binary 是依 processor architecture 而定，且會被 CPU 讀進去執行。

## 為什麼 Linux 程式不能直接在 Windows 執行

- 原文的說法：Linux 與 Windows、macOS 的環境不相容，彼此「看不懂」對方的程式。
- 解法（不考慮虛擬環境）：**在目標平台用該平台的開發工具重新 build**，例如 Windows 用 Visual Studio。
- 補充（非原文）：除了 CPU 架構，執行檔格式（Linux 的 ELF、Windows 的 PE）與作業系統 API 也不同，這也是不能直接跑的原因。

## 手動跨平台有多麻煩

1. 在 Linux 開發程式。
2. 用 `make` build 出 binary。
3. 把 source files 搬到 Windows。
4. 下載 Windows 版的 make（GnuWin32）。
5. 用它再 build 一次。

- 有幾個平台就要重複第 3～5 步；Apple 平台還要學 Xcode。
- 對開發者是要學的東西太多，對公司是要招的人太多。
- 因此需要 [[cross_compile/_index|cross_compile]]，也就是需要 CMake。

## 與後續內容的關聯

- Generator 與 toolchain 的概念從 [[CMake30天_Day03_CMake介紹]] 開始鋪陳。
