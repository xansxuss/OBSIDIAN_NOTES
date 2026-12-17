---
title: CMake30天 Day 29 Windows Installer
source: https://ithelp.ithome.com.tw/articles/10330861
author: erichung0404
published: 2023-09-29
created: 2026-11-04
description: 在 Day 28 產出 Main.exe 之後，用 CPack 的 NSIS generator 打包成有傳統安裝介面的 Windows 安裝檔。
categorization: foundation/build_system/cross_compile
tags:
  - CMake
  - CPack
  - NSIS
  - Windows-installer
  - cross-compile
  - ithome-ironman
---

# CMake30天 Day 29 Windows Installer

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day28_CrossCompileWindowsBinaries]]｜下一篇：[[CMake30天_Day30_RealWorldExample_PyTorch]]

## 本日目標

Day 28 已 cross compile 出 `Main.exe` 並確認能在 Windows 執行（見 [[CMake30天_Day28_CrossCompileWindowsBinaries]]）。但 Day 22 示範的 TXZ 只是壓縮檔，沒有「安裝介面」。今天改用 **Windows 用的 installer** 打包（打包基礎見 [[CMake30天_Day22_打包我的Project]]）。

- 為節省重 build cross compiler 的時間，作者事先把 toolchain 放到雲端；若要重現，需重 build 一版 `x86_64-w64-mingw32` toolchain（見 [[CMake30天_Day27_CrossCompile行前準備]]）。

## 用 NSIS 打包

- 修改 Day 22 的 `packaging/CMakeLists.txt`，加上 NSIS 專用的 CPack 設定；詳細選項見 CMake 官方 CPack NSIS 文件。
- 然後直接用 `cpack` 指定 generator：

```bash
cpack -G NSIS        # -G 覆寫 CPACK_GENERATOR，產生 NSIS 安裝檔
```

- 補充（非原文）：CPack NSIS 常用變數例如 `CPACK_NSIS_INSTALL_ROOT`（預設安裝根目錄）、`CPACK_NSIS_MUI_ICON`（安裝程式圖示）、`CPACK_NSIS_MODIFY_PATH`（是否讓使用者選擇加入系統 `PATH`）、`CPACK_NSIS_DISPLAY_NAME`（出現在控制台「應用程式與功能」的名稱）；NSIS generator 在 CMake 3.22 之後要求 NSIS 3.03 以上。

## 結果

- 產生 installer 後下載到 Windows 安裝，會看到熟悉的傳統安裝精靈。
- 安裝完成後可在安裝路徑找到 `Main.exe`。
- 由於沒有特別設定，安裝後的目錄結構仍依 **FHS** 架構（`bin/`、`include/`、`lib/`）。

## 與你的筆記的關聯

- 想看更多 cross compile 與打包整合，可對照 [[cross_compile/_index|cross_compile]]。
- 下一篇（最後一篇）以 PyTorch 為例看大型 CMake 專案：[[CMake30天_Day30_RealWorldExample_PyTorch]]。
