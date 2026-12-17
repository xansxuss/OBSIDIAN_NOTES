---
title: CMake30天 Day 27 Cross Compile 行前準備
source: https://ithelp.ithome.com.tw/articles/10329511
author: erichung0404
published: 2023-09-27
created: 2026-11-04
description: 說明 toolchain 是一串彼此依賴的工具，並以 crosstool-NG 示範設定、下載與 build 出 x86_64-ubuntu16.04-linux-gnu 交叉工具鏈，同時解說 toolchain directory 與 sysroot 結構。
categorization: foundation/build_system/cross_compile
tags:
  - CMake
  - cross-compile
  - toolchain
  - crosstool-NG
  - sysroot
  - ithome-ironman
---

# CMake30天 Day 27 Cross Compile 行前準備

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day26_Ninja]]｜下一篇：[[CMake30天_Day28_CrossCompileWindowsBinaries]]

> [!note] 完整度
> 原文擷取遺漏了部分段落標題與說明文字（例如各步驟的小標），下面依指令順序整理。

## Toolchain 是什麼

- 就像名字一樣，是**一串 tools 把彼此的 input、output 串起來**，最終產生目標平台的 binary。
- 後面的工具 depends 前面的工具，最後變成「一大串肉粽」，也就是 toolchain 所需的 **cross compiler**。
- 從 **2-pass compiler** 開始就是 platform-dependent。
- 為了 cross compile，要釐清依賴鏈：不同平台需要哪些工具、這些工具又 depends 哪些工具。
- 好在已有 **crosstool-NG** 處理這些事：它提供許多平台的 config，讓我們依 config build 出不同平台的 cross toolchain。範例以 `x86_64-ubuntu16.04-linux-gnu` 為例。
- 與 [[cross_compile/_index|cross_compile]] 既有筆記對照：toolchain file 在 CMake 的角色見 [[CMake30天_Day03_CMake介紹]]。

## 安裝 crosstool-NG

```bash
wget http://crosstool-ng.org/download/crosstool-ng/crosstool-ng-1.25.0.tar.xz
tar xf crosstool-ng-1.25.0.tar.xz

# 需要的相依套件，才能正常設定
apt-get install -y libtool-bin libtool-doc help2man gperf bison flex texinfo gawk

cd crosstool-ng-1.25.0
./configure --prefix=/usr/local
make && sudo make install
ct-ng --version
```

## 設定 Toolchain

- 兩種方法：GUI（`ct-ng menuconfig`，Linux-kernel style，適合想客製的人）與 CLI。Colab 不方便用 GUI，所以用 CLI。
- `ct-ng list-samples` 列出 `samples/` 底下的各 toolchain config；標記含義：G（Global）、L（Local）、X（EXPERIMENTAL）、B（BROKEN）、O（OBSOLETE）。
- 每個 toolchain 資料夾下有 `crosstool.config`，把目標 config 複製成 `.config`：

```bash
cp samples/x86_64-ubuntu16.04-linux-gnu/crosstool.config .config
yes "" | ct-ng oldconfig        # yes 直接套用所有預設值
ct-ng show-config               # 確認設定成功
```

- `x86_64-ubuntu16.04-linux-gnu` 稱為 **target tuple**，格式為 `<arch>[<endian>][-<vendor>]-<kernel>[-<os>]`。
- `show-config` 會顯示：Languages（C、C++）、OS（linux-4.4.302）、Binutils（2.38）、Compiler（gcc-11.2.0）、C library（glibc-2.23）等。

## Build Toolchain

```bash
ct-ng source        # 先確認依賴能正常下載
ct-ng build         # 整條 toolchain 都要 build，耗時
```

- 已知問題：下載 zlib 有 bug（crosstool-ng#1337），workaround 是手動下載 tarball 放進 `.build/tarballs/`：

```bash
wget https://zlib.net/fossils/zlib-1.2.12.tar.gz
cp zlib-1.2.12.tar.gz .build/tarballs/
```

- 因為在 Colab 以 root 執行，需額外在 `.config` 加上：

```bash
printf 'CT_EXPERIMENTAL=y\nCT_ALLOW_BUILD_AS_ROOT=y\nCT_ALLOW_BUILD_AS_ROOT_SURE=y' >> .config
```

- 並清除環境變數 `LD_LIBRARY_PATH` 與 `LIBRARY_PATH`（Python 內可用 `os.environ` 刪除）。
- build 過程會依序處理：下載 tarballs（linux、ncurses、libiconv、gettext、glibc…）→ 解壓與 patch → 為 build 與 host 安裝 ncurses、zlib、GMP、MPFR、ISL、MPC… → 最終產生 cross compiler。

## 產出結構

build 完在 `~/x-tools` 底下看到 `x86_64-ubuntu16.04-linux-gnu`，裡面還有一層同名資料夾，兩層意義不同：

| 層級 | 內容 |
|---|---|
| 外層（**Toolchain Directory**） | 當前系統與目標系統的中介（cross build）。`bin/` 內有產生目標 binary 所需的 cross toolchain，例如 `x86_64-ubuntu16.04-linux-gnu-gcc`、`-g++`、`-ld`、`-ar`、`-objdump`、`-readelf`、`-strip` 等 |
| 內層（同名資料夾） | 目標系統的 headers 與 libraries，給 cross compiler 使用，且與 toolchain 資料夾分開以免被污染；含 `bin/`、`include/`、`lib/`、`lib64/`、`sysroot/`、`debug-root/` |

- 所有 cross tools 都帶 target tuple 前綴，例如 `x86_64-ubuntu16.04-linux-gnu-gcc`。

## 下一步

- 準備完成，開始在 Linux cross compile Windows binary：[[CMake30天_Day28_CrossCompileWindowsBinaries]]。
