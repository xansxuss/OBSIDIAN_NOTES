---
title: CUDA NVCC Ch04 - NVCC Command Options
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-compiler-driver-nvcc/index.html#nvcc-command-options
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: nvcc 全部命令列選項查閱表：路徑、階段、行為、階段選項傳遞、驅動器控制、GPU 程式碼產生、診斷、ptxas／nvlink 選項與環境變數
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvcc
  - command-options
  - ptxas
  - nvlink
  - nvidia
---

# 第 4 章 NVCC Command Options

> 官方章節：4. NVCC Command Options（4.1 記法、4.2 選項說明 4.2.1–4.2.9、4.3 環境變數）
> 索引：[[NVCC/_index|NVCC 索引]]
> 查速查表請看 [[CUDA-BestPractices-19-NvccCompilerSwitches]]；本章是「全選項」版本，節號與官方一致。

## 4.1 Command Option Types and Notation

- 每個選項都有**長名**（`--` 開頭）與**短名**（`-` 開頭），可互換。長名適合建置腳本，短名適合互動使用。
- 三種類型：**boolean**（無參數，如 `--verbose`）、**single value**（至多一次，如 `--output-file`）、**list**（可重複，如 `--include-path`）。
- 參數與選項名之間可用空白或 `=`；單字元短名（`-I`、`-l`、`-L`）可直接貼著值。
- list 選項的值可用逗號分隔、重複選項或兩者混用。

```bash
-o file
-o=file
-Idir1,dir2 -I=dir3 -I dir4,dir5   # 三種都合法，最後 5 個 include 路徑都生效
```

---

## 4.2.1 File and Path Specifications

| 節 | 長選項（短）| 說明 |
|----|-------------|------|
| 4.2.1.1 | `--output-file file` (`-o`) | 指定輸出檔名與位置 |
| 4.2.1.2 | `--objdir-as-tempdir` (`-objtemp`) | 中間檔放在目的檔所在目錄、編完刪除；只在 `-c`/`-dc`/`-dw` 有效。可讓目的檔中嵌入的中間檔名在多次編譯間不變（stdin 輸入不保證）。同目錄下用不同選項編同一檔（如 `-c` 與 `-c -ptx`）可能失敗或結果錯誤，應分開目錄 |
| 4.2.1.3 | `--pre-include file,...` (`-include`) | 前處理時預先 include 的標頭 |
| 4.2.1.4 | `--library library,...` (`-l`) | 連結用函式庫（不含副檔名），在 `--library-path` 搜尋 |
| 4.2.1.5 | `--define-macro def,...` (`-D`) | 定義巨集：`name` 或 `name=definition`（定義被換行字元截斷）|
| 4.2.1.6 | `--undefine-macro def,...` (`-U`) | 取消巨集定義 |
| 4.2.1.7 | `--include-path path,...` (`-I`) | include 搜尋路徑 |
| 4.2.1.8 | `--system-include path,...` (`-isystem`) | 系統 include 搜尋路徑 |
| 4.2.1.9 | `--library-path path,...` (`-L`) | 函式庫搜尋路徑 |
| 4.2.1.10 | `--output-directory directory` (`-odir`) | 輸出檔目錄；用於讓相依性產生步驟把規則目標寫在正確目錄 |
| 4.2.1.11 | `--dependency-output file` (`-MF`) | 相依性輸出檔；須同時指定 `-M` 或 `-MM` |
| 4.2.1.12 | `--generate-dependency-targets` (`-MP`) | 為每個相依檔加一個空目標（phony），避免舊相依檔被刪後 makefile 出錯；輸入檔本身不產生 phony 目標 |
| 4.2.1.13 | `--compiler-bindir directory` (`-ccbin`) | host compiler 所在目錄（也可含執行檔名）。在 Cygwin／MinGW 下可能需配合 drive prefix 選項 |
| 4.2.1.14 | `--allow-unsupported-compiler` (`-allow-unsupported-compiler`) | 關閉 host compiler 版本檢查，**後果自負**（編譯失敗或執行期錯誤）；macOS 無效 |
| 4.2.1.15 | `--archiver-binary executable` (`-arbin`) | `--lib` 建立靜態庫所用的 archiver 路徑 |
| 4.2.1.16 | `--cudart {none\|shared\|static}` (`-cudart`) | CUDA runtime 型態；**預設 static** |
| 4.2.1.17 | `--cudadevrt {none\|static}` (`-cudadevrt`) | device runtime 型態；**預設 static** |
| 4.2.1.18 | `--libdevice-directory directory` (`-ldir`) | libdevice 檔案目錄（位於 Toolkit 的 `nvvm/libdevice`）|
| 4.2.1.19 | `--target-directory string` (`-target-dir`) | targets 目錄下預設 include／library 路徑的子資料夾名稱 |

## 4.2.2 Options for Specifying the Compilation Phase

決定「編到哪一階段為止」。階段與預設輸出對照見 [[CUDA-NVCC-Ch02-CompilationPhases]] §2.4。

| 節 | 選項 | 說明 | 預設輸出 |
|----|------|------|----------|
| 4.2.2.1 | `--link` (`-link`) | 預設行為：編譯並連結所有輸入 | `a.out`／`a.exe` |
| 4.2.2.2 | `--lib` (`-lib`) | 把輸入編成目的檔並加入指定函式庫 | `a.a`／`a.lib` |
| 4.2.2.3 | `--device-link` (`-dlink`) | 把含 relocatable device code 的目的檔與 `.ptx`/`.cubin`/`.fatbin` 連結成含可執行 device 碼的目的檔，再交給 host linker | `a_dlink.o`；搭配 `--fatbin`→`a_dlink.fatbin`；搭配 `--cubin`→`a_dlink.cubin` |
| 4.2.2.4 | `--device-c` (`-dc`) | 編成含 **relocatable** device code 的目的檔；等同 `--relocatable-device-code=true --compile` | `x.o` |
| 4.2.2.5 | `--device-w` (`-dw`) | 編成含**可執行** device code 的目的檔；等同 `--relocatable-device-code=false --compile` | `x.o` |
| 4.2.2.6 | `--cuda` (`-cuda`) | `.cu` → `.cu.cpp.ii` | `x.cu.cpp.ii` |
| 4.2.2.7 | `--compile` (`-c`) | `.c/.cc/.cpp/.cxx/.cu` → 目的檔 | `x.o` |
| 4.2.2.8 | `--fatbin` (`-fatbin`) | `.cu/.ptx/.cubin` → 僅 device 的 `.fatbin`（捨棄 host 碼）| `x.fatbin` |
| 4.2.2.9 | `--cubin` (`-cubin`) | `.cu/.ptx` → 僅 device 的 `.cubin`（捨棄 host 碼）| `x.cubin` |
| 4.2.2.10 | `--ptx` (`-ptx`) | `.cu` → 僅 device 的 `.ptx`（捨棄 host 碼）| `x.ptx` |
| 4.2.2.11 | `--preprocess` (`-E`) | 前處理 | stdout |
| 4.2.2.12 | `--generate-dependencies` (`-M`) | 產生可 include 進 Makefile 的相依檔。以固定前綴（Linux `#line 1`、Windows `# 1`）辨識前處理結果中的相依檔 | stdout |
| 4.2.2.13 | `--generate-nonsystem-dependencies` (`-MM`) | 同 `-M` 但略過系統目錄標頭（僅 Linux）| stdout |
| 4.2.2.14 | `--generate-dependencies-with-compile` (`-MD`) | 邊產生相依檔邊編譯；**不可與 `-E` 並用**。相依檔名規則：有 `-MF` 用 `-MF`；否則有 `-o` 就把 `-o` 副檔名換成 `.d`；都沒有就把輸入檔副檔名換成 `.d`。依 `-MF`/`-o` 推導時**不支援多個輸入檔** | `.d` |
| 4.2.2.15 | `--generate-nonsystem-dependencies-with-compile` (`-MMD`) | 同 `-MD` 但略過系統標頭（僅 Linux）| `.d` |
| 4.2.2.16 | `--optix-ir` (`-optix-ir`) | 編成 OptiX IR，僅供 OptiX API 使用；**不支援** `-dlto`、`lto_NN` 的 `-arch`、`-gencode` | `x.optixir` |
| 4.2.2.17 | `--run` (`-run`) | 編譯連結後執行；輸入若為單一可執行檔則直接執行。nvcc 暫時設定必要環境變數 | — |

## 4.2.3 Options for Specifying Behavior of Compiler/Linker

| 節 | 選項 | 說明 |
|----|------|------|
| 4.2.3.1 | `--profile` (`-pg`) | 為 gprof 插樁 |
| 4.2.3.2 | `--debug` (`-g`) | 產生 **host** 程式碼除錯資訊 |
| 4.2.3.3 | `--device-debug` (`-G`) | 產生 **device** 程式碼除錯資訊；未指定 `--dopt` 時**關閉所有 device 最佳化**。不適合 profiling，profiling 請用 `--generate-line-info` |
| 4.2.3.4 | `--extensible-whole-program` (`-ewp`) | 產生 extensible whole program 的 device 碼，允許部分呼叫延後到連結 libcudadevrt 時才解析 |
| 4.2.3.5 | `--no-compress` (`-no-compress`) | 不壓縮 fatbinary 內的 device 碼 |
| 4.2.3.6 | `--generate-line-info` (`-lineinfo`) | 產生 device 碼行號資訊（profiling 用）|
| 4.2.3.7 | `--optimization-info kind,...` (`-opt-info`) | 最佳化報告；支援 tag `inline`（函式內聯備註；inlining pass 可能被多次呼叫）|
| 4.2.3.8 | `--optimize level` (`-O`) | **host** 程式碼最佳化等級 |
| 4.2.3.9 | `--dopt kind` (`-dopt`) | 啟用 device 碼最佳化（值：`on`）。與 `-G` 並用時，為最佳化的 device 碼產生有限除錯資訊（目前僅行號）；未指定 `-G` 時隱含 `-dopt=on` |
| 4.2.3.10 | `--dlink-time-opt` (`-dlto`) | device 連結時最佳化（別名 `-lto`）。**編譯與連結階段都要指定**：編譯時存高階中介碼，連結時合併最佳化；找不到中介碼則什麼都不做。`--gpu-code='lto_NN'` 也會存中介碼；`-dlto -arch=sm_NN` 會加 `lto_NN` 目標；只想要 `lto_NN` 不要 `compute_NN` 用 `-arch=lto_NN` |
| 4.2.3.11 | `--gen-opt-lto` (`-gen-opt-lto`) | 產生 LTO IR 之前先跑最佳化 pass |
| 4.2.3.12 | `--split-compile number` (`-split-compile`) | 把 device 碼切成較小編譯單元，讓最佳化 pass 多執行緒並行，之後再連回。值為最大執行緒數；`0` = 用滿系統執行緒；`1` = 忽略。可搭配 `-dlto`、`--threads` |
| 4.2.3.13 | `--split-compile-extended number` (`-split-compile-extended`) | 更積極版本，並行延伸到 back-end；**只能在 LTO 模式**；可能影響產出二進位的效能。`0`/`1` 意義同上 |
| 4.2.3.14 | `--ftemplate-backtrace-limit limit` | 單一警告／錯誤的 template 實例化註記上限；`0` = 不限；值也會傳給有對應旗標的 host compiler |
| 4.2.3.15 | `--ftemplate-depth limit` | template class 最大實例化深度；值也會傳給 host compiler |
| 4.2.3.16 | `--no-exceptions` (`-noeh`) | 關閉 host 碼例外處理：傳 `-EHs-c-`（cl.exe）或 `-fno-exceptions`（其他）；加在 `-Xcompiler` 之前。Windows 預設傳 `/EHsc`；例：`nvcc --no-exceptions -Xcompiler /EHa x.cu` |
| 4.2.3.17 | `--shared` (`-shared`) | 連結時產生共享函式庫；要更多控制請用 `--linker-options` |
| 4.2.3.18 | `--x {c\|c++\|cu}` (`-x`) | 明確指定輸入語言（預設依副檔名）|
| 4.2.3.19 | `--std {c++03\|c++11\|c++14\|c++17\|c++20}` (`-std`) | 選 C++ 方言；預設與 host compiler 預設相同 |
| 4.2.3.20 | `--no-host-device-initializer-list` (`-nohdinitlist`) | 不要隱含把 `std::initializer_list` 成員函式視為 `__host__ __device__` |
| 4.2.3.21 | `--expt-relaxed-constexpr` | **實驗性**：允許 host 呼叫 `__device__ constexpr`、device 呼叫 `__host__ constexpr`；行為未來可能改變 |
| 4.2.3.22 | `--extended-lambda` | 允許 lambda 宣告上使用 `__host__`、`__device__` 標註 |
| 4.2.3.23 | `--expt-extended-lambda` | `--extended-lambda` 的別名 |
| 4.2.3.24 | `--machine {64}` (`-m`) | 指定 64 位元架構；預設依 host 平台 |
| 4.2.3.25 | `--m64` (`-m64`) | `--machine=64` 別名 |
| 4.2.3.26 | `--host-linker-script {use-lcs\|gen-lcs}` (`-hls`) | （僅 GNU/Linux）使用 host linker script。`use-lcs`（預設）：準備 linker script，避免大型 relocatable device 目的檔造成 relocation truncation 錯誤。`gen-lcs`：產生可手動傳給 host linker 的 script（host linker 在 nvcc 之外單獨呼叫時用），可搭配 `-shared`／`-r`；產物**必須是 host linker 的最後一個輸入檔**，預設輸出到 stdout（用 `-o` 指定檔名）。若已使用 `--script`/`-T`，須搭配 `-aug-hls` 產生只含擴充部分的 script，否則行為未定義；會改動預設 linker script 的 host linker 選項（如非預設值的 `-z`）與本選項不相容 |
| 4.2.3.27 | `--augment-host-linker-script` (`-aug-hls`) | 產生擴充既有 host linker script 的版本（僅 GNU/Linux）|
| 4.2.3.28 | `--host-relocatable-link` (`-r`) | 與 `-hls=gen-lcs` 併用，產生可用於 host relocatable link（`ld -r`）的 script；其他情況目前被忽略 |

```bash
# 實務：除錯 vs 效能分析
nvcc -g -G x.cu -o dbg          # host + device 除錯（device 最佳化全關）
nvcc -O3 -lineinfo x.cu -o prof # 保留最佳化 + 行號，給 Nsight 使用
```

## 4.2.4 Options for Passing Specific Phase Options

不讓 nvcc 了解各內部工具的細節，直接把選項傳給底層工具。

| 節 | 選項 | 傳給誰 |
|----|------|--------|
| 4.2.4.1 | `--compiler-options options,...` (`-Xcompiler`) | compiler／preprocessor |
| 4.2.4.2 | `--linker-options options,...` (`-Xlinker`) | host linker |
| 4.2.4.3 | `--archive-options options,...` (`-Xarchive`) | 函式庫管理工具（archiver）|
| 4.2.4.4 | `--ptxas-options options,...` (`-Xptxas`) | ptxas（PTX 最佳化組譯器）|
| 4.2.4.5 | `--nvlink-options options,...` (`-Xnvlink`) | nvlink（device linker）|

```bash
nvcc x.cu -Xcompiler -Wall,-Wextra -Xptxas -v   # host 加警告；ptxas 顯示資源用量
```

## 4.2.5 Options for Guiding the Compiler Driver

| 節 | 選項 | 說明 |
|----|------|------|
| 4.2.5.1 | `--forward-unknown-to-host-compiler` | 把「未知選項」轉給 host compiler。未知選項＝以 `-` 開頭且非 nvcc 已知選項（或其參數）。未知選項後若跟著獨立參數且不以 `-` 開頭，**該參數不會轉送**並報錯 |
| 4.2.5.2 | `--forward-unknown-to-host-linker` | 同上，轉給 host linker |
| 4.2.5.3 | `--forward-unknown-opts` | 同時隱含上面兩者 |
| 4.2.5.4 | `--forward-slash-prefix-opts` | （僅 Windows）搭配上述轉送選項時，`/` 開頭的參數也轉送；未指定時 `/T` 這類參數被當成輸入檔 |
| 4.2.5.5 | `--dont-use-profile` (`-noprof`) | 不使用 `nvcc.profile` 設定 |
| 4.2.5.6 | `--threads number` (`-t`) | 並行執行編譯步驟的最大執行緒數（多架構編譯可加速）。`1` = 忽略；`0` = CPU 核心數 |
| 4.2.5.7 | `--dryrun` (`-dryrun`) | 只列出子命令不執行 |
| 4.2.5.8 | `--verbose` (`-v`) | 邊執行邊列出子命令 |
| 4.2.5.9 | `--keep` (`-keep`) | 保留所有中間檔 |
| 4.2.5.10 | `--keep-dir directory` (`-keep-dir`) | 中間檔保留到此目錄 |
| 4.2.5.11 | `--save-temps` (`-save-temps`) | `--keep` 的別名 |
| 4.2.5.12 | `--clean-targets` (`-clean`) | 刪除「相同 nvcc 命令」會產生的非暫存檔；不執行任何編譯階段 |
| 4.2.5.13 | `--run-args arguments,...` (`-run-args`) | 搭配 `--run` 傳給執行檔的參數 |
| 4.2.5.14 | `--use-local-env` (`-use-local-env`) | 略過 MSVC 環境初始化（環境已設好時可省每次呼叫的負擔）|
| 4.2.5.15 | `--input-drive-prefix prefix` (`-idp`) | （Windows）輸入路徑 drive prefix：Cygwin 用 `/cygwin/`，MinGW 用 `/` |
| 4.2.5.16 | `--dependency-drive-prefix prefix` (`-ddp`) | （Windows）產生相依檔時的 drive prefix |
| 4.2.5.17 | `--drive-prefix prefix` (`-dp`) | 同時設定上面兩者 |
| 4.2.5.18 | `--dependency-target-name target` (`-MT`) | 產生相依檔時規則目標名稱 |
| 4.2.5.19 | `--no-align-double` | 32 位元平台不傳 `-malign-double`；**警告**：對某些 64 位元型別會與 CUDA kernel ABI 不相容 |
| 4.2.5.20 | `--no-device-link` (`-nodlink`) | 連結目的檔時略過 device link 步驟 |
| 4.2.5.21 | `--allow-unsupported-compiler` | 關閉 host compiler 版本檢查（同 4.2.1.14）|

```bash
nvcc -forward-unknown-opts -foo=bar a.cu   # -foo=bar 轉給 host compiler 與 linker
nvcc -forward-unknown-opts -foo bar a.cu   # 錯誤：bar 不以 - 開頭，不會轉送
nvcc -forward-unknown-opts -foo -bar a.cu  # -foo 與 -bar 都轉送
```

## 4.2.6 Options for Steering CUDA Compilation

| 節 | 選項 | 說明 |
|----|------|------|
| 4.2.6.1 | `--default-stream {legacy\|null\|per-thread}` (`-default-stream`) | 指定預設 stream。`legacy`（預設）：每個 context 一條、與其他 stream 隱含同步；`per-thread`：每個執行緒一條、不隱含同步；`null`：`legacy` 的已棄用別名 |

## 4.2.7 Options for Steering GPU Code Generation

詳細概念見 [[CUDA-NVCC-Ch05-GPUCompilation]]。

| 節 | 選項 | 說明 |
|----|------|------|
| 4.2.7.1 | `--gpu-architecture` (`-arch`) | 指定**虛擬架構**（如 `compute_50`），控制前處理與編到 PTX 的階段。**簡寫例外**：未指定 `--gpu-code` 時可寫真實架構（如 `sm_50`），等同 `-arch=compute_50 -code=sm_50,compute_50`；加速版 `-arch=sm_90a` 等同 `compute_90a` + `-code=sm_90a,compute_90,compute_90a`。`-arch=native`：偵測可見 GPU 並只為其產生碼（**不產生 PTX**；無可見 GPU 則警告並用預設）。`-arch=all`：嵌入所有支援的 `sm_*` + 最高主版本虛擬架構的 PTX。`-arch=all-major`：所有主版本（`sm_*0`）+ 最早支援者 + 最高主版本 PTX。**預設 `sm_52`** |
| 4.2.7.2 | `--gpu-code code,...` (`-code`) | 指定要組譯最佳化的真實 GPU；為每個真實架構嵌入 binary、為虛擬架構嵌入 PTX（執行期找不到 binary 時由 runtime 即時編譯）。`code` 必須與 `arch` 相容（如 `compute_60` 與 `sm_52` **不相容**）；使用 `-code` 時 `-arch` 必須是虛擬架構 |
| 4.2.7.3 | `--generate-code specification` (`-gencode`) | `-arch`/`-code` 的泛化：`-arch=A -code=C` 等價於 `-gencode arch=A,code=C`；可重複，因此可對不同虛擬架構產生多份 PTX |
| 4.2.7.4 | `--relocatable-device-code {true\|false}` (`-rdc`) | 是否產生 relocatable device code（需連結才能執行）；**預設 false** |
| 4.2.7.5 | `--entries entry,...` (`-e`) | 只為指定 global entry function 組譯（PTX 仍全產生）；須用 mangled name；預設全部 |
| 4.2.7.6 | `--maxrregcount amount` | GPU 函式最大暫存器數。值高 → 單執行緒效能通常較好，但暫存器來自每 SM 共用池，會降低最大 block 大小、減少平行度，需取捨。小於 ABI 最小值會被調高；部分暫存器為編譯器保留。預設不設上限 |
| 4.2.7.7 | `--use_fast_math` | 使用快速數學庫；隱含 `--ftz=true --prec-div=false --prec-sqrt=false --fmad=true` |
| 4.2.7.8 | `--ftz {true\|false}` | 單精度 denormal：`true` 清零、`false` 保留；**預設 false** |
| 4.2.7.9 | `--prec-div {true\|false}` | 單精度除法／倒數：`true` IEEE 就近捨入、`false` 快速近似；**預設 true** |
| 4.2.7.10 | `--prec-sqrt {true\|false}` | 單精度開根號：同上；**預設 true** |
| 4.2.7.11 | `--fmad {true\|false}` | 乘加合併為 FMAD/FFMA/DFMA；**預設 true** |
| 4.2.7.12 | `--extra-device-vectorization` | 更積極的 device 碼向量化 |
| 4.2.7.13 | `--compile-as-tools-patch` (`-astoolspatch`) | 為 CUDA 工具編譯 patch 碼（隱含 `--keep-device-functions`）；只能搭配 `--ptx`/`--cubin`/`--fatbin`；不可與 `-rdc=true` 或 `-ewp` 並用；部分 PTX ISA 功能可能不可用 |
| 4.2.7.14 | `--keep-device-functions` | whole program 模式下，保留使用者定義的外部連結 `__device__` 函式定義於 PTX |
| 4.2.7.15 | `--jump-table-density percentage` (`-jtd`) | switch 敘述產生 jump table（`brx.idx`）的最小 case 密度門檻，範圍 0–101；**預設 101 = 不產生 jump table** |

```bash
# 常見組合
nvcc x.cu -arch=sm_80                                  # 只針對 Ampere A100
nvcc x.cu -arch=native                                 # 針對本機 GPU
nvcc x.cu -gencode arch=compute_80,code=sm_80 \
          -gencode arch=compute_90,code=[sm_90,compute_90]   # 多世代 + 保留 PTX 給未來 GPU
```

## 4.2.8 Generic Tool Options

| 節 | 選項 | 說明 |
|----|------|------|
| 4.2.8.1 | `--disable-warnings` (`-w`) | 關閉所有警告 |
| 4.2.8.2 | `--source-in-ptx` (`-src-in-ptx`) | PTX 內穿插原始碼；只能搭配 `--device-debug` 或 `--generate-line-info` |
| 4.2.8.3 | `--restrict` | 宣告所有 kernel 指標參數為 restrict |
| 4.2.8.4 | `--Wno-deprecated-gpu-targets` | 抑制已棄用 GPU 目標架構警告 |
| 4.2.8.5 | `--Wno-deprecated-declarations` | 抑制使用已棄用實體的警告 |
| 4.2.8.6 | `--Wreorder` | 成員初始化順序被重排時警告 |
| 4.2.8.7 | `--Wdefault-stream-launch` | `<<<...>>>` 未明確提供 stream 參數時警告 |
| 4.2.8.8 | `--Wmissing-launch-bounds` | `__global__` 函式沒有明確 `__launch_bounds__` 時警告 |
| 4.2.8.9 | `--Wext-lambda-captures-this` | extended lambda 隱含捕獲 `this` 時警告 |
| 4.2.8.10 | `--Werror kind,...` (`-Werror`) | 把指定種類警告升為錯誤：`all-warnings`、`cross-execution-space-call`（`__host__ __device__` 呼叫 `__host__` 函式時報錯）、`reorder`、`default-stream-launch`、`missing-launch-bounds`、`ext-lambda-captures-this`、`deprecated-declarations`（官方描述中 `missing-launch-bounds` 的文字寫「Generate warning」，與其他項的「error」不一致，使用時請自行驗證）|
| 4.2.8.11 | `--display-error-number` (`-err-no`) | 顯示 CUDA 前端編譯器訊息的診斷編號（不含 host compiler）|
| 4.2.8.12 | `--no-display-error-number` (`-no-err-no`) | 關閉診斷編號顯示 |
| 4.2.8.13 | `--diag-error errNum,...` | 把指定診斷訊息升為錯誤（僅前端，不影響 host）|
| 4.2.8.14 | `--diag-suppress errNum,...` | 抑制指定診斷訊息 |
| 4.2.8.15 | `--diag-warn errNum,...` | 把指定診斷訊息降為警告 |
| 4.2.8.16 | `--resource-usage` (`-res-usage`) | 顯示 GPU 碼暫存器與記憶體用量；`-rdc=true` 時隱含 `--nvlink-options=--verbose`，否則隱含 `--ptxas-options=--verbose` |
| 4.2.8.17 | `--device-stack-protector {true\|false}` | device 碼 stack canary（依啟發式只對高風險函式）；**預設 false** |
| 4.2.8.18 | `--help` (`-h`) | 說明 |
| 4.2.8.19 | `--version` (`-V`) | 版本 |
| 4.2.8.20 | `--options-file file,...` (`-optf`) | 從檔案讀入命令列選項 |
| 4.2.8.21 | `--time filename` (`-time`) | 把各編譯階段耗時以 CSV 附加到檔案末端（檔案為空時先寫欄位標題）；檔名為 `-` 時輸出到 stdout |
| 4.2.8.22 | `--qpp-config config` (`-qpp-config`) | 使用 q++ host compiler 時的設定 `([[compiler/]version,][target])`，以 `-V` 轉給 q++ |
| 4.2.8.23 | `--list-gpu-code` (`-code-ls`) | 列出支援的非加速 `sm_XX` 後結束 |
| 4.2.8.24 | `--list-gpu-arch` (`-arch-ls`) | 列出支援的非加速 `compute_XX` 後結束；兩者並用時以 `--generate-code` 值格式列出 |

## 4.2.9 Phase Options

以 `-Xptxas`／`-Xnvlink` 傳入的底層工具選項（官方只列「有用」的）。

### 4.2.9.1 Ptxas Options（`-Xptxas`）

| 節 | 選項 | 說明 |
|----|------|------|
| .1 | `--allow-expensive-optimizations` | 允許昂貴最佳化（吃記憶體與編譯時間）；未指定時 ≥ O2 啟用 |
| .2 | `--compile-only` (`-c`) | 產生 relocatable 目的檔 |
| .3 | `--def-load-cache` (`-dlcm`) | global/generic load 預設 cache modifier |
| .4 | `--def-store-cache` (`-dscm`) | global/generic store 預設 cache modifier |
| .5 | `--device-debug` (`-g`) | 同 nvcc `--device-debug` |
| .6 | `--disable-optimizer-constants` | 不使用 optimizer constant bank |
| .7 | `--entry entry,...` (`-e`) | 同 nvcc `--entries` |
| .8 | `--fmad` | 同 nvcc `--fmad` |
| .9 | `--force-load-cache` (`-flcm`) | 強制 load cache modifier |
| .10 | `--force-store-cache` (`-fscm`) | 強制 store cache modifier |
| .11 | `--generate-line-info` (`-lineinfo`) | 同 nvcc |
| .12 | `--gpu-name gpuname` (`-arch`) | 目標 GPU 名稱；也接受虛擬架構（此時抑制碼產生，可只做解析）。允許值含 `compute_50…90`、`lto_50…90`、`sm_50…90`；**預設 `sm_52`** |
| .13 | `--help` | 同 nvcc |
| .14 | `--machine` (`-m`) | 同 nvcc |
| .15 | `--maxrregcount amount` | 同 nvcc |
| .16 | `--opt-level N` (`-O`) | 最佳化等級，**預設 3** |
| .17 | `--options-file` | 同 nvcc |
| .18 | `--position-independent-code` (`-pic`) | 位置無關碼；whole-program 預設 true，否則 false |
| .19 | `--preserve-relocs` | 產生變數的 relocatable 參考並在連結後可執行檔保留 relocation |
| .20 | `--sp-bound-check` | 產生 stack pointer 邊界檢查；`--device-debug` 或 `--opt-level=0` 時自動開啟 |
| .21 | `--suppress-async-bulk-multicast-advisory-warning` | 抑制 sm_90 上 `cp.async.bulk{.tensor}` 使用 `.multicast::cluster` 的警告 |
| .22 | `--verbose` (`-v`) | 顯示碼產生統計 |
| .23 | `--version` | 同 nvcc |
| .24 | `--warning-as-error` (`-Werror`) | 所有警告升為錯誤 |
| .25 | `--warn-on-double-precision-use` (`-warn-double-usage`) | 指令使用 double 時警告 |
| .26 | `--warn-on-local-memory-usage` (`-warn-lmem-usage`) | 使用 local memory 時警告 |
| .27 | `--warn-on-spills` (`-warn-spills`) | 暫存器溢出到 local memory 時警告 |
| .28 | `--compile-as-tools-patch` | 為工具編譯 patch 碼；不可與 `-Xptxas -c` 或 `-ewp` 並用 |
| .29 | `--maxntid` | 每個 block 最大執行緒數；與 `-maxrregcount` 併用則被忽略；entry 已有 `.maxntid` directive 也忽略 |
| .30 | `--minnctapersm` | 每個 SM 最少 CTA 數；忽略條件同上（`.minnctapersm`）|
| .31 | `--override-directive-values` | 以選項值覆寫 PTX directive 值（只對 `-minnctapersm`、`-maxntid`、`-maxrregcount` 有效）|
| .32 | `--make-errors-visible-at-exit` | 在結束點產生指令，讓記憶體錯誤在結束時可見 |
| .33 | `--oFast-compile` (`-Ofc`) | 偏向 device 碼編譯速度的等級，預設 0 |
| .34 | `--device-stack-protector {true\|false}` | stack canary，預設 false |

```bash
nvcc x.cu -Xptxas -v,-warn-spills,-warn-lmem-usage   # 常用：看資源並抓溢出與 local memory
```

### 4.2.9.2 NVLINK Options（`-Xnvlink`／`--nvlink-options`）

| 節 | 選項 | 說明 |
|----|------|------|
| .1 | `--disable-warnings` (`-w`) | 關閉警告 |
| .2 | `--preserve-relocs` | 保留已解析的 relocation |
| .3 | `--verbose` (`-v`) | 顯示碼產生統計 |
| .4 | `--warning-as-error` (`-Werror`) | 警告升錯誤 |
| .5 | `--suppress-arch-warning` | 目的檔沒有目標架構碼時不警告 |
| .6 | `--suppress-stack-size-warning` | 無法決定 stack 大小時不警告 |
| .7 | `--dump-callgraph` | 傾印 call graph 與暫存器用量 |
| .8 | `--dump-callgraph-no-demangle` | 同上但不 demangle |
| .9 | `--Xptxas` | ptxas 選項（僅 LTO 用）|
| .10 | `--cpu-arch` | CPU 目標架構名稱 |
| .11 | `--extra-warnings` (`-extrawarn`) | 額外警告 |
| .12 | `--gen-host-linker-script` (`-ghls`) | 指定產生的 host linker script 類型 |
| .13 | `--ignore-host-info` | 忽略 host 參考資訊，不移除可能被 host 參考的 device 碼 |
| .14 | `--keep-system-libraries` | 不最佳化掉系統函式庫（如 cudadevrt）碼 |
| .15 | `--kernels-used` | 指定使用中的 kernel（名稱可為片段）；**其他 kernel 視為死碼移除** |
| .16 | `--options-file` | 從檔案讀選項 |
| .17 | `--report-arch` | 錯誤訊息中回報 SM 目標架構 |
| .18 | `--suppress-debug-info` | 輸出不保留除錯符號（無 `--debug` 時忽略）|
| .19 | `--variables-used` | 指定使用中的變數（名稱可為片段）；其他變數視為死碼，可能被移除 |
| .20 | `--device-stack-protector {true\|false}` | stack canary（僅 LTO 用），預設 false |

## 4.3 NVCC Environment Variables

| 變數 | 作用 |
|------|------|
| `NVCC_PREPEND_FLAGS` | 插在正常 nvcc 命令列**之前**的旗標 |
| `NVCC_APPEND_FLAGS` | 插在正常 nvcc 命令列**之後**的旗標 |
| `NVCC_CCBIN` | 預設 host compiler；`--compiler-bindir` 優先於它 |

```bash
export NVCC_PREPEND_FLAGS='-G -keep -arch=sm_60'
export NVCC_APPEND_FLAGS='-DNAME=" foo "'
nvcc foo.cu -o foo
# 等價於：nvcc -G -keep -arch=sm_60 foo.cu -o foo -DNAME=" foo "
```

```bash
export NVCC_CCBIN='gcc'
nvcc foo.cu -ccbin='clang' -o foo   # 兩者都設時，-ccbin 勝出 → 使用 clang
```

- 這兩組變數可在不修改建置腳本下全域注入旗標；額外旗標會出現在 `--verbose` 日誌。

上一章：[[CUDA-NVCC-Ch03-CompilationTrajectory]]｜索引：[[NVCC/_index|NVCC 索引]]｜下一章：[[CUDA-NVCC-Ch05-GPUCompilation]]
