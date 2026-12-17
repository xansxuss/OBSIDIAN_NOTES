---
title: PTX ISA Ch05 - State Spaces, Types, and Variables
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#state-spaces-types-and-variables
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: PTX 的狀態空間（reg/const/global/local/param/shared/tex）、基本型別與替代浮點格式、texture/sampler/surface 型別、變數宣告與 tensor 模型。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - state-space
  - types
  - variables
  - tensor
---

# 第 5 章 State Spaces, Types, and Variables

> 官方章節：5. State Spaces, Types, and Variables（5.1 State Spaces〔5.1.1–5.1.8〕、5.2 Types〔5.2.1–5.2.4〕、5.3 Texture Sampler and Surface Types〔5.3.1–5.3.3〕、5.4 Variables〔5.4.1–5.4.8〕、5.5 Tensors〔5.5.1–5.5.7〕）
> 相關：[[CUDA-PTX-Ch06-InstructionOperands]]、[[CUDA-PTX-Ch08-MemoryConsistencyModel]]

## 5.1 State Spaces
**狀態空間（state space）** = 具有特定性質（大小、可定址性、速度、存取權限、執行緒間共享程度）的儲存區；所有變數都屬於某個狀態空間。

| 名稱 | 說明 | 可定址 | 可初始化 | 存取 | 共享範圍 |
|------|------|--------|----------|------|----------|
| `.reg` | 暫存器（快） | 否 | 否 | R/W | 每執行緒 |
| `.sreg` | 特殊暫存器（預先定義、平台相關） | 否 | 否 | RO | 每 CTA |
| `.const` | 唯讀記憶體 | 是 | 是¹ | RO | 每 grid |
| `.global` | 全域記憶體 | 是 | 是¹ | R/W | context |
| `.local` | 每執行緒私有 | 是 | 否 | R/W | 每執行緒 |
| `.param`（kernel 輸入） | kernel 參數 | 是² | 否 | RO | 每 grid |
| `.param`（函式內） | 函式／區域參數 | 受限³ | 否 | R/W | 每執行緒 |
| `.shared` | 每 CTA 擁有，cluster 內可存取 | 是 | 否 | R/W | 每 cluster⁵ |
| `.tex` | 全域 texture 記憶體（**已棄用**） | 否⁴ | 經 driver | RO | context |

註：¹ `.const`／`.global` 未明確初始化時預設為 0。² 只能用 `ld.param{::entry}`，位址可用 `mov` 取得。³ 用 `ld.param{::func}` / `st.param{::func}`；函式輸入／回傳參數取位址後會搬到 stack frame（位址在 `.local`）。⁴ 只能用 `tex` 指令。⁵ 對擁有的 CTA 與 cluster 內其他作用中 CTA 可見。

### 5.1.1 Register State Space
- 暫存器數量有限且依平台而異；超過會 **spill 到記憶體**，影響效能。
- 可有型別（有號／無號整數、浮點、述詞）或無型別。除 1-bit 述詞外，純量暫存器寬度為 8/16/32/64/128 bit，向量暫存器為 16/32/64/128 bit。
- 暫存器**不可取位址**。使用 ABI 時暫存器只能宣告在函式範圍，不能在模組範圍。

### 5.1.2 Special Register State Space
- `.sreg`：預先定義的平台相關暫存器（grid／cluster／CTA／thread 參數、時脈計數器、效能監看暫存器）。詳見 [[CUDA-PTX-Ch10-SpecialRegisters]]。

### 5.1.3 Constant State Space
- `.const`：由 host 初始化的唯讀記憶體，用 `ld.const` 存取。靜態大小的常數變數**上限 64 KB**；另有額外 640 KB（以 10 個 64 KB bank 組成）給 driver 配置的 constant buffer，其指標以 kernel 參數傳入。
- 靜態常數變數可有初始化；沒有則預設 0。
- **5.1.3.1 Banked Constant State Space（已棄用）**：PTX 2.2 以前常數記憶體是 11 個 64 KB bank，需用 `.const[bank]` 指定（預設 bank 0，例如 `ld.const[2].b32 %r1, [const_buffer+4];`）；2.2 起取消明確 bank，改用 kernel 參數屬性（`.ptr`）傳遞 constant buffer 指標。

### 5.1.4 Global State Space
- `.global`：context 內所有執行緒可存取，是不同 CTA／cluster／grid 之間通訊的機制；用 `ld.global`、`st.global`、`atom.global`。未初始化預設為 0。

### 5.1.5 Local State Space
- `.local`：每個執行緒私有，通常是有快取的一般記憶體，大小受限（需逐執行緒配置）；用 `ld.local` / `st.local`。
- 使用 ABI 時，`.local` 變數必須宣告在函式範圍並配置於 **stack**；不支援 stack 的實作則放在固定位址且**不支援遞迴**。

### 5.1.6 Parameter State Space
- `.param` 用途：(1) host 傳 kernel 的輸入參數；(2a) device 函式的形式輸入／回傳參數；(2b) 區域範圍的 byte array，用來傳遞大型結構給函式。
- 實際位置依實作而定（有些實作中 kernel 參數在 global memory，且兩者之間沒有存取保護）。
- **5.1.6.1 Kernel Function Parameters**：可定址的唯讀變數，用 `ld.param` 存取；可用 `mov` 取得位址。
  ```ptx
  .entry foo ( .param .b32 N, .param .align 8 .b8 buffer[64] )
  {
      .reg .u32 %n;  .reg .f64 %d;
      ld.param.u32 %n, [N];
      ld.param.f64 %d, [buffer];
  }
  ```
  kernel 參數也可能是指向 const/global/local/shared 的指標，需用屬性告知編譯器與 runtime。目前不允許在「有以 kernel 參數傳入 constant buffer 指標」的程式中建立 generic 指標指向常數變數（`cvta.const`）。
- **5.1.6.2／5.1.6.3 Kernel Parameter Attribute `.ptr`**：
  ```ptx
  .param .type .ptr .space .align N  varname     // .space = .const/.global/.local/.shared
  .param .type .ptr        .align N  varname     // 未指定空間 = generic 位址
  ```
  `N` 必須是 2 的冪；PTX 2.2 引入，3.1 起支援 `.const` 的 generic 定址；所有架構支援。
- **5.1.6.4 Device Function Parameters**：PTX 2.0 起 `.param` 可用於 device 函式參數，最常用於以值傳遞無法放進暫存器的物件（如大於 8 byte 的 C 結構），以 byte array 傳遞。輸入參數用 `ld.param` 讀、回傳參數用 `st.param` 寫；**寫入輸入參數或讀取回傳參數是非法**。若函式內要取參數位址（`mov`），參數會被複製到 stack（強制進 `.local`）。

### 5.1.7 Shared State Space
- `.shared`：由執行中的 CTA 擁有，**cluster 內所有 CTA 的執行緒都能存取**。可在指令加 `::cta`（本 CTA 視窗）或 `::cluster`（cluster 內任一 CTA）子限定詞；`.shared::cta` 位址也落在 `.shared::cluster` 視窗內。沒指定時預設 `::cta`。
- 宣告在 `.shared` 的變數指的是**當前 CTA** 的位址；`mapa` 指令可取得 cluster 內另一個 CTA 對應變數的 `.shared::cluster` 位址。
- 硬體對共享做了最佳化，例如廣播（所有執行緒讀同位址）與連續執行緒的連續存取。

### 5.1.8 Texture State Space（已棄用）
- `.tex` 是經 `tex` 指令存取的 global 記憶體，唯讀且有快取，**與 global store 不一致**。硬體在單一 kernel 內有固定數量的 texture 綁定（通常 128）；`.tex` 把名稱綁到硬體 texture ID（從 0 依序配置，同一行宣告的多個名稱綁到同一個物理 texture）；`.tex` 變數須在全域範圍；texture 基底位址假設 16 byte 對齊。
- **已棄用**：應改用 `.texref` 型別變數。`.tex .u32 tex_a;` 等同 `.global .texref tex_a;`。

## 5.2 Types
### 5.2.1 Fundamental Types
| 基本型別 | 型別指定詞 |
|----------|-----------|
| 有號整數 | `.s8 .s16 .s32 .s64` |
| 無號整數 | `.u8 .u16 .u32 .u64` |
| 浮點 | `.f16 .f16x2 .f32 .f64` |
| 位元（無型別） | `.b8 .b16 .b32 .b64 .b128` |
| 述詞 | `.pred` |

- 暫存器變數一律是基本型別。指令依型別指定詞檢查運算元型別與大小是否相容。
- **相容規則**：相同基本型別且大小相同；有號與無號整數若大小相同亦相容；位元大小型別可與同大小的任何基本型別相容。
- 理論上除述詞外都能用位元型別宣告，但有型別的宣告可讀性較好且利於檢查。

### 5.2.2 Restricted Use of Sub-Word Sizes
- `.u8 .s8 .b8` 指令型別僅限 `ld`、`st`、`cvt`；`.f16` 僅限與 `.f32/.f64` 轉換、半精度浮點指令與 texture fetch；`.f16x2` 僅限半精度浮點指令。
- `ld`、`st`、`cvt` 允許資料運算元比指令型別寬，所以 8/16-bit 值可放在一般寬度的暫存器中載入、儲存、轉換。

### 5.2.3 Alternate Floating-Point Data Formats
| 格式 | 說明 |
|------|------|
| `bf16` | 16-bit：8 bit 指數、7 bit 尾數；暫存器以 `.b16` 宣告 |
| `e4m3` | 8-bit：4 bit 指數、3 bit 尾數；**不支援 Infinity**，NaN 僅 `0x7f`、`0xff`；暫存器用位元型別 |
| `e5m2` | 8-bit：5 bit 指數、2 bit 尾數；暫存器用位元型別 |
| `tf32` | 32-bit 特殊格式（matrix MMA 用），範圍同 `.f32`、精度降低（≥10 bit 尾數），內部排列依實作；PTX 提供從 `.f32` 轉換 |
- 替代格式**不能當基本型別**，只能作為特定指令的來源／目的格式。（FP8 細節亦見 [[CUDA-MathAPI-Ch01-FP8]]）

### 5.2.4 Packed Data Types
- 把兩個同型純量打包成一個較大值，讓指令平行處理兩組輸入。
- **5.2.4.1 Packed Floating Point**：`.f16x2`（基本型別）、`.bf16x2`、`.e4m3x2`、`.e5m2x2`（只能當特定指令的指令型別）；`.bf16x2` 以 `.b32` 宣告，`.e4m3x2/.e5m2x2` 以 `.b16` 之類位元型別宣告。
- **5.2.4.2 Packed Integer**：`.u16x2`、`.s16x2`，以 `.b32` 宣告，不能當基本型別。

## 5.3 Texture Sampler and Surface Types
- 內建**不透明（opaque）型別**：`.texref`、`.samplerref`、`.surfref`；具名欄位但佈局、基底位址、大小對程式隱藏。
- 使用限制：只能在**模組範圍**（global）或 kernel 入口參數宣告；可用逗號分隔的靜態賦值初始化成員；只能經 `tex`、`suld`、`sust`、`sured` 與查詢指令 `txq`、`suq` 使用；可用 `mov.u64 reg, opaque_var;` 取得指標（可存取、傳參、被 texture/surface 指令解參考，但不能當一般位址）；不可出現在初始化器內。
- 透過指標的**間接存取**：PTX 3.1 起，需 sm_20 以上，且僅 **unified texture mode** 支援。
- 兩種模式：**unified**（單一 `.texref` 同時含 texture 與 sampler 資訊）與 **independent**（texture 與 sampler 各有 handle，可獨立組合）。

| 成員 | `.texref` 值 | `.surfref` 值 |
|------|-------------|--------------|
| width／height／depth | 元素數 | 元素數 |
| channel_data_type／channel_order | 對應來源語言 API 的列舉 | 同左 |
| normalized_coords | 0, 1 | N/A |
| filter_mode | nearest, linear | N/A |
| addr_mode_0/1/2 | wrap, mirror, clamp_ogl, clamp_to_edge, clamp_to_border | N/A |
| array_size | texture array 的 texture 數 | surface array 的 surface 數 |
| num_mipmap_levels | mipmap 層數 | N/A |
| num_samples | multi-sample 的樣本數 | N/A |
| memory_layout | N/A | 1 = 線性記憶體佈局，否則 0 |

- **5.3.1 Texture and Surface Properties**：width/height/depth 為各維度元素數；channel 欄位用來源語言 API 的列舉（目前只有 OpenCL 定義）。
- **5.3.2 Sampler Properties**：`normalized_coords` 表示是否使用 [0.0, 1.0) 正規化座標（否則為 [0, N)）；`filter_mode` 決定 texture 讀取如何由座標計算；`addr_mode_{0,1,2}` 決定超出範圍座標的處理方式。independent 模式下 sampler 屬性放在 `.samplerref`，`.texref` 內對應欄位停用，並多一個 `force_unnormalized_coords`（可覆蓋 texture header 的 normalized_coords；主要為編譯 OpenCL 用）。
  ```ptx
  .global .texref     my_texture_name;
  .global .samplerref my_sampler_name;
  .global .surfref    my_surface_name;
  .global .samplerref tsamp1 = { addr_mode_0 = clamp_to_border, filter_mode = nearest };
  ```
- **5.3.3 Channel Data Type and Channel Order Fields**：OpenCL 1.0 列舉值，例如 `CL_SNORM_INT8 = 0x10D0` … `CL_UNSIGNED_INT16 = 0x10DB`…，channel order：`CL_R 0x10B0、CL_A 0x10B1、CL_RG 0x10B2、CL_RA 0x10B3、CL_RGB 0x10B4、CL_RGBA 0x10B5、CL_BGRA 0x10B6、CL_ARGB 0x10B7、CL_INTENSITY 0x10B8、CL_LUMINANCE 0x10B9`。

## 5.4 Variables
### 5.4.1 Variable Declarations
- 宣告包含：狀態空間、型別與大小、名稱、選用的陣列大小、選用的初始化、選用的固定位址。**述詞變數只能宣告在 `.reg`**。
  ```ptx
  .global .u32 loc;
  .reg    .s32 i;
  .const  .f32 bias[] = {-1.0, 1.0};
  .global .u8  bg[4] = {0, 0, 0, 0};
  .reg    .v4 .f32 accel;
  .reg    .pred p, q, r;
  ```
### 5.4.2 Vectors
- 長度 2、4 的向量：型別前加 `.v2`／`.v4`（非述詞基本型別）；總長不可超過 128 bit（如 `.v4 .f64` 不允許）。預設對齊為向量總大小的倍數（以支援向量 load/store）。

### 5.4.3 Array Declarations
- 類似 C：`.local .u16 kernel[19][19];`（361 個 halfword = 722 bytes）、`.shared .u8 mailbox[128];`。有初始化時第一維可省略：`.global .u32 index[] = {0,...,7};`、`.global .s32 offset[][2] = {{-1,0},{0,-1},{1,0},{0,1}};`。

### 5.4.4 Initializers
- 語法類似 C；向量／陣列用巢狀大括號；初始化項可少於陣列大小，其餘補預設值（0）。
- **目前只支援 `.const` 與 `.global` 的初始化**；兩者無明確初始化則為 0；外部（extern）宣告不允許初始化。
- 初始化器中的變數名稱代表其位址（可靜態初始化指標），可用 `var+offset`；只有 `.global`／`.const` 變數可用。
- PTX 7.1 起提供 `mask()` 運算子，由整數立即值或符號位址運算式取出連續位元。

### 5.4.5 Alignment
- 以 `.align byte-count` 緊接在狀態空間後指定；純量與陣列預設對齊為基底型別大小的倍數，向量為整體大小的倍數。
  ```ptx
  .const .align 4 .b8 bar[8] = {0,0,0,0,2,0,0,0};
  ```
- **所有存取記憶體的 PTX 指令都要求位址對齊到存取大小的倍數**（例如 `ld.v4.b32` 存取大小為 16 byte）。

### 5.4.6 Parameterized Variable Names
- 以前綴 + 範圍一次宣告多個名稱：`.reg .b32 %r<100>;` 宣告 `%r0 … %r99`。可用於任意基本型別與狀態空間，可加對齊；**不能用於陣列、不允許初始化**。

### 5.4.7 / 5.4.8 Variable Attributes — `.attribute`
- 以 `.attribute(...)` 指定變數或函式的特殊屬性，多個以逗號分隔：
  - `.managed`：變數配置在統一虛擬記憶體（UVM）中，host 與其他裝置可直接參照；只能用於 `.global` 變數；需 sm_30 以上（PTX 4.0 起）。
  - `.unified(uuid1, uuid2)`：函式／變數在 host 與其他裝置上有相同位址（以上、下 64 bit 的唯一識別碼指定）；需 sm_90 以上；函式屬性 PTX 8.0 起。
  ```ptx
  .global .attribute(.managed) .s32 g;
  .global .attribute(.unified(19,95)) .f32 f;
  .func   .attribute(.unified(0xAB, 0xCD)) bar() { ... }
  ```

## 5.5 Tensors
- **Tensor** = 記憶體中的多維矩陣結構，屬性：維度數、各維大小、元素型別、各維 stride。PTX tensor 指令可在 global 與 shared 間複製、對目的 tensor 做 reduction；tensor 資料可供 `wmma.mma`、`mma`、`wgmma.mma_async` 使用。PTX tensor 指令把 global 中的資料視為多維結構，把 shared 中的資料視為線性。
### 5.5.1 Tensor Dimension, size and format
- 維度 1D–5D；元素型別：位元 `.b32 .b64`；整數 `.u8 .u16 .u32 .s32 .u64 .s64`；浮點與替代浮點 `.f16 .bf16 .tf32 .f32 .f64`（捨入到最近偶數）。可在各維末端 padding，以 stride 表示。
### 5.5.2 Tensor Access Modes
- **Tiled mode**：目的端保持來源的多維佈局。**Im2col mode**：把來源 tensor 的 Bounding Box 內元素重排成目的端的「欄」。
### 5.5.3 Tiled Mode
- **Bounding Box**：以區塊（維度與 tensor 相同）存取 tensor；各維大小須為 16 byte 的倍數、位址 16 byte 對齊；屬性有各維大小、越界存取模式、traversal stride。tensor 座標指定 bounding box 的起始偏移。
- **Traversal-Stride**：Bounding Box 沿某維走訪時**跳過的元素數**；不跳過時為 1；維度 0 的 stride 可用於 interleave 佈局，非 interleave 佈局必須為 1。
- **Out of Boundary**：兩種填值模式：**Zero fill**（越界元素填 0）與 **OOB-NaN fill**（填特殊 NaN）。
### 5.5.4 Im2col mode
- 支援 3D／4D／5D，對應 NWC／NHWC／NDHWC（N = 影像批次數、D/H/W = 影像大小、C = 通道）。
- Bounding Box 定義在 DHW 空間，維度比 tensor 少 2；屬性：Lower-Corner、Upper-Corner、**Pixels-per-Column**（NDHW 空間存取元素數）、**Channels-per-Pixel**。corner 為 16-bit 有號值，範圍依維度：3D [-2¹⁵, 2¹⁵-1]、4D [-2⁷, 2⁷-1]、5D [-2⁴, 2⁴-1]；im2col offset 範圍：3D [0, 2¹⁶-1]、4D [0, 2⁸-1]、5D [0, 2⁵-1]。
- N 與 C 維的座標是起始偏移；DHW 維的座標是卷積 filter 基準位置（必須在 bounding box 內），再加上 im2col offsets。
- traversal stride 在 im2col 模式**不影響存取元素總數**（由 Pixels-per-Column 決定），只影響 D/H/W 的走訪間距。越界時同樣可 zero fill 或 OOB-NaN fill。
### 5.5.5 Interleave layout
- 支援：無 interleave（NDHWC）、8 byte interleave（NC/8DHWC8，C8 在每通道 2B 下佔 16 byte）、16 byte interleave（NC/16HWC16，每通道 4B 下佔 32 byte）。C 資訊分成 16/32 byte 的 slice；通道數非倍數時最後一個 slice 補 0；僅支援 3D/4D/5D。
### 5.5.6 Swizzling Modes
- 為了存取效能，shared memory 內資料佈局可與 global 不同（以 16 byte 為一個元素做排列）：**no swizzle**、**32 byte swizzle**（起始位址 256 byte 對齊）、**64 byte swizzle**（512 byte 對齊）、**128 byte swizzle**（1024 byte 對齊）。pattern 為依列做 XOR 式的元素置換（例如 32B：`0 1 2 3 4 5 6 7` → `1 0 3 2 5 4 7 6`）並重複。
### 5.5.7 Tensor-map
- **128 byte 的不透明物件**，位於 `.const`、`.param`（kernel 參數）或 `.global`，描述 tensor 屬性與存取屬性；以 CUDA API 建立（參考 Programming Guide）。

---
上一章：[[CUDA-PTX-Ch04-Syntax]]｜索引：[[PTX/_index|PTX ISA 索引]]｜下一章：[[CUDA-PTX-Ch06-InstructionOperands]]
