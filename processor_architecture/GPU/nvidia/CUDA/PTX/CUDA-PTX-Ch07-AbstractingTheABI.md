---
title: PTX ISA Ch07 - Abstracting the ABI
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#abstracting-the-abi
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: PTX 如何抽象化 ABI：.func 宣告與定義、.param/.reg 參數傳遞規則、結構展平、variadic 與 alloca。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - ABI
  - function
  - call
  - alloca
---

# 第 7 章 Abstracting the ABI

> 官方章節：7. Abstracting the ABI（7.1 Function Declarations and Definitions〔7.1.1 Changes from PTX ISA Version 1.x〕、7.2 Variadic Functions、7.3 Alloca）
> 相關：[[CUDA-PTX-Ch05-StateSpacesTypesVariables]]、[[CUDA-PTX-Ch11-Directives]]

- PTX 不暴露特定的呼叫慣例、stack 佈局與 ABI 細節，而是提供較高階的抽象、支援多種 ABI 實作。產生符合 CUDA ABI 的 PTX 請參考 *PTX Writers Guide to Interoperability*。

## 7.1 Function Declarations and Definitions
- 以 `.func` 宣告／定義函式。宣告 = 選用回傳參數 + 函式名 + 選用輸入參數（原型）；定義另含函式本體。
- 最簡單的函式：
```ptx
.func foo { ...  ret; }
    call foo;     // call 隱含儲存返回位址；ret 回到 call 的下一條指令
```
- 純量／向量基本型別的輸入與回傳參數可用暫存器變數：
```ptx
.func (.reg .u32 %res) inc_ptr ( .reg .u32 %ptr, .reg .u32 %inc )
{  add.u32 %res, %ptr, %inc;  ret;  }
    call (%r1), inc_ptr, (%r1,4);
```
- **使用 ABI 時，`.reg` 參數至少 32 bit**；來源語言的次字組（sub-word）純量應提升成 32-bit 暫存器，或用 `.param` byte array。
- C 結構／union 會**展平**成暫存器或 byte array，以 `.param` 記憶體表示。例如 `struct { double dbl; char c[4]; }` 變成 **12 byte、8 byte 對齊**的 byte array（讓 `.f64` 欄位存取對齊）：
```ptx
.func (.reg .s32 out) bar (.reg .s32 x, .param .align 8 .b8 y[12])
{
    .reg .f64 f1;   .reg .b32 c1, c2, c3, c4;
    ld.param.f64 f1, [y+0];
    ld.param.b8  c1, [y+8];   // ... c2..c4 = [y+9..11]
}
```
- `.param` 在此有兩種用法：被呼叫函式的**形式參數**，以及呼叫端本體內宣告、用來組合要傳遞的結構。
- **呼叫端限制**：
  - 引數可為 `.param`、`.reg` 變數或常數。
  - 形式參數是 `.param` byte array 時，引數必須也是同型別、大小、對齊相符的 `.param` byte array，且須宣告在呼叫者的區域範圍。
  - 形式參數是純量／向量時，引數可為相符型別大小的 `.param`／`.reg` 變數，或可用該型別表示的常數。
  - 傳引數用的 `st.param` 必須**緊鄰在對應 `call` 之前**；收回傳值的 `ld.param` 必須**緊接在 `call` 之後**，其間不可有控制流程改變。
- **被呼叫端**：輸入／回傳參數可為 `.param` 或 `.reg`；`.param` 參數對齊須為 1、2、4、8 或 16 byte；`.reg` 參數至少 32 bit。非 ABI 模式下 `.reg` 可傳遞次字組物件（舊版相容）。
- 選 `.reg` 或 `.param` **不決定**參數最終是走實體暫存器還是 stack；對應由 ABI 依參數順序、大小、對齊決定。

### 7.1.1 Changes from PTX ISA Version 1.x
- PTX 1.x：形式參數限 `.reg`，不支援陣列參數；結構展平成多個暫存器，並支援多個回傳值。
- **PTX 2.0 起**：形式參數可在 `.reg` 或 `.param`，`.param` 支援陣列；目標 **sm_20 以上**函式限單一回傳值，放不下的物件用 `.param` byte array 回傳。
- stack-based ABI 只針對 sm_20 以上。PTX 3.0 以前允許模組範圍的 `.reg`/`.local`；使用 ABI 時 3.0 起禁止，限函式範圍。

## 7.2 Variadic Functions
- 原本未實作的 variadic 支援已從規格移除。PTX 6.0 支援把**未指定大小的陣列參數**傳給函式，可據此實作 variadic（見 `.func` 指示詞）。

## 7.3 Alloca
- `alloca` 在每執行緒的 local stack 上**執行期配置**空間，以回傳的指標用 `ld.local`/`st.local` 存取；`stacksave` 讀取 stack pointer、`stackrestore` 還原，用來釋放 alloca 配置的記憶體。（見 [[CUDA-PTX-Ch09-InstructionSet]] 的 Stack Manipulation Instructions）
- **預覽功能**：這三個指令在 PTX 7.3 為 preview feature，細節可能更動、不保證向後相容。

---
上一章：[[CUDA-PTX-Ch06-InstructionOperands]]｜索引：[[PTX/_index|PTX ISA 索引]]｜下一章：[[CUDA-PTX-Ch08-MemoryConsistencyModel]]
