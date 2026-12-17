---
title: "CUDA C Best Practices Guide Ch15 - CUDA Compatibility Developer's Guide"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#cuda-compatibility-developer-s-guide"
author: ""
published: ""
created: 2026-11-07
description: "CUDA 相容性開發指南：Toolkit 版本語義、Source vs Binary 相容性、cubin 相容性規則、Minor Release 相容性策略與 PTX/NVRTC 動態編譯。"
categorization: "GPU/CUDA/部署相容性"
tags:
  - CUDA
  - BestPractices
  - 相容性
  - CUDAToolkit
  - 版本管理
  - PTX
  - NVRTC
---

## 章節概覽

CUDA 採用月度發版週期，相容性機制讓使用者無需更新完整 Driver Stack 就能使用新版 CUDA。

---

## CUDA 軟體環境三層架構

```
應用程式
    ↓
CUDA Toolkit（Libraries + Runtime + Tools）
    ↓
CUDA Driver（User-mode，libcuda.so）
    ↓
NVIDIA GPU Driver（Kernel-mode）
```

> Linux 系統上，CUDA Driver 與 Kernel-mode Driver 一起封裝在 NVIDIA Display Driver 套件中。

---

## 15.1 CUDA Toolkit 版本語義（Semantic Versioning）

CUDA 11+ 採用語義化版本：`X.Y.Z`

| 版本號 | 意義 |
|--------|------|
| **X（Major）** | API 破壞性變更，Binary Compatibility 中斷 |
| **Y（Minor）** | 新增 API、棄用舊 API，Source 相容性可能中斷，但 Binary 相容性維持 |
| **Z（Patch）** | Bug 修復與更新 |

---

## 15.2 Source Compatibility（原始碼相容性）

**定義**：針對舊版 SDK 編寫的應用程式，使用新版 SDK 重新**編譯**後仍可正常運作。

**CUDA 的立場**：CUDA Driver API 和 Runtime API **不保證 Source 相容性**：
- API 可能被棄用（Deprecated）和移除
- 舊版 Toolkit 編譯的程式可能需要修改才能用新版 Toolkit 重編
- 透過棄用通知和文件告知開發者即將發生的變更

---

## 15.3 Binary Compatibility（二進位相容性）

**定義**：針對舊版函式庫編譯的應用程式，動態連結到新版函式庫後仍可運作。

**CUDA Driver API** 有版本化的 C-style ABI：
- CUDA 3.2 編譯的應用程式可在 CUDA 11.0 的 Driver 上運行 ✅
- Driver API 是 Binary-compatible 但**不是** Source-compatible

### Minimum Driver Version 需求

| CUDA Toolkit 版本 | 最低 Driver 版本 |
|------------------|----------------|
| CUDA 11.0 | R450 |
| CUDA 11.1 | R450（Enhanced Compatibility） |
| CUDA 11.x | 同 11.0（Minor Release 不提升最低 Driver） |

**常見錯誤**：CUDA 11.1 編譯的程式在 R418（CUDA 10.1 Driver）上運行 → `initialization error`。

---

### 15.3.1 cubin 二進位相容性

**規則**：cubin（CUDA Binary）以 Compute Capability 為單位：
- CC X.y 的 cubin **可以**在 CC X.z（z≥y）的 GPU 上運行（同 Major，更高 Minor）
- **不可**向下相容（CC 7.5 的 cubin 不能在 CC 7.0 GPU 上運行）
- **不可**跨 Major（CC 7.x 的 cubin 不能在 CC 8.x GPU 上運行）

**跨架構移植**：使用 PTX（虛擬 ISA）+ JIT 編譯：
```bash
# 同時生成特定架構的 cubin 和通用 PTX
nvcc -gencode arch=compute_70,code=sm_70 \
     -gencode arch=compute_80,code=sm_80 \
     -gencode arch=compute_89,code=compute_89 \  # PTX for future devices
     mykernel.cu
```

---

## 15.4 CUDA Minor Version 相容性

CUDA 11+ Enhanced Compatibility 的核心：
- 在同一 Major 版本內（如 11.x），Minor Release 維持 Binary 相容性
- Runtime 不再強制每次 Minor Release 都需要更新 Driver

**實際效果**：CUDA 11.1 靜態連結 cudart 的應用程式可在 CUDA 11.0 Driver 上運行：

```
CUDA Driver Version / Runtime Version: 11.0 / 11.1 → Result = PASS ✅
```

---

### 15.4.1.1 處理新 CUDA 功能的 Driver API

部分 CUDA API 不需要新 Driver（如 `cudaDeviceSynchronize`），但部分新 API 需要。

**最佳實踐**：執行時查詢功能是否可用：

```c
static bool hostRegisterFeatureSupported = false;
cudaDeviceGetAttribute(&hostRegisterFeatureSupported,
                       cudaDevAttrHostRegisterSupported, 0);

void myFunc(int *ptr) {
    if (hostRegisterFeatureSupported) {
        cudaHostRegister(ptr, size, flags);
        // ...使用新功能...
    } else {
        // fallback：cudaMalloc + cudaMemcpy
    }
}
```

**或**：直接檢查版本，不支援時回傳錯誤：
```c
#define MIN_VERSION 11010
cudaError_t foo() {
    int version = 0;
    cudaGetDriverVersion(&version);
    if (version < MIN_VERSION)
        return CUDA_ERROR_INSUFFICIENT_DRIVER;
    // 繼續執行
}
```

新錯誤碼：`cudaErrorCallRequiresNewerDriver`

---

### 15.4.1.2 使用 PTX

PTX = Parallel Thread Execution，CUDA 的虛擬 ISA，由 CUDA Driver JIT 編譯成目標架構代碼。

**問題**：新版 nvcc 生成的 PTX 可能不被舊版 Driver 的 JIT 支援。

**解決方案**：使用靜態 PTX JIT 編譯器（`nvptxcompiler_static`）或 NVRTC 預先編譯成特定架構：

```c
// 使用 nvPTXCompiler API 將 PTX 編譯為 ELF（目標架構 sm_80）
const char* compile_options[] = { "--gpu-name=sm_80", "--device-debug" };
nvPTXCompilerCreate(&compiler, strlen(ptxCode), ptxCode);
nvPTXCompilerCompile(compiler, 2, compile_options);
nvPTXCompilerGetCompiledProgram(compiler, (void*)elf);
```

---

### 15.4.1.3 動態代碼生成（NVRTC）

**NVRTC**（NVIDIA Runtime Compilation）= 執行時期 CUDA C++ 編譯函式庫。

**CUDA 11.1+ 新功能**：NVRTC 可直接生成 cubin（不只是 PTX）：

```c
// 使用 -arch=sm_70 生成 cubin（而非 compute_70 生成 PTX）
#ifdef USE_CUBIN
    const char *opts[] = {"-arch=sm_70"};  // 生成 cubin
    nvrtcGetCUBINSize(prog, &codeSize);
    nvrtcGetCUBIN(prog, code);
#else
    const char *opts[] = {"-arch=compute_70"};  // 生成 PTX
    nvrtcGetPTXSize(prog, &codeSize);
    nvrtcGetPTX(prog, code);
#endif
// 載入並執行
cuModuleLoadDataEx(&module, code, 0, 0, 0);
cuModuleGetFunction(&kernel, module, "hello");
cuLaunchKernel(kernel, ...);
```

> ⚠️ Relocatable Objects（`cuLink*` API）目前不支援 Enhanced Compatibility，需要匹配版本的 Driver。

---

### 15.4.1.4 建構 Minor Version 相容函式庫的建議

| 建議 | 說明 |
|------|------|
| 靜態連結 CUDA Runtime | 最小化外部依賴 |
| 遵循語義化版本（SemVer）| ABI 破壞 → 升 Major；新增 API → 升 Minor |
| 不暴露可能改變的 ABI 結構 | 改用帶有 size 欄位的指標 |
| 條件式使用新功能 | 提供 fallback 給舊 Driver |
| 動態連結庫版本需 ≥ 所有元件所需版本 | 若連結 CUDA 11.2 的共享庫，最終 link 需 ≥ 11.2 Runtime |

---

### 15.4.1.5 應用程式取得 Minor Version 相容性的建議

1. **靜態連結 cudart**（`-cudart static`）
2. **使用 `cuGetProcAddress`** API 進行 Driver API 動態查詢
3. 查詢第三方函式庫的 Release Notes 確認是否支援 Minor Version 相容性

---

## 相容性矩陣摘要

| 場景 | Source 相容 | Binary 相容 |
|------|------------|------------|
| 同 Major，不同 Minor（CUDA 11.0 → 11.x）| ✅ 通常可以 | ✅ 是 |
| 不同 Major（CUDA 10.x → 11.x）| ⚠️ 可能需修改 | ✅ Driver API ABI |
| cubin 同 CC Major，Minor 升級（7.0 → 7.5）| N/A | ✅ 是（z≥y）|
| cubin 跨 CC Major（7.x → 8.x）| N/A | ❌ 否，需重編 |

## 相關章節

- [[CUDA-BestPractices-14-UnderstandingProgrammingEnvironment]]：Compute Capability 基礎
- [[CUDA-BestPractices-16-PreparingForDeployment]]：部署建議
