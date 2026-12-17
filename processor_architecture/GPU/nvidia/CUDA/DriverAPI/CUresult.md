---
title: CUresult（CUDA Driver API 錯誤碼）
source: cuda.h（CUDA_VERSION 12060，列舉名稱 cudaError_enum）
author: NVIDIA
published:
created: 2026-10-29
description: CUresult 是 CUDA Driver API（cu* 函式）統一的回傳狀態碼，本篇依標頭檔整理各錯誤碼分群、可恢復性與錯誤檢查寫法。
categorization: GPU > NVIDIA > CUDA > Driver API > 錯誤處理
tags:
  - CUDA
  - DriverAPI
  - CUresult
  - 錯誤處理
  - cuda-h
  - 標頭檔解析
---

# CUresult（CUDA Driver API 錯誤碼）

> 相關筆記：[[SDK標頭檔閱讀教學]]、[[cuda_reference]]、[[cuviddec_h標頭檔解析]]、[[nvcuvid_h標頭檔解析]]、[[NvCodecUtils]]、[[cuFile詳細介紹]]、[[CUDA-Kernel啟動流程]]、[[cudaStream_t]]

## 1. 它是什麼

- 宣告位置：`cuda.h`，`typedef enum cudaError_enum { ... } CUresult;`
- 所有 **Driver API（`cu` 開頭）** 函式幾乎都回傳 `CUresult`，例如 `cuInit`、`cuCtxCreate`、`cuMemAlloc`、`cuLaunchKernel`、`cuStreamQuery`。
- `CUDA_SUCCESS = 0`，其餘皆為非零；**成功與否只能用 `== CUDA_SUCCESS` 判斷**，不要寫成 `if (ret)` 以外的假設（例如 `CUDA_ERROR_NOT_READY` 不是真正的錯誤）。
- 與 Runtime API 的 `cudaError_t` 是**不同的列舉**，數值不一定對應（Runtime 的 `cudaSuccess` 同為 0，但其餘請以各自標頭為準）。詳見 [[cudaError_t]]（待建立）。

### 兩個轉字串函式

```cpp
CUresult cuGetErrorName  (CUresult error, const char **pStr); // 取得列舉名稱，如 "CUDA_ERROR_OUT_OF_MEMORY"
CUresult cuGetErrorString(CUresult error, const char **pStr); // 取得人類可讀描述
```

- 兩者本身也回傳 `CUresult`；**不認得的錯誤碼會回傳 `CUDA_ERROR_INVALID_VALUE`，且 `*pStr` 被設為 NULL**，所以使用前必須檢查指標。
- 回傳的字串由 driver 持有，**不需要也不可以 free**。

## 2. 數值分群（百位數就是類別）

標頭檔的編號有明顯的百位分群，讀 log 時看到數字就能先猜出方向。

### 2.1 0–8：成功與 Profiler（舊）

| 值 | 名稱 | 說明 |
|---|---|---|
| 0 | `CUDA_SUCCESS` | 成功；查詢類呼叫（`cuEventQuery`、`cuStreamQuery`）代表**操作已完成** |
| 1 | `CUDA_ERROR_INVALID_VALUE` | 參數超出可接受範圍，最常見的呼叫端 bug |
| 2 | `CUDA_ERROR_OUT_OF_MEMORY` | 記憶體或其他資源配置失敗 |
| 3 | `CUDA_ERROR_NOT_INITIALIZED` | 沒呼叫 `cuInit()` 或初始化失敗 |
| 4 | `CUDA_ERROR_DEINITIALIZED` | driver 正在關閉（程式結束階段的解構順序問題常見） |
| 5 | `CUDA_ERROR_PROFILER_DISABLED` | 在外部 profiling 工具下執行，內建 profiler 未啟用 |
| 6–8 | `PROFILER_NOT_INITIALIZED / ALREADY_STARTED / ALREADY_STOPPED` | **CUDA 5.0 起已 deprecated**，不再回傳 |

### 2.2 34、46、100–102：驅動與裝置

| 值 | 名稱 | 說明 |
|---|---|---|
| 34 | `CUDA_ERROR_STUB_LIBRARY` | 載入的是 **stub 版 libcuda**（例如 Docker build 階段或連結到 `lib64/stubs`），不是真正的 driver |
| 46 | `CUDA_ERROR_DEVICE_UNAVAILABLE` | 裝置暫時不可用，常因 compute mode 為 `EXCLUSIVE_PROCESS` 或 `PROHIBITED` |
| 100 | `CUDA_ERROR_NO_DEVICE` | driver 偵測不到任何 CUDA 裝置 |
| 101 | `CUDA_ERROR_INVALID_DEVICE` | device ordinal 不合法，或該動作對此裝置無效 |
| 102 | `CUDA_ERROR_DEVICE_NOT_LICENSED` | Grid（vGPU）授權未套用 |

### 2.3 200–225：Context、Module、PTX/JIT

| 值 | 名稱 | 說明 |
|---|---|---|
| 200 | `INVALID_IMAGE` | kernel image 或 module 無效 |
| 201 | `INVALID_CONTEXT` | 目前執行緒沒綁 context、context 已被 `cuCtxDestroy`，或混用不同 API 版本；green context 沒用 `cuCtxFromGreenCtx` 轉換也會出現 |
| 202 | `CONTEXT_ALREADY_CURRENT` | **CUDA 3.2 起 deprecated** |
| 205 / 206 | `MAP_FAILED` / `UNMAP_FAILED` | map、unmap（註冊）失敗 |
| 207 | `ARRAY_IS_MAPPED` | array 仍被 map，不能銷毀 |
| 208 / 211 | `ALREADY_MAPPED` / `NOT_MAPPED` | 資源已 map／尚未 map |
| 209 | `NO_BINARY_FOR_GPU` | 沒有適用此 GPU 的 kernel image（編譯時 `-arch` / `-gencode` 沒涵蓋此架構） |
| 210 | `ALREADY_ACQUIRED` | 資源已被取得 |
| 212 / 213 | `NOT_MAPPED_AS_ARRAY` / `NOT_MAPPED_AS_POINTER` | 已 map 的資源不能以 array／pointer 存取 |
| 214 | `ECC_UNCORRECTABLE` | 執行中偵測到不可更正的 ECC 錯誤 |
| 215 | `UNSUPPORTED_LIMIT` | `CUlimit` 不被此裝置支援 |
| 216 | `CONTEXT_ALREADY_IN_USE` | context 一次只能綁一個 CPU 執行緒，但已被綁定 |
| 217 | `PEER_ACCESS_UNSUPPORTED` | 這組裝置之間不支援 peer access |
| 218 | `INVALID_PTX` | PTX JIT 編譯失敗 |
| 219 | `INVALID_GRAPHICS_CONTEXT` | OpenGL／DirectX context 錯誤 |
| 220 | `NVLINK_UNCORRECTABLE` | 不可更正的 NVLink 錯誤 |
| 221 | `JIT_COMPILER_NOT_FOUND` | 找不到 PTX JIT 編譯器函式庫 |
| 222 | `UNSUPPORTED_PTX_VERSION` | PTX 由不支援的 toolchain 編譯 |
| 223 | `JIT_COMPILATION_DISABLED` | PTX JIT 被停用 |
| 224 | `UNSUPPORTED_EXEC_AFFINITY` | `CUexecAffinityType` 不被支援 |
| 225 | `UNSUPPORTED_DEVSIDE_SYNC` | 要 JIT 的程式碼含有不支援的 device 端 `cudaDeviceSynchronize` 呼叫 |

### 2.4 300–304：原始碼、檔案、OS

| 值 | 名稱 | 說明 |
|---|---|---|
| 300 | `INVALID_SOURCE` | device kernel 原始碼無效，含 device 端編譯／連結錯誤 |
| 301 | `FILE_NOT_FOUND` | 指定的檔案不存在（例如 `cuModuleLoad` 路徑錯） |
| 302 | `SHARED_OBJECT_SYMBOL_NOT_FOUND` | 共享物件連結符號解析失敗 |
| 303 | `SHARED_OBJECT_INIT_FAILED` | 共享物件初始化失敗 |
| 304 | `OPERATING_SYSTEM` | OS 呼叫失敗 |

### 2.5 400–402：Handle 與狀態

| 值 | 名稱 | 說明 |
|---|---|---|
| 400 | `INVALID_HANDLE` | 傳入的資源 handle 無效（`CUstream`、`CUevent` 這類 opaque type）。見 [[C++_Opaque_Handle_不透明控制程式碼）]] |
| 401 | `ILLEGAL_STATE` | 資源所處狀態不允許此操作 |
| 402 | `LOSSY_QUERY` | 自省（introspect）物件時會遺失重要資訊：物件用了比查詢 API 更新的功能，或漏傳可選的回傳參數 |

### 2.6 500、600：查找與非同步

| 值 | 名稱 | 說明 |
|---|---|---|
| 500 | `NOT_FOUND` | 找不到具名符號（全域／常數變數、driver 函式、texture、surface） |
| 600 | `NOT_READY` | **非真正錯誤**：先前非同步操作尚未完成。`cuEventQuery`、`cuStreamQuery` 會回傳 |

### 2.7 700–720：Kernel 執行期例外（最重要）

| 值 | 名稱 | 說明 | 之後還能用 CUDA？ |
|---|---|---|---|
| 700 | `ILLEGAL_ADDRESS` | load／store 到無效位址 | 否（sticky） |
| 701 | `LAUNCH_OUT_OF_RESOURCES` | 啟動資源不足：參數太多／大小錯、或每 block thread 數超過 kernel 暫存器數量允許 | 一般可繼續 |
| 702 | `LAUNCH_TIMEOUT` | kernel 執行太久（啟用 watchdog 時，見 `CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT`） | 否（sticky） |
| 703 | `LAUNCH_INCOMPATIBLE_TEXTURING` | texturing 模式不相容 | 一般可繼續 |
| 704 / 705 | `PEER_ACCESS_ALREADY_ENABLED` / `NOT_ENABLED` | peer access 重複啟用／未啟用就停用 | 可繼續 |
| 708 | `PRIMARY_CONTEXT_ACTIVE` | 該裝置的 primary context 已初始化 | 可繼續 |
| 709 | `CONTEXT_IS_DESTROYED` | 目前 context 已被銷毀，或是尚未初始化的 primary context | — |
| 710 | `ASSERT` | device 端 assert 觸發；**context 必須銷毀**，其下所有 device 記憶體失效 | 需重建 context |
| 711 | `TOO_MANY_PEERS` | peer access 硬體資源用完 | 可繼續 |
| 712 / 713 | `HOST_MEMORY_ALREADY_REGISTERED` / `NOT_REGISTERED` | `cuMemHostRegister` 重複註冊／`cuMemHostUnregister` 傳了未註冊指標 | 可繼續 |
| 714 | `HARDWARE_STACK_ERROR` | 堆疊損毀或超出堆疊大小限制 | 否（sticky） |
| 715 | `ILLEGAL_INSTRUCTION` | 執行到非法指令 | 否（sticky） |
| 716 | `MISALIGNED_ADDRESS` | load／store 位址未對齊。見 [[CPP&CUDA資料對齊]] | 否（sticky） |
| 717 | `INVALID_ADDRESS_SPACE` | 指令只能用於特定位址空間（global／shared／local）卻給了別的 | 否（sticky） |
| 718 | `INVALID_PC` | program counter 超出位址空間 | 否（sticky） |
| 719 | `LAUNCH_FAILED` | device 端通用例外，常見原因：解參考無效 device 指標、shared memory 越界 | 否（sticky） |
| 720 | `COOPERATIVE_LAUNCH_TOO_LARGE` | cooperative launch 的 block 數超過「每 SM 最大 active blocks × SM 數」 | 可繼續 |

> **sticky error（黏性錯誤）**：標頭檔對 700、702、714–719 明確寫「leaves the process in an inconsistent state … process must be terminated and relaunched」，之後同 process 的所有 CUDA 呼叫都會回傳同一個錯誤，只能結束 process 重啟。

### 2.8 800–812：權限、系統、MPS、CDP

| 值 | 名稱 | 說明 |
|---|---|---|
| 800 | `NOT_PERMITTED` | 操作不被允許（例如執行期設定只能啟動前設定的屬性） |
| 801 | `NOT_SUPPORTED` | 目前系統或裝置不支援此操作 |
| 802 | `SYSTEM_NOT_READY` | 系統尚未準備好執行 CUDA（例如必要的 driver daemon 沒有正常執行，細節見各系統的使用手冊） |
| 803 | `SYSTEM_DRIVER_MISMATCH` | 顯示驅動與 CUDA driver 版本不一致 |
| 804 | `COMPAT_NOT_SUPPORTED_ON_DEVICE` | 系統用了 forward compatibility，但可見硬體不支援；可用 `CUDA_VISIBLE_DEVICES` 限制可見裝置 |
| 805–809 | `MPS_CONNECTION_FAILED / RPC_FAILURE / SERVER_NOT_READY / MAX_CLIENTS_REACHED / MAX_CONNECTIONS_REACHED` | MPS（Multi-Process Service）連線、RPC、server 就緒狀態與資源上限問題 |
| 810 | `MPS_CLIENT_TERMINATED` | MPS client 被 server 終止，必須重啟 process |
| 811 / 812 | `CDP_NOT_SUPPORTED` / `CDP_VERSION_MISMATCH` | Dynamic Parallelism 在目前配置（如 MPS）下不支援／版本互動不支援 |

### 2.9 900–915、999：Stream Capture、Graph、其他

| 值 | 名稱 | 說明 |
|---|---|---|
| 900 | `STREAM_CAPTURE_UNSUPPORTED` | stream 正在 capture 時不允許此操作 |
| 901 | `STREAM_CAPTURE_INVALIDATED` | 先前錯誤使目前 capture 序列失效 |
| 902 | `STREAM_CAPTURE_MERGE` | 會把兩條獨立 capture 序列合併 |
| 903 | `STREAM_CAPTURE_UNMATCHED` | capture 不是在這個 stream 開始的 |
| 904 | `STREAM_CAPTURE_UNJOINED` | capture 序列有 fork 沒 join 回主 stream |
| 905 | `STREAM_CAPTURE_ISOLATION` | 會產生跨越 capture 邊界的依賴（只有隱含的 in-stream 順序可跨界） |
| 906 | `STREAM_CAPTURE_IMPLICIT` | 對 `cudaStreamLegacy` 產生被禁止的隱含依賴 |
| 907 | `CAPTURED_EVENT` | 事件最後被記錄在 capturing 的 stream，不能做此操作 |
| 908 | `STREAM_CAPTURE_WRONG_THREAD` | 非 `CU_STREAM_CAPTURE_MODE_RELAXED` 的 capture 在別的執行緒被 `cuStreamEndCapture` |
| 909 | `TIMEOUT` | wait 操作的 timeout 已逾時 |
| 910 | `GRAPH_EXEC_UPDATE_FAILURE` | graph 更新違反已實例化 graph 的更新限制 |
| 911 | `EXTERNAL_DEVICE` | CUDA 以外的裝置發出非同步錯誤；sticky，需重啟 process |
| 912 | `INVALID_CLUSTER_SIZE` | cluster 設定錯誤導致 kernel 啟動失敗 |
| 913 | `FUNCTION_NOT_LOADED` | 呼叫需要「已載入函式」的 API，但 function handle 尚未載入（lazy loading 相關） |
| 914 | `INVALID_RESOURCE_TYPE` | 傳入的資源類型不適用此操作 |
| 915 | `INVALID_RESOURCE_CONFIGURATION` | 資源不足或不適用此操作 |
| 999 | `UNKNOWN` | 未知的內部錯誤 |

## 3. 實務上的處理分類

把上百個錯誤碼收斂成四種處理策略：

| 類別 | 代表錯誤碼 | 建議處理 |
|---|---|---|
| 非錯誤（輪詢中） | `NOT_READY` | 繼續輪詢或改用 `cuStreamSynchronize` |
| 呼叫端 bug | `INVALID_VALUE`、`INVALID_HANDLE`、`INVALID_CONTEXT`、`ILLEGAL_STATE`、`NOT_INITIALIZED` | 修程式；debug 版直接中止 |
| 環境／資源問題 | `OUT_OF_MEMORY`、`NO_DEVICE`、`DEVICE_UNAVAILABLE`、`STUB_LIBRARY`、`SYSTEM_DRIVER_MISMATCH`、`NO_BINARY_FOR_GPU` | 回報環境問題，可能降級或換裝置 |
| 致命（sticky） | 700、702、714–719、710、810、911 | 立即記錄 log、結束 process 由外部重啟 |

## 4. 範例程式碼

以下僅用 `<stdio.h>` 輸出訊息，其餘邏輯不使用 C++ 標準函式庫。

### 4.1 錯誤檢查巨集（含檔案、行號、錯誤名稱）

```cpp
#include <cuda.h>
#include <stdio.h>

// 將 CUresult 轉成可讀文字並印出位置。
// 為什麼用 do { } while(0)：確保巨集在 if/else 後面使用時仍是單一敘述。
// 為什麼不直接呼叫 exit：錯誤處理策略（中止或回傳）交給呼叫端決定，這裡只負責「回報」。
static inline bool cuCheck(CUresult r, const char* expr, const char* file, int line)
{
    if (r == CUDA_SUCCESS) return true;

    const char* name = nullptr;
    const char* msg  = nullptr;
    // 兩個查詢函式對未知錯誤碼會回傳 INVALID_VALUE 且字串為 NULL，所以要自己補預設值
    if (cuGetErrorName(r, &name)   != CUDA_SUCCESS || !name) name = "UNKNOWN_ERROR_CODE";
    if (cuGetErrorString(r, &msg)  != CUDA_SUCCESS || !msg)  msg  = "(no description)";

    fprintf(stderr, "[CU] %s:%d  %s\n     -> %s (%d): %s\n",
            file, line, expr, name, (int)r, msg);
    return false;
}

#define CU_OK(expr) cuCheck((expr), #expr, __FILE__, __LINE__)
```

- `__FILE__`、`__LINE__` 的用法見 [[C++_預定義巨集_FILE_LINE_func]]。
- `#expr` 把傳入的運算式變成字串，log 上就能直接看到是哪一行 API 失敗。

### 4.2 自行分類錯誤碼

```cpp
enum class CuErrClass : unsigned char {
    Ok,          // CUDA_SUCCESS
    NotReady,    // 非同步尚未完成（不是錯誤）
    UserBug,     // 呼叫端用法錯誤
    Environment, // 環境、驅動、資源問題
    Fatal        // sticky，必須重啟 process
};

// 只用 switch，不依賴任何標準函式庫。
// 刻意不寫 default 分支的細節判斷：新版 CUDA 增加的未知碼歸類為 Environment，
// 避免把未知情況誤判成可繼續執行。
static CuErrClass classify(CUresult r)
{
    switch (r) {
    case CUDA_SUCCESS:   return CuErrClass::Ok;
    case CUDA_ERROR_NOT_READY: return CuErrClass::NotReady;

    case CUDA_ERROR_INVALID_VALUE:
    case CUDA_ERROR_INVALID_HANDLE:
    case CUDA_ERROR_INVALID_CONTEXT:
    case CUDA_ERROR_ILLEGAL_STATE:
    case CUDA_ERROR_NOT_INITIALIZED:
        return CuErrClass::UserBug;

    // 標頭檔註明「process must be terminated and relaunched」的錯誤
    case CUDA_ERROR_ILLEGAL_ADDRESS:
    case CUDA_ERROR_LAUNCH_TIMEOUT:
    case CUDA_ERROR_HARDWARE_STACK_ERROR:
    case CUDA_ERROR_ILLEGAL_INSTRUCTION:
    case CUDA_ERROR_MISALIGNED_ADDRESS:
    case CUDA_ERROR_INVALID_ADDRESS_SPACE:
    case CUDA_ERROR_INVALID_PC:
    case CUDA_ERROR_LAUNCH_FAILED:
    case CUDA_ERROR_ASSERT:
    case CUDA_ERROR_MPS_CLIENT_TERMINATED:
    case CUDA_ERROR_EXTERNAL_DEVICE:
        return CuErrClass::Fatal;

    default:
        return CuErrClass::Environment;
    }
}
```

### 4.3 輪詢 `cuStreamQuery`，區分「未完成」與「真的失敗」

```cpp
// 回傳 true 表示 stream 上所有工作已完成。
// 回傳 false 且 *failed = true 表示發生真正錯誤。
static bool streamDone(CUstream s, bool* failed)
{
    *failed = false;
    CUresult r = cuStreamQuery(s);
    if (r == CUDA_SUCCESS)         return true;   // 全部完成
    if (r == CUDA_ERROR_NOT_READY) return false;  // 還在跑，不是錯誤
    *failed = true;                                // 其他才是真正錯誤
    CU_OK(r);                                      // 印出細節
    return false;
}
```

- 若直接寫 `if (cuStreamQuery(s) != CUDA_SUCCESS) { 錯誤處理 }`，會把「尚未完成」誤判成失敗，這是新手最常見的錯誤。

### 4.4 驗證環境：初始化與取得 device

```cpp
int main()
{
    if (!CU_OK(cuInit(0))) {
        // NO_DEVICE、STUB_LIBRARY、SYSTEM_DRIVER_MISMATCH 都會在這裡出現，
        // 在容器內遇到 STUB_LIBRARY（34）通常表示 libcuda 是 stub，沒有掛載真正的 driver
        return 1;
    }

    CUdevice dev;
    if (!CU_OK(cuDeviceGet(&dev, 0))) return 1;

    CUcontext ctx;
    if (!CU_OK(cuCtxCreate(&ctx, 0, dev))) return 1;

    CUdeviceptr p;  // device 端位址在 Driver API 用 CUdeviceptr，不是 void*
    if (!CU_OK(cuMemAlloc(&p, 1u << 20))) { cuCtxDestroy(ctx); return 1; }

    cuMemFree(p);
    cuCtxDestroy(ctx);
    return 0;
}
```

編譯：`g++ test.cpp -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcuda -o test`（注意是連結 `-lcuda`，Driver API 在 `libcuda.so`，不是 `libcudart`）。

## 5. 容易混淆的重點

- **`cuda.h` 的 `CUresult` 與 `cuda_runtime.h` 的 `cudaError_t` 不同**，不可互相強制轉型後直接比較。
- **非同步錯誤延後回報**：kernel 內的錯誤（700、719 等）通常在「之後某個」同步或查詢呼叫才回傳，不一定出現在 `cuLaunchKernel` 本身。除錯時可暫時在每次 launch 後加 `cuCtxSynchronize()` 定位。
- **sticky 錯誤之後的所有呼叫都會回同一個碼**，log 上看到連續大量相同錯誤時，應往前找**第一個**錯誤。
- **`DEINITIALIZED`（4）** 常出現在 process 結束時全域物件解構順序不當，driver 已先關閉才釋放資源。
- 其他函式庫（例如 [[cuFile詳細介紹]] 的 `CUfileError_t`、[[NvDecoder類別解析]] 使用的 NVDEC API）常會在自己的錯誤結構中內含或轉換 `CUresult`，排查時先取出 `CUresult` 再查表最直接。

## 6. 待補與延伸

- [[cudaError_t]]（Runtime API 錯誤碼對照）
- [[CUDA_Driver_API]]（Driver API 總覽，目前不存在，建議新增）
- [[CUDA-ROCm_Dual_backend]]：跨後端時錯誤碼需要統一抽象，可用 4.2 的分類當中介層
