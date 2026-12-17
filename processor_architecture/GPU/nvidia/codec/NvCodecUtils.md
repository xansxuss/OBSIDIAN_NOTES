---
title: NvCodecUtils.h 函式功能分類與逐行解析
source: "NVIDIA Video Codec SDK／Samples/Utils/NvCodecUtils.h（使用者上傳檔案，無原始網址）"
author: NVIDIA Corporation
published:
created: 2026-10-21
description: 將 Video Codec SDK 的 NvCodecUtils.h 依錯誤檢查、執行緒、檔案讀取、YUV 轉換、IVF、計時、佇列與 GPU 函式宣告分類並逐行解說。
categorization: processor_architecture/GPU/nvidia/codec
tags:
  - NvCodecUtils
  - NVIDIA-Video-Codec-SDK
  - NVDEC
  - NVENC
  - CUDA
  - CPP
  - 執行緒同步
  - YUV色彩轉換
  - IVF容器
  - 程式碼解析
---

# NvCodecUtils.h 函式功能分類與逐行解析

> [!info] 檔案定位
> `NvCodecUtils.h` 是 NVIDIA Video Codec SDK 範例程式（`Samples/Utils/`）共用的**工具標頭檔**，本身不含編解碼邏輯，而是提供範例程式需要的雜項功能：錯誤檢查、執行緒封裝、檔案讀取、YUV 格式轉換、IVF 檔頭寫入、計時、執行緒安全佇列，以及 GPU 端色彩轉換／縮放函式的**宣告**。
> 搭配閱讀：[[NvDecoder類別解析]]、[[NVIDIA硬體解編碼器架構]]、[[x86_NVIDIA_dGPU_硬體解編碼研究筆記]]、[[SDK標頭檔閱讀教學]]

## 0. 功能分類總覽

| # | 分類 | 內容 | 原始行號 | 實作位置 |
|---|------|------|----------|----------|
| 1 | 標頭與依賴 | include、全域 logger 宣告 | L19–L34 | 本檔 |
| 2 | 錯誤檢查 | `check()` 多載、`ck()` 巨集 | L36–L126 | 本檔（inline） |
| 3 | 小工具巨集 | `MAKE_FOURCC` | L127–L129 | 本檔 |
| 4 | 執行緒封裝 | `NvThread` | L131–L171 | 本檔 |
| 5 | 跨平台相容 | `_stricmp`、`_stat64` 對應 | L173–L176 | 本檔 |
| 6 | 檔案輸入 | `BufferedFileReader`、`CheckInputFile`、`ValidateResolution` | L178–L240、L475–L491 | 本檔 |
| 7 | CPU 端 YUV 轉換 | `YuvConverter<T>` | L242–L313 | 本檔（template） |
| 8 | 容器格式 | `IVFUtils` | L315–L368 | 本檔 |
| 9 | 效能計時 | `StopWatch` | L370–L384 | 本檔 |
| 10 | 執行緒同步 | `ConcurrentQueue<T>` | L386–L473 | 本檔（template） |
| 11 | GPU 函式宣告 | 色彩轉換、位元深度、縮放、CRC | L493–L536 | 另一個 `.cu` 檔 |

```mermaid
flowchart LR
    A[錯誤檢查 ck] --> Z[NvDecoder / NvEncoder / 範例程式]
    B[BufferedFileReader] --> Z
    C[ConcurrentQueue + NvThread] --> Z
    D[StopWatch] --> Z
    E[IVFUtils] --> Z
    F[YuvConverter CPU] --> Z
    G[GPU 轉換 / 縮放宣告] --> Z
```

---

## 1. 標頭與依賴（L1–L34）

```cpp
#pragma once              // 防止同一個翻譯單元重複引入本檔（比 #ifndef 守衛簡潔）
#include <iomanip>        // std::setprecision：BufferedFileReader 輸出載入百分比時控制精度
#include <chrono>         // std::chrono：StopWatch 計時
#include <sys/stat.h>     // stat64()/struct stat64：查詢檔案大小
#include <assert.h>       // assert()：BufferedFileReader 讀取後的檢查
#include <stdint.h>       // uint8_t / uint32_t / uint64_t 等固定寬度整數
#include <string.h>       // memcpy：YuvConverter 搬移色度資料
#include "Logger.h"       // SDK 自帶的簡易日誌系統，提供 LOG(ERROR/FATAL/WARNING) 巨集
#include <ios>            // std::ios、std::streamsize
#include <sstream>        // std::stringstream / std::ostringstream：組錯誤訊息字串
#include <thread>         // std::thread：NvThread 封裝的對象
#include <list>           // std::list：ConcurrentQueue 底層容器
#include <vector>         // std::vector：IVFUtils 的輸出緩衝
#include <condition_variable> // std::condition_variable：ConcurrentQueue 的等待／喚醒

// 宣告一個「在別處定義」的全域 logger 指標。
// 每個範例程式的 main 所在檔案需要自行定義：simplelogger::Logger *logger = ...;
// LOG(...) 巨集內部就是透過這個 logger 輸出。
extern simplelogger::Logger *logger;
```

> [!warning] 隱性依賴
> 本檔使用了 `std::ifstream`、`std::mutex`、`std::invalid_argument`、`strcasecmp`，但**沒有**自行 `#include <fstream>`、`<mutex>`、`<stdexcept>`、`<strings.h>`，是靠 `Logger.h` 或其他標頭「順便」引入。自己搬到別的專案時，編譯失敗請先補這幾個標頭。

---

## 2. 錯誤檢查：`check()` 多載與 `ck()` 巨集（L36–L126）

### 2.1 設計思路

NVIDIA 各 API 的回傳錯誤型別都不同（`CUresult`、`cudaError_t`、`NVENCSTATUS`、`HRESULT`……）。這裡用 **函式多載（overload）**，讓所有型別都能用同一個入口 `ck(...)` 檢查：

1. 每個 `check()` 版本負責判斷「這個型別的成功值是什麼」。
2. 失敗時印出：錯誤名稱 + 行號 + 檔名。
3. 回傳 `bool`，呼叫端可以決定要不要中止。

每個版本都包在 `#ifdef` 裡，條件是**另一個標頭的 include 守衛巨集**是否已經被定義。這代表：
**本標頭必須在 `cuda.h`、`cuda_runtime.h`、`nvEncodeAPI.h` 等之後才 include**，否則對應的 `check()` 不會被編譯進來。

| 守衛巨集 | 來源標頭 | 啟用的 `check()` 型別 |
|----------|----------|----------------------|
| `__cuda_cuda_h__` | `cuda.h`（Driver API） | `CUresult` |
| `__CUDA_RUNTIME_H__` | `cuda_runtime.h`（Runtime API） | `cudaError_t` |
| `_NV_ENCODEAPI_H_` | `nvEncodeAPI.h` | `NVENCSTATUS` |
| `_WINERROR_` | `winerror.h`（Windows） | `HRESULT` |
| `__gl_h_` / `__GL_H__` | OpenGL 標頭 | `GLenum` |
| （無條件） | — | `int` |

### 2.2 CUDA Driver API 版本（L36–L46）

```cpp
#ifdef __cuda_cuda_h__                                   // 已包含 cuda.h 才編譯這段
inline bool check(CUresult e, int iLine, const char *szFile) {
    if (e != CUDA_SUCCESS) {                              // 只要不是成功就視為錯誤
        const char *szErrName = NULL;                     // 接收錯誤名稱字串的指標（sz = 以 \0 結尾字串）
        cuGetErrorName(e, &szErrName);                    // 把 CUresult 轉成文字，如 "CUDA_ERROR_OUT_OF_MEMORY"
        LOG(FATAL) << "CUDA driver API error " << szErrName
                   << " at line " << iLine << " in file " << szFile;  // FATAL 等級日誌
        return false;                                     // 回傳失敗
    }
    return true;                                          // 成功
}
#endif
```

- `inline`：函式定義在標頭檔，多個 `.cpp` 引入時避免違反 ODR（One Definition Rule，單一定義規則）。
- 回傳值多半被忽略，因為 `LOG(FATAL)` 在 SDK 的 `Logger.h` 中會丟出例外（行為以你手上的 `Logger.h` 為準，本檔未附）。

### 2.3 CUDA Runtime API 版本（L48–L56）

```cpp
#ifdef __CUDA_RUNTIME_H__
inline bool check(cudaError_t e, int iLine, const char *szFile) {
    if (e != cudaSuccess) {                               // Runtime API 的成功值是 cudaSuccess
        LOG(FATAL) << "CUDA runtime API error " << cudaGetErrorName(e)   // 直接用函式取得名稱字串
                   << " at line " << iLine << " in file " << szFile;
        return false;
    }
    return true;
}
#endif
```

與 Driver API 版本的差異：Runtime 的 `cudaGetErrorName()` 直接回傳字串，不用先宣告指標再取址。

### 2.4 NVENC 版本（L58–L94）

```cpp
#ifdef _NV_ENCODEAPI_H_
inline bool check(NVENCSTATUS e, int iLine, const char *szFile) {
    const char *aszErrName[] = {      // asz = array of sz；依 NVENCSTATUS 列舉順序排列的名稱表
        "NV_ENC_SUCCESS",                     // 索引 0
        "NV_ENC_ERR_NO_ENCODE_DEVICE",        // 索引 1
        "NV_ENC_ERR_UNSUPPORTED_DEVICE",      // 索引 2
        /* ……中間省略，共 26 項，順序與 nvEncodeAPI.h 的 NVENCSTATUS 列舉完全一致…… */
        "NV_ENC_ERR_RESOURCE_NOT_MAPPED",     // 索引 25
    };
    if (e != NV_ENC_SUCCESS) {                // 0 才是成功
        LOG(FATAL) << "NVENC error " << aszErrName[e]   // 直接用列舉值當陣列索引取名稱
                   << " at line " << iLine << " in file " << szFile;
        return false;
    }
    return true;
}
#endif
```

> [!warning] 注意
> `aszErrName[e]` 假設列舉值連續且從 0 開始、且不超過 25。若未來 SDK 新增狀態碼超出表長，會**陣列越界**。表中 `EVENT_NOT_REGISTERD` 的拼字錯誤是 SDK 原本就有的，不是抄寫錯誤。

### 2.5 HRESULT 版本（L96–L106）

```cpp
#ifdef _WINERROR_
inline bool check(HRESULT e, int iLine, const char *szFile) {
    if (e != S_OK) {                                      // Windows COM/DirectX 慣例：S_OK = 0
        std::stringstream stream;
        stream << std::hex << std::uppercase << e;        // 轉成大寫 16 進位字串，例如 80004005
        LOG(FATAL) << "HRESULT error 0x" << stream.str()  // 手動補上 0x 前綴
                   << " at line " << iLine << " in file " << szFile;
        return false;
    }
    return true;
}
#endif
```

### 2.6 OpenGL 與一般 int 版本（L108–L124）

```cpp
#if defined(__gl_h_) || defined(__GL_H__)                 // 兩種守衛名稱都要判斷（不同平台寫法不同）
inline bool check(GLenum e, int iLine, const char *szFile) {
    if (e != 0) {                                         // GL_NO_ERROR 的值就是 0
        LOG(ERROR) << "GLenum error " << e << " at line " << iLine << " in file " << szFile;
        return false;                                     // 注意：這裡用 ERROR，不是 FATAL（不中止）
    }
    return true;
}
#endif

inline bool check(int e, int iLine, const char *szFile) {  // 無條件編譯的通用版本
    if (e < 0) {                                          // 約定：負值代表錯誤（FFmpeg 的 AVERROR 即是此慣例）
        LOG(ERROR) << "General error " << e << " at line " << iLine << " in file " << szFile;
        return false;
    }
    return true;
}
```

### 2.7 `ck()` 巨集（L126）

```cpp
#define ck(call) check(call, __LINE__, __FILE__)
// 巨集在「呼叫處」展開，所以 __LINE__ / __FILE__ 會是呼叫 ck() 那一行，而不是 check() 內部。
// 若寫成普通函式，行號會永遠是 check() 本身所在的位置，失去除錯意義。

// 使用範例：
//   ck(cuMemAlloc(&dpFrame, nFrameSize));     // 自動依回傳型別 CUresult 選擇對應多載
//   ck(cudaStreamSynchronize(stream));        // 自動選擇 cudaError_t 版本
```

相關：[[C++_預定義巨集_FILE_LINE_func]]、[[CPP_Overload]]

---

## 3. 小工具巨集：`MAKE_FOURCC`（L127–L129）

```cpp
// 以下為原始巨集；行尾的 \ 是續行符號，因此說明註解統一寫在巨集外面
#define MAKE_FOURCC( ch0, ch1, ch2, ch3 )                               \
                ( (uint32_t)(uint8_t)(ch0) | ( (uint32_t)(uint8_t)(ch1) << 8 ) |    \
                ( (uint32_t)(uint8_t)(ch2) << 16 ) | ( (uint32_t)(uint8_t)(ch3) << 24 ) )

// 逐項說明：
//   ch0 → 放在 bit 0–7   （最低位元組）
//   ch1 → 左移 8 位元    → bit 8–15
//   ch2 → 左移 16 位元   → bit 16–23
//   ch3 → 左移 24 位元   → bit 24–31
// 例：MAKE_FOURCC('A','V','0','1') = 0x31305641
```

- 作用：把 4 個字元（如 `'A','V','0','1'`）打包成一個 32 位元整數，也就是 **FourCC（Four Character Code）**，用來標示編碼格式。
- 先轉 `uint8_t` 再轉 `uint32_t`：避免 `char` 有號數被符號擴充（sign extension）污染高位元。
- 採**小端序**排列，直接對應 IVF 檔頭的 fourcc 欄位（見第 8 節）。

---

## 4. 執行緒封裝：`NvThread`（L131–L171）

```cpp
class NvThread
{
public:
    NvThread() = default;                                  // 預設建構：不含任何執行緒
    NvThread(const NvThread&) = delete;                    // 禁止複製（std::thread 本來就不可複製）
    NvThread& operator=(const NvThread& other) = delete;   // 禁止複製指派

    NvThread(std::thread&& thread) : t(std::move(thread))  // 接收右值 thread，轉移所有權進成員 t
    { }

    NvThread(NvThread&& thread) : t(std::move(thread.t))   // 移動建構：搬走對方的執行緒
    { }

    NvThread& operator=(NvThread&& other)                  // 移動指派
    {
        t = std::move(other.t);                            // 搬走所有權
        return *this;
    }

    ~NvThread()
    {
        join();                                            // 解構時自動等待執行緒結束（RAII）
    }

    void join()
    {
        if (t.joinable())                                  // 只有「尚可 join」時才 join，避免重複 join 例外
        {
            t.join();
        }
    }
private:
    std::thread t;                                         // 被封裝的真正執行緒
};
```

**為什麼要封裝？**

- 原生 `std::thread` 若在 **joinable 狀態下被解構**，會直接呼叫 `std::terminate()` 使程式崩潰。`NvThread` 在解構子裡自動 `join()`，確保例外或提早 return 時也安全。
- 因為禁止複製、允許移動，可以放進 `std::vector<NvThread>` 管理多路編碼／解碼執行緒。

> [!warning] 潛在陷阱
> 移動指派 `t = std::move(other.t)` 時，若原本的 `t` 仍是 joinable，`std::thread` 的移動指派會呼叫 `std::terminate()`。使用時要確保被指派的物件是空的，或先手動 `join()`。

相關：[[std__thread]]、[[std__move]]、[[thread]]、[[POSIX_Threads(pthread)]]

---

## 5. 跨平台相容巨集（L173–L176）

```cpp
#ifndef _WIN32                     // 非 Windows（Linux / Jetson 等）才定義
#define _stricmp strcasecmp        // Windows 的不分大小寫字串比較 → POSIX 的 strcasecmp（在 <strings.h>）
#define _stat64 stat64             // Windows 的 64 位元 stat → Linux 的 stat64
#endif
```

- 讓同一份程式碼在 Windows 與 Linux 都能編譯。
- 注意 `_stat64` 同時是**結構名稱**與**函式名稱**。巨集替換後，`struct _stat64 st;` 變成 `struct stat64 st;`，`_stat64(path, &st)` 變成 `stat64(path, &st)`，兩者都成立。
- 這也是第 6 節的 `BufferedFileReader` 可以跨平台取得 64 位元檔案大小的原因（避免 >2 GiB 的檔案大小溢位）。

---

## 6. 檔案輸入

### 6.1 `BufferedFileReader`：整檔載入記憶體（L178–L240）

**用途**：效能測試時，把輸入檔整個讀進記憶體，編／解碼迴圈中就**不會有磁碟 I/O** 干擾計時結果。

```mermaid
flowchart TD
    S[stat 取得檔案大小 st_size] -->|失敗| R1[直接 return，pBuf 保持 NULL]
    S -->|成功| L{nSize 是否為 0?}
    L -->|否| N[嘗試 new uint8_t nSize]
    N -->|成功| W{nSize 小於原始大小?}
    W -->|是| WARN[LOG WARNING 只載入部分]
    W -->|否| RD
    WARN --> RD[開檔並整塊 read]
    N -->|bad_alloc 且 bPartial 為 false| R2[LOG ERROR 並 return]
    N -->|bad_alloc 且 bPartial 為 true| SH[nSize 縮小為 90%]
    SH --> L
    L -->|是| R3[pBuf 為 NULL，結束]
```

```cpp
class BufferedFileReader {
public:
    // szFileName：檔案路徑；bPartial：記憶體不足時是否允許只載入檔案前半段
    BufferedFileReader(const char *szFileName, bool bPartial = false) {
        struct _stat64 st;                              // 檔案狀態結構（Linux 上實為 struct stat64）

        if (_stat64(szFileName, &st) != 0) {            // 取得檔案資訊；非 0 代表失敗（檔案不存在等）
            return;                                     // 直接離開，pBuf 仍是 NULL，GetBuffer 會回傳 false
        }

        nSize = st.st_size;                             // 以檔案實際大小作為第一次嘗試配置的大小
        while (nSize) {                                 // nSize 縮到 0 就放棄
            try {
                pBuf = new uint8_t[(size_t)nSize];      // 配置整塊緩衝；失敗會丟 std::bad_alloc
                if (nSize != st.st_size) {              // 若走過「縮小」流程，代表沒有完整載入
                    LOG(WARNING) << "File is too large - only "
                                 << std::setprecision(4) << 100.0 * nSize / st.st_size
                                 << "% is loaded";      // 顯示實際載入百分比
                }
                break;                                  // 配置成功，跳出迴圈
            } catch(std::bad_alloc) {                   // 記憶體不足
                if (!bPartial) {                        // 不允許部分載入 → 報錯並結束
                    LOG(ERROR) << "Failed to allocate memory in BufferedReader";
                    return;
                }
                nSize = (uint32_t)(nSize * 0.9);        // 允許部分載入 → 把大小縮成 90% 再試
            }
        }

        std::ifstream fpIn(szFileName, std::ifstream::in | std::ifstream::binary);  // 以二進位模式開檔
        if (!fpIn)                                      // 開檔失敗
        {
            LOG(ERROR) << "Unable to open input file: " << szFileName;
            return;
        }

        std::streamsize nRead = fpIn.read(reinterpret_cast<char*>(pBuf), nSize).gcount();  // 一次讀入 nSize 位元組，gcount() 回傳實際讀到的數量
        fpIn.close();                                   // 關檔

        assert(nRead == nSize);                         // Debug 模式下確認讀取量符合預期
    }
    ~BufferedFileReader() {
        if (pBuf) {                                     // 有配置才釋放
            delete[] pBuf;                              // 陣列 new 要配對 delete[]
        }
    }
    bool GetBuffer(uint8_t **ppBuf, uint64_t *pnSize) { // 以輸出參數回傳緩衝位址與大小
        if (!pBuf) {                                    // 沒成功載入
            return false;
        }

        *ppBuf = pBuf;                                  // 回傳內部緩衝位址（所有權仍屬於本物件，呼叫端不可 delete）
        *pnSize = nSize;                                // 回傳實際載入大小
        return true;
    }

private:
    uint8_t *pBuf = NULL;                               // 緩衝區指標（預設為空）
    uint64_t nSize = 0;                                 // 緩衝區大小（位元組）
};
```

> [!bug] 需留意的行為（個人閱讀分析，非官方說明）
> 1. **開檔失敗但 `GetBuffer()` 仍回傳 true**：`pBuf` 在開檔之前就已配置，若 `ifstream` 開檔失敗，函式 return 後 `pBuf` 非空，呼叫端會拿到**未初始化**的資料。
> 2. `(uint32_t)(nSize * 0.9)` 把 64 位元大小強轉成 32 位元；檔案大於 4 GiB 且需要縮小時，轉型結果超出範圍，屬於未定義行為。
> 3. `catch(std::bad_alloc)` 以**值**捕捉，慣例應寫 `catch (const std::bad_alloc&)`。
> 4. `assert` 在定義 `NDEBUG` 的 Release 建置會被移除；`nRead`（有號）與 `nSize`（無號）比較也會有符號警告。
> 5. 持有裸指標卻沒有刪除複製建構子，若被複製會造成 double free（違反 Rule of Three）。

相關：[[fstream]]、[[memcpy與memmove]]、[[C&CPP記憶體對齊]]

### 6.2 輸入驗證函式（L475–L491）

```cpp
inline void CheckInputFile(const char *szInFilePath) {
    std::ifstream fpIn(szInFilePath, std::ios::in | std::ios::binary);   // 嘗試開檔
    if (fpIn.fail()) {                                                   // 開檔失敗
        std::ostringstream err;
        err << "Unable to open input file: " << szInFilePath << std::endl;  // 組錯誤訊息
        throw std::invalid_argument(err.str());                          // 丟例外，讓 main 統一處理
    }
}                                                                        // ifstream 離開作用域自動關檔

inline void ValidateResolution(int nWidth, int nHeight) {
    if (nWidth <= 0 || nHeight <= 0) {                                   // 寬或高不是正數就不合法
        std::ostringstream err;
        err << "Please specify positive non zero resolution as -s WxH. Current resolution is "
            << nWidth << "x" << nHeight << std::endl;                    // 提示 -s WxH 這個命令列參數格式
        throw std::invalid_argument(err.str());
    }
}
```

這兩個函式屬於「命令列參數檢查」：`CheckInputFile` 驗證檔案可開啟，`ValidateResolution` 驗證解析度大於 0（編碼器處理原始 YUV 時必須由使用者提供解析度）。

---

## 7. CPU 端 YUV 格式轉換：`YuvConverter<T>`（L242–L313）

### 7.1 先理解兩種 4:2:0 排列

以 4×4 影像為例（Y 有 16 個、U 和 V 各 4 個）：

```
平面式 Planar（I420 / YV12 類）：  Y Y Y ... (16) | U0 U1 U2 U3 | V0 V1 V2 V3
半平面式 Semi-planar（NV12）：     Y Y Y ... (16) | U0 V0 U1 V1 U2 V2 U3 V3
```

NVDEC 輸出的是 NV12（半平面）。很多演算法或檔案是 I420（平面），所以需要互轉。
相關：[[NV12_YV12_YUV的主要格式]]、[[影像取樣格式(YUV_RGB)詳解]]、[[影像格式]]

> [!note] 單位差異
> 本類別的 `nPitch` 單位是**元素個數（T 的數量）**；而 GPU 轉換函式（第 11 節）的 pitch 單位是**位元組**。混用時要注意換算。

### 7.2 類別骨架與建構／解構

```cpp
template<typename T>                      // T = uint8_t（8 位元）或 uint16_t（P016 等 16 位元容器）
class YuvConverter {
public:
    YuvConverter(int nWidth, int nHeight) : nWidth(nWidth), nHeight(nHeight) {
        pQuad = new T[((nWidth + 1) / 2) * ((nHeight + 1) / 2)];   // 暫存「一個色度平面」；(x+1)/2 是向上取整，處理奇數尺寸
    }
    ~YuvConverter() {
        delete[] pQuad;                   // 釋放暫存區
    }
    // ……兩個轉換函式見下……
private:
    T *pQuad;                             // 暫存緩衝（命名 Quad 指四分之一大小的色度平面）
    int nWidth, nHeight;
};
```

- 暫存區大小 = 一個色度平面 ≈ Y 平面的 1/4，因此叫 `pQuad`。
- 同樣沒有處理複製問題（持有裸指標），不要複製此物件。

### 7.3 `PlanarToUVInterleaved`：平面式 → 半平面式（L254–L279）

```cpp
void PlanarToUVInterleaved(T *pFrame, int nPitch = 0) {   // pFrame：整個影格起點（Y 平面開頭）
    if (nPitch == 0) {
        nPitch = nWidth;                                  // 未指定 pitch 就視為「無填充」（pitch = 寬度）
    }

    // 計算各平面大小（單位：元素個數）
    int nSizePlaneY = nPitch * nHeight;                                   // Y 平面大小
    int nSizePlaneU = ((nPitch + 1) / 2) * ((nHeight + 1) / 2);           // U 平面大小（寬高各減半、向上取整）
    int nSizePlaneV = nSizePlaneU;                                        // V 與 U 同大小（本函式未使用，會有未使用變數警告）

    T *puv = pFrame + nSizePlaneY;                        // puv：U 平面起點（跳過整個 Y 平面）

    // 步驟 1：先把 U 平面「緊密地」備份到 pQuad，因為待會要原地交錯寫入，會覆蓋掉 U 的原位置
    if (nPitch == nWidth) {
        memcpy(pQuad, puv, nSizePlaneU * sizeof(T));      // 無填充：整塊一次複製
    } else {
        for (int i = 0; i < (nHeight + 1) / 2; i++) {     // 有填充：逐列複製，只取有效寬度，去掉列尾填充
            memcpy(pQuad + ((nWidth + 1) / 2) * i,        // 目的：pQuad 內第 i 列（列跨距為有效寬度）
                   puv + ((nPitch + 1) / 2) * i,          // 來源：原 U 平面第 i 列（列跨距為色度 pitch）
                   ((nWidth + 1) / 2) * sizeof(T));       // 複製一列有效資料的位元組數
        }
    }

    T *pv = puv + nSizePlaneU;                            // pv：V 平面起點（緊接在 U 平面之後）

    // 步驟 2：交錯寫回。U 從 pQuad 讀，V 從原位置 pv 讀，都寫進 puv 開頭的區域
    for (int y = 0; y < (nHeight + 1) / 2; y++) {         // 每個色度列
        for (int x = 0; x < (nWidth + 1) / 2; x++) {      // 每個色度取樣點
            puv[y * nPitch + x * 2]     = pQuad[y * ((nWidth + 1) / 2) + x];  // 偶數位置放 U
            puv[y * nPitch + x * 2 + 1] = pv[y * ((nPitch + 1) / 2) + x];     // 奇數位置放 V
        }
    }
}
```

**邏輯重點：原地（in-place）轉換**

- 輸出的 UV 交錯平面與輸入的 U+V 兩個平面佔用**同一塊記憶體**，所以不能邊讀邊寫 U（會被覆蓋）。作法是先把 U 備份到 `pQuad`。
- V 不用備份：寫入位置在讀取位置之前（或剛好同一格，且 C++ 先算右邊再指派），因此尚未讀取的 V 不會被覆蓋。（此為依索引關係的分析，尺寸為偶數時成立。）

**4×4 範例**（`nPitch = 4`）：

| 步驟 | 記憶體內容（Y 之後的區域） |
|------|---------------------------|
| 轉換前 | `U0 U1 U2 U3 V0 V1 V2 V3` |
| 備份 U 後 `pQuad` | `U0 U1 U2 U3` |
| 轉換後 | `U0 V0 U1 V1 U2 V2 U3 V3` |

### 7.4 `UVInterleavedToPlanar`：半平面式 → 平面式（L280–L308）

```cpp
void UVInterleavedToPlanar(T *pFrame, int nPitch = 0) {
    if (nPitch == 0) {
        nPitch = nWidth;
    }

    int nSizePlaneY = nPitch * nHeight;                                   // Y 平面大小
    int nSizePlaneU = ((nPitch + 1) / 2) * ((nHeight + 1) / 2);           // 目標 U 平面大小
    int nSizePlaneV = nSizePlaneU;                                        // 目標 V 平面大小

    T *puv = pFrame + nSizePlaneY,                        // puv：交錯 UV 平面起點
      *pu  = puv,                                         // pu：目標 U 平面起點（與 puv 同一位置，原地展開）
      *pv  = puv + nSizePlaneU;                           // pv：目標 V 平面起點

    // 步驟 1：把交錯資料拆開。U 直接寫到 pu，V 先放到 pQuad
    for (int y = 0; y < (nHeight + 1) / 2; y++) {
        for (int x = 0; x < (nWidth + 1) / 2; x++) {
            pu[y * ((nPitch + 1) / 2) + x] = puv[y * nPitch + x * 2];       // 偶數位置 → U 平面
            pQuad[y * ((nWidth + 1) / 2) + x] = puv[y * nPitch + x * 2 + 1];// 奇數位置 → 暫存 V
        }
    }
    // 寫入索引 ≤ 讀取索引（U 平面較緊密），因此原地寫 U 不會覆蓋尚未讀取的交錯資料

    // 步驟 2：把暫存的 V 複製到 V 平面（此時交錯資料已全部讀完，覆蓋安全）
    if (nPitch == nWidth) {
        memcpy(pv, pQuad, nSizePlaneV * sizeof(T));       // 無填充：整塊複製
    } else {
        for (int i = 0; i < (nHeight + 1) / 2; i++) {     // 有填充：逐列複製回色度 pitch 的位置
            memcpy(pv + ((nPitch + 1) / 2) * i, pQuad + ((nWidth + 1) / 2) * i, ((nWidth + 1) / 2) * sizeof(T));
        }
    }
}
```

兩個函式互為反操作，核心技巧一樣：**先把會被覆蓋的那個平面暫存到 `pQuad`，再原地改寫**，省下一整個影格大小的額外記憶體。

---

## 8. 容器格式：`IVFUtils`（L315–L368）

IVF 是 VP8／VP9／AV1 常用的極簡容器：**32 位元組檔頭 + 每個影格 12 位元組影格頭 + 壓縮資料**，全部**小端序**。註解雖寫 AV1，其實也適用其他使用 IVF 的編碼。

### 8.1 檔頭欄位配置

| 偏移 | 大小 | 欄位 | 本檔寫入的值 |
|------|------|------|--------------|
| 0 | 4 | 簽章 | `'D' 'K' 'I' 'F'` |
| 4 | 2 | 版本 | `0` |
| 6 | 2 | 檔頭長度 | `32` |
| 8 | 4 | FourCC | `nFourCC`（如 `MAKE_FOURCC('A','V','0','1')`） |
| 12 | 2 | 寬 | `nWidth` |
| 14 | 2 | 高 | `nHeight` |
| 16 | 4 | rate | `nFrameRateNum` |
| 20 | 4 | scale | `nFrameRateDen` |
| 24 | 4 | 影格總數 | `nFrameCnt` |
| 28 | 4 | 保留 | `0` |

影格頭：4 位元組影格大小 + 8 位元組 PTS（時間戳）。
相關：[[Temporal_Metadata_FPS_Timebase_PTS_DTS]]

### 8.2 程式碼

```cpp
class IVFUtils {
public:
    // 把 32 位元組 IVF 檔頭「附加」到 vPacket 尾端
    void WriteFileHeader(std::vector<uint8_t> &vPacket, uint32_t nFourCC, uint32_t nWidth, uint32_t nHeight,
                         uint32_t nFrameRateNum, uint32_t nFrameRateDen, uint32_t nFrameCnt)
    {
        char header[32];                                // 暫存檔頭（棧上陣列）

        header[0] = 'D';                                // 0–3：簽章 "DKIF"
        header[1] = 'K';
        header[2] = 'I';
        header[3] = 'F';
        mem_put_le16(header + 4, 0);                    // 版本號
        mem_put_le16(header + 6, 32);                   // 檔頭大小
        mem_put_le32(header + 8, nFourCC);              // 編碼格式 FourCC
        mem_put_le16(header + 12, nWidth);              // 寬（只取低 16 位元，最大 65535）
        mem_put_le16(header + 14, nHeight);             // 高
        mem_put_le32(header + 16, nFrameRateNum);       // 時間基底分子欄位（rate）
        mem_put_le32(header + 20, nFrameRateDen);       // 時間基底分母欄位（scale）
        mem_put_le32(header + 24, nFrameCnt);           // 影格數
        mem_put_le32(header + 28, 0);                   // 保留欄位填 0（32 位元組全部有寫入，無未初始化資料）

        vPacket.insert(vPacket.end(), &header[0], &header[32]);   // 把 32 位元組附加到輸出緩衝
    }

    // 把 12 位元組影格頭附加到 vPacket 尾端（之後呼叫端再接上壓縮資料）
    void WriteFrameHeader(std::vector<uint8_t> &vPacket, size_t nFrameSize, int64_t pts)
    {
        char header[12];
        mem_put_le32(header, (int)nFrameSize);              // 0–3：影格資料大小
        mem_put_le32(header + 4, (int)(pts & 0xFFFFFFFF));  // 4–7：PTS 低 32 位元
        mem_put_le32(header + 8, (int)(pts >> 32));         // 8–11：PTS 高 32 位元

        vPacket.insert(vPacket.end(), &header[0], &header[12]);
    }

private:
    static inline void mem_put_le32(void *vmem, int val)    // 以小端序寫入 4 位元組
    {
        unsigned char *mem = (unsigned char *)vmem;         // 轉成位元組指標逐一寫入
        mem[0] = (unsigned char)((val >>  0) & 0xff);       // 最低位元組放最前面（小端序）
        mem[1] = (unsigned char)((val >>  8) & 0xff);
        mem[2] = (unsigned char)((val >> 16) & 0xff);
        mem[3] = (unsigned char)((val >> 24) & 0xff);
    }

    static inline void mem_put_le16(void *vmem, int val)    // 以小端序寫入 2 位元組
    {
        unsigned char *mem = (unsigned char *)vmem;
        mem[0] = (unsigned char)((val >>  0) & 0xff);
        mem[1] = (unsigned char)((val >>  8) & 0xff);
    }
};
```

**為什麼用手動逐位元組寫入？**

- 不依賴機器位元組序：直接 `*(uint32_t*)p = val` 在大端序機器會寫反。
- 避免未對齊存取（`header + 6` 之類位置不一定對齊 4 位元組）。
- 位移加遮罩的寫法是標準 C++，沒有未定義行為。

**典型使用流程**：編碼開始時 `WriteFileHeader` → 每取得一個編碼後封包就 `WriteFrameHeader` + 附加封包資料 → 整包寫入 `.ivf` 檔。

---

## 9. 效能計時：`StopWatch`（L370–L384）

```cpp
class StopWatch {
public:
    void Start() {
        t0 = std::chrono::high_resolution_clock::now();     // 記錄開始時間點
    }
    double Stop() {                                          // 回傳「從 Start 到現在」經過的秒數
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::high_resolution_clock::now().time_since_epoch() - t0.time_since_epoch()
               ).count() / 1.0e9;                            // 兩個時間點相減 → 轉奈秒整數 → 除以 1e9 變成秒（double）
    }

private:
    std::chrono::high_resolution_clock::time_point t0;       // 起點
};
```

- `Stop()` **不會重設起點**，可連續呼叫取得累計時間；要重新計時請再呼叫 `Start()`。
- 算 FPS：`nFrames / sw.Stop()`。
- `high_resolution_clock` 不保證單調（可能受系統時間調整影響），量測時距更穩健的選擇是 `std::chrono::steady_clock`。
- **GPU 非同步**：量測 GPU 工作時，必須先同步（如 `cudaStreamSynchronize`）再呼叫 `Stop()`，否則量到的只是「提交工作」的時間。相關：[[cudaStream_t]]

---

## 10. 執行緒安全佇列：`ConcurrentQueue<T>`（L386–L473）

**定位**：有上限的「生產者／消費者」阻塞佇列。例如：解碼執行緒 `push_back` 影格，轉檔／顯示執行緒 `pop_front` 取出。

**組成**：`std::list<T>`（資料）+ `std::mutex`（互斥）+ `std::condition_variable`（等待／喚醒）+ `maxSize`（容量上限）。

```cpp
template<typename T>
class ConcurrentQueue
{
public:
    ConcurrentQueue() {}                                  // 預設建構：maxSize 沒有初始化！
    ConcurrentQueue(size_t size) : maxSize(size) {}       // 指定容量
    ConcurrentQueue(const ConcurrentQueue&) = delete;     // 含 mutex，不可複製
    ConcurrentQueue& operator=(const ConcurrentQueue&) = delete;

    void setSize(size_t s) {                              // 預設建構後必須呼叫，設定容量上限
        maxSize = s;
    }
```

### 10.1 `push_back`（L400–L417）

```cpp
    void push_back(const T& value) {
        // 註解原意：不用 lock_guard，因為需要在 notify 之前「手動解鎖」。
        // 若持鎖時 notify，被喚醒的執行緒會立刻去搶同一把鎖而阻塞（hurry up and wait），
        // 先解鎖再 notify 可以減少這種無謂的睡醒又睡。
        std::unique_lock<std::mutex> lock(m_mutex);       // 上鎖（unique_lock 可手動 unlock、可配合 wait）
        auto wasEmpty = m_List.empty();                   // 記錄「進入時」佇列是否為空

        while (full()) {                                  // 佇列滿了就等
            m_cond.wait(lock);                            // 釋放鎖並睡眠；醒來後重新取得鎖；用 while 是為了防範偽喚醒
        }

        m_List.push_back(value);                          // 放入資料（複製一份）
        if (wasEmpty && !m_List.empty()) {                // 只有「從空變成非空」才通知
            lock.unlock();                                // 先解鎖
            m_cond.notify_one();                          // 喚醒一個等待者（預期是正在等資料的消費者）
        }
    }
```

### 10.2 `pop_front`（L419–L435）

```cpp
    T pop_front() {
        std::unique_lock<std::mutex> lock(m_mutex);

        while (m_List.empty()) {                          // 空的就等
            m_cond.wait(lock);
        }
        auto wasFull = full();                            // 記錄取出前是否為滿
        T data = std::move(m_List.front());               // 用 move 把最前端資料搬出，避免多餘複製
        m_List.pop_front();                               // 移除（此時只剩被搬空的殼）

        if (wasFull && !full()) {                         // 只有「從滿變成不滿」才通知
            lock.unlock();
            m_cond.notify_one();                          // 喚醒一個等待空位的生產者
        }

        return data;                                      // 以值回傳（編譯器可做 NRVO／move）
    }
```

### 10.3 其餘成員（L437–L473）

```cpp
    T front() {                                           // 阻塞式「偷看」最前端，但不移除
        std::unique_lock<std::mutex> lock(m_mutex);
        while (m_List.empty()) {
            m_cond.wait(lock);
        }
        return m_List.front();                            // 回傳「複製品」
    }

    size_t size()  { std::unique_lock<std::mutex> lock(m_mutex); return m_List.size(); }   // 執行緒安全的大小
    bool   empty() { std::unique_lock<std::mutex> lock(m_mutex); return m_List.empty(); }  // 執行緒安全的空判斷
    void   clear() { std::unique_lock<std::mutex> lock(m_mutex); m_List.clear(); }         // 清空（不會喚醒等待者）

private:
    bool full() {                                         // 私有輔助函式：呼叫時必須已持有鎖
        if (m_List.size() == maxSize)
            return true;
        return false;
    }

private:
    std::list<T> m_List;                                  // 實際儲存資料的雙向鏈結串列
    std::mutex m_mutex;                                   // 保護 m_List 與 maxSize
    std::condition_variable m_cond;                       // 唯一的條件變數（同時服務「不空」與「不滿」兩種等待）
    size_t maxSize;                                       // 容量上限（預設建構時未初始化）
};
```

> [!bug] 潛在問題（個人分析推論，未實機驗證）
> 1. **`maxSize` 未初始化**：用 `ConcurrentQueue()` 建構後若忘了 `setSize()`，`full()` 會比較不確定的值，屬於未定義行為。
> 2. **單一條件變數 + `notify_one`**：生產者與消費者都在同一個 `m_cond` 上等待，`notify_one` 可能喚醒到「同類型」的等待者，造成喚醒遺失。
> 3. **`wasEmpty` 是在等待「之前」取得的**：生產者若因佇列已滿而睡眠，醒來時 `wasEmpty` 已過時。極端排程下（消費者在生產者搶到鎖之前把佇列取空並進入等待），生產者推入資料卻因 `wasEmpty == false` 而不通知，消費者就會永遠睡下去。
> 4. 單一生產者、單一消費者、且排程不極端時通常不會觸發，所以 SDK 範例能正常運作；但自己用在多生產者／多消費者場景時要特別小心。

### 10.4 較穩健的寫法（供自己實作時參考）

```cpp
#include <mutex>
#include <condition_variable>
#include <list>

template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(size_t cap) : maxSize(cap) {}          // 強制建構時就給容量，避免未初始化

    void push(const T& v) {
        std::unique_lock<std::mutex> lk(m);
        notFull.wait(lk, [&]{ return q.size() < maxSize; });     // 以「條件」等待，自動處理偽喚醒
        q.push_back(v);
        lk.unlock();                                             // 先解鎖再通知，沿用原版的優化
        notEmpty.notify_one();                                   // 每次推入都通知「等資料」的消費者
    }

    T pop() {
        std::unique_lock<std::mutex> lk(m);
        notEmpty.wait(lk, [&]{ return !q.empty(); });
        T v = std::move(q.front());
        q.pop_front();
        lk.unlock();
        notFull.notify_one();                                    // 每次取出都通知「等空位」的生產者
        return v;
    }

private:
    std::list<T> q;
    std::mutex m;
    std::condition_variable notFull, notEmpty;                   // 兩個條件變數各司其職，不會喚醒錯對象
    size_t maxSize;
};
```

**差異**：兩個條件變數分開、每次狀態改變都通知、用 predicate 版本的 `wait`。代價是多一些不必要的 `notify`，但正確性有保障。

進階：若要做免鎖版本，參考 [[Dmitry_Vyukov的bounded_queue設計]]、[[ringbuffer]]。
相關：[[std__mutex]]、[[std__unique_lock]]、[[std__lock_guard]]、[[std__condition_variable]]、[[std__move]]、[[C++_STL_總結]]

---

## 11. GPU 函式宣告：色彩轉換／位元深度／縮放／CRC（L493–L536）

這一段**只有宣告，沒有實作**。實作在 SDK 的 `.cu` 檔（如 `ColorSpace.cu`、`NvCodecUtils.cu`、`Crc.cu`，確切檔名依版本而異），需用 `nvcc` 編譯後連結。這些函式是 host 端入口，內部啟動 CUDA kernel。相關：[[CUDA_Kernel撰寫教學]]

### 11.1 命名與參數慣例

| 慣例 | 說明 |
|------|------|
| `dp` 前綴 | **d**evice **p**ointer，指向 GPU 記憶體的指標（匈牙利命名法：`p` 主機指標、`n` 數量、`sz` 字串、`i` 整數、`b` 布林） |
| `nXxxPitch` | pitch（列跨距），單位為**位元組**，是一列實際佔用的記憶體大小（含填充） |
| `COLOR32` | 樣板參數，輸出像素型別（如 BGRA32／RGBA32 結構，4 通道各 8 位元），定義在 `.cu` 端 |
| `COLOR64` | 同上，但每通道 16 位元（BGRA64／RGBA64） |
| `iMatrix` | 色彩矩陣編號，決定 YUV→RGB 的係數（BT.601／BT.709／BT.2020 等）。SDK 慣例上與 H.264/H.265 的 `matrix_coefficients` 數值對應，預設值的實際行為請看 `.cu` 實作 |
| 樣板實作在 `.cu` | 樣板宣告在標頭、定義在 `.cu`，所以必須在 `.cu` 內對用到的型別做**明確具現化**；沒具現化的型別會出現連結錯誤（undefined reference） |

### 11.2 像素格式速查

| 格式 | 位元深度 | 排列 |
|------|----------|------|
| NV12 | 8 | Y 平面 + 交錯 UV 平面（4:2:0） |
| P016 | 16 位元容器（10／12 位元有效資料） | 同 NV12 排列，用於 HEVC Main10 等 |
| YUV444 | 8 | 三個全解析度平面（Y、U、V） |
| YUV444P16 | 16 | 同上，16 位元 |
| Color32 / Color64 | 8 / 16 每通道 | 交錯 BGRA／RGBA（每像素 4 通道） |
| ColorPlanar | 8 | 三個獨立的 B、G、R 平面（深度學習輸入常用的 CHW 排列） |

### 11.3 YUV → RGB 轉換（L493–L521）

```cpp
// ---- 輸出交錯 BGRA（每像素 4 通道，8 位元）----
template <class COLOR32>
void Nv12ToColor32(uint8_t *dpNv12, int nNv12Pitch,      // 輸入：NV12 位址、pitch（位元組）
                   uint8_t *dpBgra, int nBgraPitch,      // 輸出：BGRA 位址、pitch（位元組）
                   int nWidth, int nHeight,              // 影像尺寸（像素）
                   int iMatrix = 0);                     // 色彩矩陣；8 位元來源預設 0
template <class COLOR64>                                  // ---- 輸出 16 位元／通道 ----
void Nv12ToColor64(uint8_t *dpNv12, int nNv12Pitch, uint8_t *dpBgra, int nBgraPitch, int nWidth, int nHeight, int iMatrix = 0);

// ---- 10/12 位元來源（P016）：矩陣預設值為 4 ----
template <class COLOR32>
void P016ToColor32(uint8_t *dpP016, int nP016Pitch, uint8_t *dpBgra, int nBgraPitch, int nWidth, int nHeight, int iMatrix = 4);
template <class COLOR64>
void P016ToColor64(uint8_t *dpP016, int nP016Pitch, uint8_t *dpBgra, int nBgraPitch, int nWidth, int nHeight, int iMatrix = 4);

// ---- YUV444 8 位元 ----
template <class COLOR32>
void YUV444ToColor32(uint8_t *dpYUV444, int nPitch, uint8_t *dpBgra, int nBgraPitch, int nWidth, int nHeight, int iMatrix = 0);
template <class COLOR64>
void YUV444ToColor64(uint8_t *dpYUV444, int nPitch, uint8_t *dpBgra, int nBgraPitch, int nWidth, int nHeight, int iMatrix = 0);

// ---- YUV444 16 位元 ----
template <class COLOR32>
void YUV444P16ToColor32(uint8_t *dpYUV444, int nPitch, uint8_t *dpBgra, int nBgraPitch, int nWidth, int nHeight, int iMatrix = 4);
template <class COLOR64>
void YUV444P16ToColor64(uint8_t *dpYUV444, int nPitch, uint8_t *dpBgra, int nBgraPitch, int nWidth, int nHeight, int iMatrix = 4);
```

規律：函式名 =「來源格式 + To + 輸出格式」；8 位元來源預設矩陣 0，16 位元來源預設矩陣 4；`32` 輸出 8 位元／通道，`64` 輸出 16 位元／通道。

### 11.4 YUV → 平面式 RGB（L513–L521）

```cpp
// 輸出為三個獨立平面（B 平面、G 平面、R 平面依序排列），常用來餵給深度學習模型（CHW 排列）
template <class COLOR32>
void Nv12ToColorPlanar(uint8_t *dpNv12, int nNv12Pitch, uint8_t *dpBgrp, int nBgrpPitch, int nWidth, int nHeight, int iMatrix = 0);
template <class COLOR32>
void P016ToColorPlanar(uint8_t *dpP016, int nP016Pitch, uint8_t *dpBgrp, int nBgrpPitch, int nWidth, int nHeight, int iMatrix = 4);
template <class COLOR32>
void YUV444ToColorPlanar(uint8_t *dpYUV444, int nPitch, uint8_t *dpBgrp, int nBgrpPitch, int nWidth, int nHeight, int iMatrix = 0);
template <class COLOR32>
void YUV444P16ToColorPlanar(uint8_t *dpYUV444, int nPitch, uint8_t *dpBgrp, int nBgrpPitch, int nWidth, int nHeight, int iMatrix = 4);
```

與 11.3 的差別只有輸出：`dpBgrp` 的 `p` 代表 planar（平面式）。

### 11.5 RGB → YUV（編碼前處理，L523）

```cpp
// 把 16 位元／通道的 BGRA64 轉成 P016，給 10 位元編碼用；預設矩陣 4
void Bgra64ToP016(uint8_t *dpBgra, int nBgraPitch, uint8_t *dpP016, int nP016Pitch, int nWidth, int nHeight, int iMatrix = 4);
```

### 11.6 位元深度轉換（L525–L526）

```cpp
// 8 位元 ↔ 16 位元。來源與目的的 pitch 分開給（兩邊的列跨距可以不同）
void ConvertUInt8ToUInt16(uint8_t *dpUInt8, uint16_t *dpUInt16, int nSrcPitch, int nDestPitch, int nWidth, int nHeight);
void ConvertUInt16ToUInt8(uint16_t *dpUInt16, uint8_t *dpUInt8, int nSrcPitch, int nDestPitch, int nWidth, int nHeight);
```

### 11.7 縮放（L528–L532）

```cpp
// NV12 縮放：來源 → 目的，各自帶 pitch 與尺寸。
// 最後一個參數 dpDstNv12UV 預設 nullptr；依 SDK 慣例，不為空時代表 UV 平面要寫到另一個指定位置，
// 為空時 UV 緊接在 Y 平面之後（細節以 .cu 實作為準）
void ResizeNv12(unsigned char *dpDstNv12, int nDstPitch, int nDstWidth, int nDstHeight,
                unsigned char *dpSrcNv12, int nSrcPitch, int nSrcWidth, int nSrcHeight,
                unsigned char *dpDstNv12UV = nullptr);
void ResizeP016(unsigned char *dpDstP016, int nDstPitch, int nDstWidth, int nDstHeight,
                unsigned char *dpSrcP016, int nSrcPitch, int nSrcWidth, int nSrcHeight,
                unsigned char *dpDstP016UV = nullptr);

// YUV420 縮放：Y、U、V 三個平面指標分開傳入，色度有自己的 pitch；
// bSemiplanar 為 true 表示 U/V 其實是交錯在一起（NV12 類），false 為完全分離（I420 類）
void ScaleYUV420(unsigned char *dpDstY, unsigned char* dpDstU, unsigned char* dpDstV, int nDstPitch, int nDstChromaPitch, int nDstWidth, int nDstHeight,
                 unsigned char *dpSrcY, unsigned char* dpSrcU, unsigned char* dpSrcV, int nSrcPitch, int nSrcChromaPitch, int nSrcWidth, int nSrcHeight, bool bSemiplanar);
```

縮放常用於「解碼後直接在 GPU 上縮小再編碼」的轉碼流程，避免把資料搬回 CPU。相關：[[Texture_Filtering_Unit]]

### 11.8 CRC 校驗（L534–L536）

```cpp
#ifdef __cuda_cuda_h__                                    // 需要 cuda.h 才有 CUstream 相關型別
// 在 GPU 上對 pBuffer 計算 CRC，結果寫到 crcValue；outputCUStream 指定使用的 CUDA stream
// 用途：比對解碼輸出是否與參考結果一致（不必把整張畫面搬回 CPU 逐位元組比對）
void ComputeCRC(uint8_t *pBuffer, uint32_t *crcValue, CUstream_st *outputCUStream);
#endif
```

`CUstream_st` 是 `CUstream`（指標型別）所指向的底層結構，所以 `CUstream_st*` 等同 `CUstream`。

---

## 12. 潛在問題彙整

| 嚴重度 | 位置 | 問題 | 建議 |
|--------|------|------|------|
| 高 | `BufferedFileReader` | 開檔失敗時 `GetBuffer()` 仍回傳 true，內容未初始化 | 開檔失敗時釋放 `pBuf` 並設回 NULL，或成員改用 `std::vector` |
| 高 | `ConcurrentQueue` | `maxSize` 未初始化；單一條件變數 + 過時的 `wasEmpty` 可能喚醒遺失 | 改用兩個條件變數 + predicate wait（見 10.4） |
| 中 | 全檔 | 缺少 `<fstream>`、`<mutex>`、`<stdexcept>`、`<strings.h>` | 自己補上標頭 |
| 中 | `NvThread` | 對 joinable 的物件移動指派會 `std::terminate` | 指派前先 `join()` 或加檢查 |
| 中 | NVENC `check()` | 陣列索引依賴列舉連續，新 SDK 可能越界 | 加上範圍檢查 |
| 低 | `BufferedFileReader` | `(uint32_t)` 轉型、以值捕捉例外、`assert` 於 Release 失效 | 改為 `size_t`、`const&`、顯式檢查 |
| 低 | `YuvConverter`、`BufferedFileReader` | 裸指標沒處理複製（Rule of Three） | 刪除複製或改用智慧指標 |
| 低 | `StopWatch` | `high_resolution_clock` 不保證單調 | 改用 `steady_clock` |
| 低 | `IVFUtils` | 寬高被截成 16 位元 | 解析度 ≤ 65535 時無影響 |
| 注意 | `check()` | include 順序相依（需在 cuda.h 等之後） | 在專案中固定 include 順序 |

---

## 13. 英文術語小筆記

| 英文 | 意思 | 本檔出現處 |
|------|------|------------|
| pitch / stride | 列跨距：一列影像實際佔用的位元組數 | GPU 函式、`YuvConverter` |
| planar / semi-planar | 平面式／半平面式 | NV12、I420 |
| spurious wakeup | 偽喚醒：未被通知卻從 `wait` 醒來 | `ConcurrentQueue` 的 `while` 迴圈 |
| bounded queue | 有容量上限的佇列 | `ConcurrentQueue` |
| RAII | 資源取得即初始化：用物件生命週期管理資源 | `NvThread`、`BufferedFileReader` |
| overload | 多載：同名函式、不同參數型別 | `check()` |
| device pointer | 指向 GPU 記憶體的指標 | `dp` 前綴 |
| explicit instantiation | 明確具現化：強制編譯器產生樣板的特定版本 | 11 節的樣板函式 |

---

## 14. 後續可延伸的筆記

- [[NvDecoder類別解析]]：看 `ck()`、`Nv12ToColor32` 等在解碼流程中何處被呼叫
- [[x86_NVIDIA_dGPU_硬體解編碼研究筆記]]：對照 pitch 與 NV12 在 dGPU 的實際記憶體配置
- 可新增：`ColorSpace.cu` 色彩矩陣與 kernel 解析、`Logger.h` 日誌系統解析
