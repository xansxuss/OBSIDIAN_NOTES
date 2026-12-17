---
title: NvDecoder 類別解析（NVIDIA Video Codec SDK 解碼封裝）
source: NvDecoder.h / NvDecoder.cpp（NVIDIA Video Codec SDK Samples，使用者上傳檔案）
author: NVIDIA Corporation
published: 
created: 2026-10-20
description: 依函式功能分類，逐行解析 Video Codec SDK 的 NvDecoder 如何用 CUVID 解析器與 NVDEC 硬體完成解碼、取幀與動態重設。
categorization: processor_architecture/GPU/nvidia/codec
tags:
  - NVDEC
  - Video-Codec-SDK
  - CUVID
  - 硬體解碼
  - CUDA-Driver-API
  - CPP
  - 原始碼解析
---

# NvDecoder 類別解析

> [!info] 檔案範圍
> - `NvDecoder.h`（361 行）：類別宣告、例外類別、錯誤處理巨集
> - `NvDecoder.cpp`（844 行）：實作
> - 相依：`nvcuvid.h`（CUVID 解析器 / 解碼器 API）、`NvCodecUtils.h`（`ck()`、`StopWatch`）
>
> 相關筆記：[[NVIDIA硬體解編碼器架構]]、[[x86_NVIDIA_dGPU_硬體解編碼研究筆記]]、Jetson 對應版本 [[NvVideoDecoder]]、跨平台整合背景 [[Multimedia_API_手刻ffmpeg_nvidia_hardware_decode]]

## 1. 一句話看懂

`NvDecoder` 把 **CUVID 解析器（parser）** 與 **NVDEC 硬體解碼器（decoder）** 包成一個類別：
你只要不斷呼叫 `Decode()` 餵入**一個 packet 的位元流**（已由 demuxer 切好，例如 [[Annex_B]] 格式的 [[NALU_Network_Abstraction_Layer_Unit]]），
解析器會**同步**觸發三個回呼函式，最後得到放在「幀池（frame pool）」裡的 NV12 / P016 / YUV444 影格，用 `GetFrame()` 取出。

## 2. 整體流程

```mermaid
sequenceDiagram
    participant App as 應用程式
    participant D as NvDecoder
    participant P as CUVID Parser
    participant H as NVDEC 硬體
    App->>D: 建構子（建立 ctxLock、stream、parser）
    App->>D: Decode(pData, nSize)
    D->>P: cuvidParseVideoData(packet)
    P-->>D: ① HandleVideoSequence（遇到序列標頭／格式改變）
    D->>H: cuvidCreateDecoder 或 cuvidReconfigureDecoder
    P-->>D: ② HandlePictureDecode（一張圖可解碼）
    D->>H: cuvidDecodePicture
    P-->>D: ③ HandlePictureDisplay（依顯示順序輸出）
    D->>H: cuvidMapVideoFrame → cuMemcpy2DAsync → cuvidUnmapVideoFrame
    D-->>App: 回傳「本次可取幀數」
    App->>D: GetFrame() 迴圈取出全部影格
```

**重點**：三個回呼都在呼叫 `Decode()` 的**同一個執行緒**內被同步執行，不是背景執行緒。

## 3. 函式分類總表

| 類別 | 函式 | 位置 |
|---|---|---|
| A. 錯誤處理與巨集 | `NVDECException`、`NVDEC_THROW_ERROR`、`NVDEC_API_CALL`、`CUDA_DRVAPI_CALL`、`START_TIMER` / `STOP_TIMER` | .h L36–79、.cpp L20–41 |
| B. 輔助靜態函式 | `GetVideoCodecString`、`GetVideoChromaFormatString`、`GetChromaHeightFactor`、`GetChromaPlaneCount` | .cpp L43–130 |
| C. 生命週期 | 建構子、解構子 | .cpp L703–781 |
| D. 資料輸入 | `Decode` | .cpp L783–798 |
| E. 回呼：Trampoline | `Handle*Proc`（static 轉接） | .h L254–274 |
| F. 回呼：序列 | `HandleVideoSequence`、`ReconfigureDecoder`、`setReconfigParams` | .cpp L167–505 |
| G. 回呼：解碼 | `HandlePictureDecode` | .cpp L510–530 |
| H. 回呼：顯示 | `HandlePictureDisplay` | .cpp L535–662 |
| I. SEI 與 AV1 | `GetSEIMessage`、`GetOperatingPoint` | .cpp L146–162、L664–701 |
| J. 影格取出 | `GetFrame`、`GetLockedFrame`、`UnlockFrame` | .cpp L800–844 |
| K. 查詢與統計 | `Get*` 系列 getter、計時器、session overhead | .h L109–245 |

---

## A. 錯誤處理與巨集

### A-1 `NVDECException`（.h L36–60）

```cpp
class NVDECException : public std::exception   // 繼承標準例外，可被 catch(std::exception&) 接住
{
public:
    NVDECException(const std::string& errorStr, const CUresult errorCode)
        : m_errorString(errorStr), m_errorCode(errorCode) {}   // 成員初始化列表：存錯誤訊息與 CUDA 錯誤碼

    virtual ~NVDECException() throw() {}                       // 解構子，throw() 表示不丟例外（舊式寫法）
    virtual const char* what() const throw() { return m_errorString.c_str(); } // 覆寫 what()，回傳訊息
    CUresult  getErrorCode() const { return m_errorCode; }     // 取得 CUDA 錯誤碼
    const std::string& getErrorString() const { return m_errorString; } // 取得錯誤字串（參考，不複製）
    static NVDECException makeNVDECException(const std::string& errorStr, const CUresult errorCode,
        const std::string& functionName, const std::string& fileName, int lineNo); // 靜態工廠：組合「函式名＋檔名＋行號」
private:
    std::string m_errorString;   // 錯誤訊息
    CUresult m_errorCode;        // CUDA driver API 錯誤碼
};
```

```cpp
inline NVDECException NVDECException::makeNVDECException(...)
{
    std::ostringstream errorLog;                       // 字串串流，用來拼接訊息
    errorLog << functionName << " : " << errorStr << " at " << fileName << ":" << lineNo << std::endl;
                                                       // 格式：函式 : 訊息 at 檔案:行號
    NVDECException exception(errorLog.str(), errorCode); // 建立例外物件
    return exception;                                  // 以值回傳（會複製／移動）
}
```

### A-2 錯誤巨集

```cpp
#define NVDEC_THROW_ERROR( errorStr, errorCode )  \
    do { throw NVDECException::makeNVDECException(errorStr, errorCode, __FUNCTION__, __FILE__, __LINE__); } while (0)
// do{...}while(0) 是巨集慣用法：讓巨集在 if/else 後面加分號也不會語法錯誤
// __FUNCTION__/__FILE__/__LINE__ 是編譯器預先定義，會在「巨集展開處」取值，所以能指出真正出錯的位置
```

```cpp
#define NVDEC_API_CALL( cuvidAPI )                              \
    do {                                                         \
        CUresult errorCode = cuvidAPI;                           \
        if( errorCode != CUDA_SUCCESS) {                         \
            std::ostringstream errorLog;                         \
            errorLog << #cuvidAPI << " returned error " << errorCode;  \
            throw NVDECException::makeNVDECException(errorLog.str(), errorCode, __FUNCTION__, __FILE__, __LINE__); \
        }                                                        \
    } while (0)
// #cuvidAPI 是「字串化運算子」：把傳入的 API 呼叫原文變成字串，錯誤訊息才會顯示是哪個函式失敗
```

`.cpp` 內另有兩組巨集：

```cpp
#define START_TIMER auto start = std::chrono::high_resolution_clock::now();
// 在「目前區塊」宣告變數 start，記錄起點

#define STOP_TIMER(print_message) int64_t elapsedTime = ...duration_cast<milliseconds>(now - start).count(); \
    std::cout << print_message << elapsedTime << " ms " << std::endl;
// 在目前區塊宣告 elapsedTime（毫秒）並印出
```

> [!warning] 巨集陷阱
> `START_TIMER` / `STOP_TIMER` 會**直接宣告變數**（`start`、`elapsedTime`），同一個作用域（scope）只能各用一次，之後才能用 `elapsedTime` 傳給 `addDecoderSessionOverHead()`。這也是為什麼 `ReconfigureDecoder` 把 `START_TIMER` 放在函式後段，避免與前面程式衝突。

```cpp
#define CUDA_DRVAPI_CALL( call )  do {                             \
        CUresult err__ = call;                                      \
        if (err__ != CUDA_SUCCESS) {                                \
            const char *szErrName = NULL;                           \
            cuGetErrorName(err__, &szErrName);                      \
            std::ostringstream errorLog;                            \
            errorLog << "CUDA driver API error " << szErrName;      \
            throw NVDECException::makeNVDECException(errorLog.str(), err__, __FUNCTION__, __FILE__, __LINE__); \
        } } while (0)
// 與 NVDEC_API_CALL 相同概念，但專門檢查 CUDA Driver API（cu* 開頭），並用 cuGetErrorName 把錯誤碼轉成名稱字串
```

### A-3 小型資料結構與列舉（.h L26–87）

```cpp
#define MAX_FRM_CNT 32                         // 解析器最多同時追蹤 32 張圖（SEI 陣列、解碼序號陣列的大小）

typedef enum {
    SEI_TYPE_TIME_CODE = 136,                   // H.264/HEVC 的 SEI payloadType：時間碼
    SEI_TYPE_USER_DATA_UNREGISTERED = 5         // SEI payloadType：未註冊的使用者資料
} SEI_H264_HEVC_PAYLOAD_TYPE;

struct Rect { int l, t, r, b; };                // 裁切矩形：左、上、右、下
struct Dim  { int w, h; };                      // 縮放尺寸：寬、高
```

---

## B. 輔助靜態函式（.cpp L43–130）

這四個函式是 `static`（檔案內部連結，只有本 `.cpp` 看得到），不屬於類別，用途是「把列舉值轉成可讀字串／數值」。

### B-1 `GetVideoCodecString`（L43–77）

```cpp
static const char * GetVideoCodecString(cudaVideoCodec eCodec) {
    static struct {                     // 函式內 static：只初始化一次，整個程式共用
        cudaVideoCodec eCodec;          // 編碼器列舉
        const char *name;               // 顯示名稱
    } aCodecName [] = {
        { cudaVideoCodec_MPEG1, "MPEG-1" }, ...  // 前 12 個依列舉值 0~11 順序排列
        { cudaVideoCodec_AV1,   "AV1"    },
        { cudaVideoCodec_NumCodecs, "Invalid" }, // 第 13 項：哨兵（sentinel）
        { cudaVideoCodec_YUV420, "YUV  4:2:0" }, // 之後是「原始像素格式」，列舉值為 FourCC 大數字
        ...
    };

    if (eCodec >= 0 && eCodec <= cudaVideoCodec_NumCodecs) {
        return aCodecName[eCodec].name;          // 列舉值剛好等於陣列索引，直接查表 O(1)
    }
    for (int i = cudaVideoCodec_NumCodecs + 1; i < sizeof(aCodecName) / sizeof(aCodecName[0]); i++) {
        if (eCodec == aCodecName[i].eCodec) {    // FourCC 值不連續，只能線性搜尋
            return aCodecName[eCodec].name;      // ⚠ 這裡應該是 aCodecName[i].name（原始碼 bug）
        }
    }
    return "Unknown";                            // 都找不到
}
```

> [!bug] 已知問題
> L73 用 `aCodecName[eCodec]`，但 `eCodec` 是 FourCC 大數字，會**越界存取陣列**。正確寫法應為 `aCodecName[i].name`。一般解碼壓縮格式（H.264 等）走第一個分支，不會觸發，所以平常沒事。

### B-2 `GetVideoChromaFormatString`（L79–94）

```cpp
static const char * GetVideoChromaFormatString(cudaVideoChromaFormat eChromaFormat) {
    static struct { cudaVideoChromaFormat eChromaFormat; const char *name; } aChromaFormatName[] = {
        { cudaVideoChromaFormat_Monochrome, "YUV 400 (Monochrome)" },  // 0：只有亮度
        { cudaVideoChromaFormat_420, "YUV 420" },                      // 1
        { cudaVideoChromaFormat_422, "YUV 422" },                      // 2
        { cudaVideoChromaFormat_444, "YUV 444" },                      // 3
    };
    if (eChromaFormat >= 0 && eChromaFormat < sizeof(aChromaFormatName) / sizeof(aChromaFormatName[0])) {
        return aChromaFormatName[eChromaFormat].name;                  // 列舉值 0~3 直接當索引
    }
    return "Unknown";
}
```

色度取樣概念可參考 [[影像取樣格式(YUV_RGB)詳解]]。

### B-3 `GetChromaHeightFactor` / `GetChromaPlaneCount`（L96–130）

```cpp
static float GetChromaHeightFactor(cudaVideoSurfaceFormat eSurfaceFormat)
{
    float factor = 0.5;                              // 預設 4:2:0：色度高度為亮度的一半
    switch (eSurfaceFormat) {
    case cudaVideoSurfaceFormat_NV12:                // 8 bit 4:2:0
    case cudaVideoSurfaceFormat_P016:                // 10/12/16 bit 4:2:0
        factor = 0.5; break;
    case cudaVideoSurfaceFormat_YUV444:              // 4:4:4：色度與亮度等高
    case cudaVideoSurfaceFormat_YUV444_16Bit:
        factor = 1.0; break;
    }
    return factor;
}

static int GetChromaPlaneCount(cudaVideoSurfaceFormat eSurfaceFormat)
{
    int numPlane = 1;                                // 預設 1 個色度平面（NV12 的 UV 是交錯存放在同一平面）
    switch (eSurfaceFormat) {
    case cudaVideoSurfaceFormat_NV12:
    case cudaVideoSurfaceFormat_P016:
        numPlane = 1; break;                         // UV 交錯 → 1 個平面
    case cudaVideoSurfaceFormat_YUV444:
    case cudaVideoSurfaceFormat_YUV444_16Bit:
        numPlane = 2; break;                         // U、V 各自獨立平面 → 2 個
    }
    return numPlane;
}
```

| 輸出格式 | 色度高度係數 | 色度平面數 | 每張影格總列數 |
|---|---|---|---|
| NV12 / P016 | 0.5 | 1 | `H + ceil(H×0.5)` = 1.5H |
| YUV444 / YUV444_16Bit | 1.0 | 2 | `H + H×2` = 3H |

NV12 版面見 [[NV12_YV12_YUV的主要格式]]。

### B-4 靜態成員與包裝（L132–140）

```cpp
std::map<int, int64_t> NvDecoder::sessionOverHead = { {0,0}, {1,0} };
// 靜態成員必須在 .cpp 定義一次。key=sessionID（執行緒編號）、value=初始化＋解構耗時(ms)
// 預先放 0、1 兩個 key，供雙執行緒測試使用

const char *NvDecoder::GetCodecString(cudaVideoCodec eCodec)
{
    return GetVideoCodecString(eCodec);   // 公開介面，轉呼叫上面的檔案內部靜態函式
}
```

---

## C. 生命週期：建構子與解構子

### C-1 建構子（.cpp L703–737）

```cpp
NvDecoder::NvDecoder(CUcontext cuContext, bool bUseDeviceFrame, cudaVideoCodec eCodec, bool bLowLatency,
    bool bDeviceFramePitched, const Rect *pCropRect, const Dim *pResizeDim, bool extract_user_SEI_Message,
    int maxWidth, int maxHeight, unsigned int clkRate, bool force_zero_latency) :
    // ── 成員初始化列表：直接把參數放進成員，比在函式體內賦值更有效率 ──
    m_cuContext(cuContext), m_bUseDeviceFrame(bUseDeviceFrame), m_eCodec(eCodec), m_bDeviceFramePitched(bDeviceFramePitched),
    m_bExtractSEIMessage(extract_user_SEI_Message), m_nMaxWidth (maxWidth), m_nMaxHeight(maxHeight),
    m_bForce_zero_latency(force_zero_latency)
{
    if (pCropRect) m_cropRect = *pCropRect;       // 有給裁切矩形才複製（預設 NULL）
    if (pResizeDim) m_resizeDim = *pResizeDim;    // 有給縮放尺寸才複製

    NVDEC_API_CALL(cuvidCtxLockCreate(&m_ctxLock, cuContext));
    // 建立「CUDA context 鎖」，之後傳給解碼器，讓 NVDEC 內部存取 context 時有互斥保護（多執行緒共用 context 時重要）

    ck(cuStreamCreate(&m_cuvidStream, CU_STREAM_DEFAULT));
    // 建立專屬 CUDA stream，之後 MapVideoFrame 與 cuMemcpy2DAsync 都用它，避免與預設 stream 互相阻塞
    // ⚠ cuStreamCreate 需要「目前執行緒已綁定 context」，這裡沒有 Push，依賴呼叫端先建立好 context

    decoderSessionID = 0;                          // 預設 session 編號 0

    if (m_bExtractSEIMessage)                      // 只有要抽取 SEI 時才配置相關資源
    {
        m_fpSEI = fopen("sei_message.txt", "wb");  // 以二進位寫入開檔（固定寫在目前工作目錄）
        m_pCurrSEIMessage = new CUVIDSEIMESSAGEINFO;           // 暫存目前這一包 SEI 的結構
        memset(&m_SEIMessagesDisplayOrder, 0, sizeof(m_SEIMessagesDisplayOrder)); // 清空 32 格的 SEI 陣列
    }

    CUVIDPARSERPARAMS videoParserParameters = {};  // 值初始化，所有欄位為 0
    videoParserParameters.CodecType = eCodec;      // 告訴解析器要解析哪種編碼
    videoParserParameters.ulMaxNumDecodeSurfaces = 1;
    // 初始值先給 1，真正數量由 HandleVideoSequence 的「回傳值 >1」覆寫（見 F-1）
    videoParserParameters.ulClockRate = clkRate;   // 時間戳時鐘，預設 1000 → 時間戳單位為毫秒
    videoParserParameters.ulMaxDisplayDelay = bLowLatency ? 0 : 1;
    // 顯示延遲：0 = 解完立刻輸出（低延遲，但 B-frame 重排序會受限）；1 = 允許緩衝 1 張以重排序
    videoParserParameters.pUserData = this;        // 把 this 傳進去，static 回呼才能轉回物件
    videoParserParameters.pfnSequenceCallback = HandleVideoSequenceProc;       // ① 序列回呼
    videoParserParameters.pfnDecodePicture    = HandlePictureDecodeProc;       // ② 解碼回呼
    videoParserParameters.pfnDisplayPicture   = m_bForce_zero_latency ? NULL : HandlePictureDisplayProc;
    // ③ 顯示回呼；若強制零延遲則設 NULL，改由 HandlePictureDecode 內部直接呼叫顯示（見 G）
    videoParserParameters.pfnGetOperatingPoint = HandleOperatingPointProc;     // AV1 SVC 專用
    videoParserParameters.pfnGetSEIMsg = m_bExtractSEIMessage ? HandleSEIMessagesProc : NULL; // 沒要 SEI 就不註冊
    NVDEC_API_CALL(cuvidCreateVideoParser(&m_hParser, &videoParserParameters)); // 建立解析器
}
```

**重點**
- 建構子**只建立 parser**，**不建立 decoder**。decoder 要等第一次拿到序列標頭（`HandleVideoSequence`）才知道解析度／格式，才能 `cuvidCreateDecoder`。
- `bUseDeviceFrame`：`true` → 輸出幀放在 GPU 記憶體（`cuMemAlloc`）；`false` → 放在主機記憶體（`new uint8_t[]`）。
- `bDeviceFramePitched`：`true` → 用 `cuMemAllocPitch`（每列補齊對齊，適合後續 kernel 存取，見 [[CPP&CUDA資料對齊]]）。

### C-2 解構子（.cpp L739–781）

```cpp
NvDecoder::~NvDecoder() {
    START_TIMER                                   // 開始計時（量測反初始化耗時）

    if (m_pCurrSEIMessage) { delete m_pCurrSEIMessage; m_pCurrSEIMessage = NULL; } // 釋放暫存 SEI 結構
    if (m_fpSEI) { fclose(m_fpSEI); m_fpSEI = NULL; }                                // 關閉 SEI 檔案

    if (m_hParser) { cuvidDestroyVideoParser(m_hParser); }
    // 先銷毀 parser：之後不會再有任何回呼進入本物件（避免在釋放資源途中又被呼叫）

    cuCtxPushCurrent(m_cuContext);                // 綁定 context 到本執行緒，才能釋放屬於它的資源
    if (m_hDecoder) { cuvidDestroyDecoder(m_hDecoder); }   // 銷毀 NVDEC 解碼器

    std::lock_guard<std::mutex> lock(m_mtxVPFrame);        // RAII 上鎖，保護幀池（見 [[std__lock_guard]]）
    for (uint8_t *pFrame : m_vpFrame)             // 範圍 for 逐一釋放幀池
    {
        if (m_bUseDeviceFrame) { cuMemFree((CUdeviceptr)pFrame); }   // GPU 記憶體用 cuMemFree
        else                   { delete[] pFrame; }                  // 主機記憶體用 delete[]（對應 new[]）
    }
    cuCtxPopCurrent(NULL);                        // 解除 context 綁定

    cuvidCtxLockDestroy(m_ctxLock);               // 銷毀 context 鎖

    STOP_TIMER("Session Deinitialization Time: ");           // 印出耗時
    NvDecoder::addDecoderSessionOverHead(getDecoderSessionID(), elapsedTime);  // 累加到 session 統計
}
```

> [!warning] 資源洩漏
> 建構子 `cuStreamCreate` 建立的 `m_cuvidStream` **在解構子中沒有 `cuStreamDestroy`**，每個 `NvDecoder` 物件會洩漏一個 stream。長時間反覆建立／銷毀 decoder（例如動態增減相機路數）需自行補上。
> 另外，被 `GetLockedFrame` 取走但沒 `UnlockFrame` 的幀，也不在 `m_vpFrame` 內，解構子不會釋放。

---

## D. 資料輸入：`Decode`（.cpp L783–798）

```cpp
int NvDecoder::Decode(const uint8_t *pData, int nSize, int nFlags, int64_t nTimestamp)
{
    m_nDecodedFrame = 0;                          // 本次呼叫「已產生的可顯示幀數」歸零
    m_nDecodedFrameReturned = 0;                  // 本次呼叫「已被 GetFrame 取走的數量」歸零
    CUVIDSOURCEDATAPACKET packet = { 0 };         // CUVID 的輸入封包結構，全部清零
    packet.payload = pData;                       // 位元流資料指標
    packet.payload_size = nSize;                  // 位元流長度（byte）
    packet.flags = nFlags | CUVID_PKT_TIMESTAMP;  // 一律標示「此封包帶有有效時間戳」
    packet.timestamp = nTimestamp;                // 時間戳（單位由 clkRate 決定）
    if (!pData || nSize == 0) {
        packet.flags |= CUVID_PKT_ENDOFSTREAM;    // 傳入空資料 = 串流結束，讓解析器吐出殘留的幀（flush）
    }
    NVDEC_API_CALL(cuvidParseVideoData(m_hParser, &packet));
    // 在這個呼叫「內部」會同步觸發 ①②③ 回呼；回來時本次所有可顯示幀都已經在幀池裡
    return m_nDecodedFrame;                       // 回傳本次可取幀數（可能 0 張、1 張或多張）
}
```

**使用規則**
1. 每次 `Decode()` 會重設計數，**必須先把上一次的幀用 `GetFrame()` 全部取完**，才能再 `Decode()`。
2. 回傳 0 不是錯誤：可能還在 DPB 重排序等待，或為 `ulMaxDisplayDelay=1` 的延遲。
3. 結束時傳 `Decode(NULL, 0)` 把殘留幀沖出來。
4. 輸入 packet 常由 FFmpeg `av_read_frame()` 取得（見 [[AVPacket]]），H.264/HEVC 要用 Annex-B 格式（MP4 需先過 bitstream filter，這也是 AppDecPerf 不吃 mp4 的原因，見 [[x86_NVIDIA_dGPU_硬體解編碼研究筆記]]）。

---

## E. 回呼轉接：static Trampoline（.h L251–302）

CUVID 要的是 **C 函式指標**，無法直接傳「物件的成員函式」。做法：用 `static` 函式（沒有隱含 `this`）當轉接頭，再從 `pUserData` 轉回物件（見 [[static函式]]）。

```cpp
static int CUDAAPI HandleVideoSequenceProc(void *pUserData, CUVIDEOFORMAT *pVideoFormat)
{ return ((NvDecoder *)pUserData)->HandleVideoSequence(pVideoFormat); }
// CUDAAPI：呼叫慣例巨集（Windows 下為 __stdcall）
// pUserData 就是建構子裡設定的 this；強制轉型後呼叫真正的成員函式
```

| Trampoline | 轉呼叫 | 觸發時機 |
|---|---|---|
| `HandleVideoSequenceProc` | `HandleVideoSequence` | 解析到序列標頭（SPS/VPS 等）或格式改變 |
| `HandlePictureDecodeProc` | `HandlePictureDecode` | 一張圖的資料已就緒，可送去解碼 |
| `HandlePictureDisplayProc` | `HandlePictureDisplay` | 一張圖解完且輪到顯示順序 |
| `HandleOperatingPointProc` | `GetOperatingPoint` | AV1 序列標頭有多個 operating point |
| `HandleSEIMessagesProc` | `GetSEIMessage` | 一張圖的所有未註冊 SEI 解析完畢 |

---

## F. 序列回呼與動態重設

### F-1 `HandleVideoSequence`（.cpp L164–351）— 建立解碼器

**回傳值意義**：`0` = 失敗、`1` = 成功、`>1` = 覆寫解析器的 DPB 大小（`ulMaxNumDecodeSurfaces`）。本函式回傳 `nDecodeSurface`（= `min_num_decode_surfaces`），所以等於「告訴解析器真正需要幾個解碼 surface」。

#### 第一段：印出串流資訊（L169–183）

```cpp
START_TIMER                                    // 量測 session 初始化時間
m_videoInfo.str("");                           // 清空字串串流內容
m_videoInfo.clear();                           // 清除錯誤旗標（eofbit 等）
m_videoInfo << "Video Input Information" << std::endl
    << "\tCodec        : " << GetVideoCodecString(pVideoFormat->codec) << std::endl      // 編碼名稱
    << "\tFrame rate   : " << numerator << "/" << denominator << " = " << 比值 << " fps"  // 幀率（分數＋小數）
    << "\tSequence     : " << (progressive_sequence ? "Progressive" : "Interlaced")      // 逐行／交錯
    << "\tCoded size   : [" << coded_width << ", " << coded_height << "]"               // 編碼尺寸（含 16 對齊填充）
    << "\tDisplay area : [" << left << top << right << bottom << "]"                    // 實際顯示區（去除填充）
    << "\tChroma       : " << GetVideoChromaFormatString(...)                            // 色度取樣
    << "\tBit depth    : " << bit_depth_luma_minus8 + 8;                                 // 位元深度
m_videoInfo << std::endl;
```

> 例：1080p 的 `coded_height=1088`、`display_area.bottom=1080`，因為編碼以 16×16 巨集區塊為單位。

#### 第二段：查詢硬體能力（L185–228）

```cpp
int nDecodeSurface = pVideoFormat->min_num_decode_surfaces;   // 此序列需要的最少解碼 surface 數（DPB 大小）

CUVIDDECODECAPS decodecaps;
memset(&decodecaps, 0, sizeof(decodecaps));                    // 結構清零

decodecaps.eCodecType = pVideoFormat->codec;                   // 輸入條件：編碼種類
decodecaps.eChromaFormat = pVideoFormat->chroma_format;        // 輸入條件：色度格式
decodecaps.nBitDepthMinus8 = pVideoFormat->bit_depth_luma_minus8; // 輸入條件：位元深度

CUDA_DRVAPI_CALL(cuCtxPushCurrent(m_cuContext));               // 綁定 context（cuvid* 呼叫需要當前 context）
NVDEC_API_CALL(cuvidGetDecoderCaps(&decodecaps));              // 向驅動詢問：這張 GPU 支不支援？上限多少？
CUDA_DRVAPI_CALL(cuCtxPopCurrent(NULL));                       // 解除綁定

if(!decodecaps.bIsSupported){                                  // 不支援此 codec/色度/位元深度組合
    NVDEC_THROW_ERROR("Codec not supported on this GPU", CUDA_ERROR_NOT_SUPPORTED);
    return nDecodeSurface;                                     // ⚠ 這行永遠執行不到（上一行已丟例外）
}

if ((coded_width > decodecaps.nMaxWidth) || (coded_height > decodecaps.nMaxHeight)){
    // 解析度超過硬體上限 → 組一段含「目前解析度／最大支援」的訊息後丟例外
    ...
    NVDEC_THROW_ERROR(cErr, CUDA_ERROR_NOT_SUPPORTED);
}

if ((coded_width>>4)*(coded_height>>4) > decodecaps.nMaxMBCount){
    // 巨集區塊數超過上限（>>4 = ÷16，得到 MB 行列數相乘）→ 同樣丟例外
    ...
}
```

#### 第三段：已有 decoder → 走重設路徑（L230–234）

```cpp
if (m_nWidth && m_nLumaHeight && m_nChromaHeight) {
    // 這三個成員在「第一次建立」後才會被設成非 0，所以非 0 代表 decoder 已存在
    return ReconfigureDecoder(pVideoFormat);   // 中途又收到序列標頭（解析度／參數改變）→ 重設而非重建
}
```

#### 第四段：決定輸出格式（L236–264）

```cpp
m_eCodec = pVideoFormat->codec;                     // 建構子已設過，這裡再以實際解析結果修正
m_eChromaFormat = pVideoFormat->chroma_format;      // 記錄色度格式
m_nBitDepthMinus8 = pVideoFormat->bit_depth_luma_minus8; // 記錄位元深度 − 8
m_nBPP = m_nBitDepthMinus8 > 0 ? 2 : 1;             // 每個樣本位元組數：8bit=1、>8bit=2

if (m_eChromaFormat == cudaVideoChromaFormat_420 || cudaVideoChromaFormat_Monochrome)
    // ⚠ 條件式寫錯：「|| cudaVideoChromaFormat_Monochrome」是常數（值為 0 → 恆為 false），並非比較
    m_eOutputFormat = pVideoFormat->bit_depth_luma_minus8 ? cudaVideoSurfaceFormat_P016 : cudaVideoSurfaceFormat_NV12;
    // 4:2:0：8bit→NV12，>8bit→P016
else if (m_eChromaFormat == cudaVideoChromaFormat_444)
    m_eOutputFormat = bit_depth_luma_minus8 ? cudaVideoSurfaceFormat_YUV444_16Bit : cudaVideoSurfaceFormat_YUV444;
else if (m_eChromaFormat == cudaVideoChromaFormat_422)
    m_eOutputFormat = cudaVideoSurfaceFormat_NV12;  // 目前硬體沒有 4:2:2 輸出，降成 4:2:0

// 檢查硬體是否支援該輸出格式；nOutputFormatMask 是位元遮罩（第 n 位 = 支援列舉值 n）
if (!(decodecaps.nOutputFormatMask & (1 << m_eOutputFormat)))
{
    // 不支援就依序嘗試備援：NV12 → P016 → YUV444 → YUV444_16Bit，全部不支援則丟例外
}
m_videoFormat = *pVideoFormat;                      // 整份格式資訊複製保存，供 ReconfigureDecoder 比較用
```

> [!bug] 單色（Monochrome）判斷
> 因為上面的 `|| cudaVideoChromaFormat_Monochrome` 恆為 false，單色影片不會進第一個分支，三個 `else if` 也都不符，`m_eOutputFormat` 保持預設 `NV12`（結果剛好合理，但並非原作者意圖）。應改為 `|| m_eChromaFormat == cudaVideoChromaFormat_Monochrome`。

#### 第五段：填寫建立參數（L266–298）

```cpp
CUVIDDECODECREATEINFO videoDecodeCreateInfo = { 0 };
videoDecodeCreateInfo.CodecType = pVideoFormat->codec;          // 編碼種類
videoDecodeCreateInfo.ChromaFormat = pVideoFormat->chroma_format; // 輸入串流的色度格式
videoDecodeCreateInfo.OutputFormat = m_eOutputFormat;           // 輸出 surface 格式
videoDecodeCreateInfo.bitDepthMinus8 = pVideoFormat->bit_depth_luma_minus8;
if (pVideoFormat->progressive_sequence)
    videoDecodeCreateInfo.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;    // 逐行：不需去交錯（Weave = 直接合併）
else
    videoDecodeCreateInfo.DeinterlaceMode = cudaVideoDeinterlaceMode_Adaptive; // 交錯：使用自適應去交錯
videoDecodeCreateInfo.ulNumOutputSurfaces = 2;                  // 可同時被 Map 出來的輸出 surface 數（2 = 雙緩衝）
videoDecodeCreateInfo.ulCreationFlags = cudaVideoCreate_PreferCUVID; // 偏好 NVDEC 硬體（JPEG 仍由 CUDA 解）
videoDecodeCreateInfo.ulNumDecodeSurfaces = nDecodeSurface;     // DPB 解碼 surface 數
videoDecodeCreateInfo.vidLock = m_ctxLock;                      // 建構子建立的 context 鎖
videoDecodeCreateInfo.ulWidth = pVideoFormat->coded_width;      // 編碼寬
videoDecodeCreateInfo.ulHeight = pVideoFormat->coded_height;    // 編碼高

// AV1：序列標頭內含「最大寬高」，若使用者沒預先指定就採用，之後解析度變動才不需重建
if (pVideoFormat->codec == cudaVideoCodec_AV1 && pVideoFormat->seqhdr_data_length > 0)
{
    if (!(m_nMaxWidth > pVideoFormat->coded_width || m_nMaxHeight > pVideoFormat->coded_height))
    {
        CUVIDEOFORMATEX *vidFormatEx = (CUVIDEOFORMATEX *)pVideoFormat; // 擴充結構，含 AV1 序列標頭資訊
        m_nMaxWidth = vidFormatEx->av1.max_width;
        m_nMaxHeight = vidFormatEx->av1.max_height;
    }
}
if (m_nMaxWidth < (int)pVideoFormat->coded_width)  m_nMaxWidth = pVideoFormat->coded_width;   // 最大值至少 ≥ 目前
if (m_nMaxHeight < (int)pVideoFormat->coded_height) m_nMaxHeight = pVideoFormat->coded_height;
videoDecodeCreateInfo.ulMaxWidth = m_nMaxWidth;     // 解碼器預留上限（之後 Reconfigure 不能超過）
videoDecodeCreateInfo.ulMaxHeight = m_nMaxHeight;
```

#### 第六段：裁切／縮放設定（L300–325）

```cpp
if (!(m_cropRect.r && m_cropRect.b) && !(m_resizeDim.w && m_resizeDim.h)) {
    // 情況 A：沒裁切也沒縮放（預設）
    m_nWidth = display_area.right - display_area.left;        // 輸出寬 = 顯示區寬（去除編碼填充）
    m_nLumaHeight = display_area.bottom - display_area.top;   // 輸出高 = 顯示區高
    videoDecodeCreateInfo.ulTargetWidth = pVideoFormat->coded_width;   // 解碼器輸出 surface 仍是編碼尺寸
    videoDecodeCreateInfo.ulTargetHeight = pVideoFormat->coded_height;
    // 之後複製時只取左上角 m_nWidth × m_nLumaHeight，等於軟體端去掉填充
} else {
    if (m_resizeDim.w && m_resizeDim.h) {                     // 情況 B：要縮放
        videoDecodeCreateInfo.display_area = 原始顯示區;       // 來源區域 = 原始顯示區
        m_nWidth = m_resizeDim.w;  m_nLumaHeight = m_resizeDim.h;  // 輸出尺寸 = 使用者指定
    }
    if (m_cropRect.r && m_cropRect.b) {                       // 情況 C：要裁切（可與縮放並用，裁切覆蓋 display_area）
        videoDecodeCreateInfo.display_area = m_cropRect 的 l/t/r/b;
        m_nWidth = m_cropRect.r - m_cropRect.l;               // 若同時有縮放，這裡會覆蓋上面的 m_nWidth
        m_nLumaHeight = m_cropRect.b - m_cropRect.t;
    }
    videoDecodeCreateInfo.ulTargetWidth = m_nWidth;           // 由 NVDEC 硬體直接輸出目標尺寸
    videoDecodeCreateInfo.ulTargetHeight = m_nLumaHeight;
}
```

> [!tip] 硬體縮放／裁切
> `display_area`（來源區域）＋ `ulTargetWidth/Height`（目標尺寸）讓 NVDEC 的後處理單元在解碼同時完成**裁切與縮放**，不佔 CUDA 核心。

> [!warning] 同時給裁切與縮放
> 情況 C 會覆寫情況 B 的 `m_nWidth/m_nLumaHeight`，結果是「依裁切尺寸輸出」，`m_resizeDim` 的尺寸實際不生效。若要「先裁再縮」，需自行在 CUDA 端處理。

#### 第七段：記錄衍生量並建立解碼器（L327–351）

```cpp
m_nChromaHeight = (int)(ceil(m_nLumaHeight * GetChromaHeightFactor(m_eOutputFormat))); // 色度高度（向上取整）
m_nNumChromaPlanes = GetChromaPlaneCount(m_eOutputFormat);   // 色度平面數
m_nSurfaceHeight = videoDecodeCreateInfo.ulTargetHeight;     // NVDEC 輸出 surface 的高（後續算色度偏移用）
m_nSurfaceWidth = videoDecodeCreateInfo.ulTargetWidth;       // NVDEC 輸出 surface 的寬
m_displayRect.b/t/l/r = videoDecodeCreateInfo.display_area.…; // 保存目前 display_area，Reconfigure 需沿用

m_videoInfo << "Video Decoding Params:" ... << "\tDeinterlace  : "
    << std::vector<const char *>{"Weave", "Bob", "Adaptive"}[videoDecodeCreateInfo.DeinterlaceMode];
// 臨時 vector + 索引：把列舉值 0/1/2 轉成字串；僅用於資訊輸出

CUDA_DRVAPI_CALL(cuCtxPushCurrent(m_cuContext));
NVDEC_API_CALL(cuvidCreateDecoder(&m_hDecoder, &videoDecodeCreateInfo)); // ★ 真正建立 NVDEC 解碼器
CUDA_DRVAPI_CALL(cuCtxPopCurrent(NULL));
STOP_TIMER("Session Initialization Time: ");                 // 印出初始化耗時
NvDecoder::addDecoderSessionOverHead(getDecoderSessionID(), elapsedTime); // 累加到 session 統計
return nDecodeSurface;                                       // 回傳 DPB 大小給解析器
```

---

### F-2 `ReconfigureDecoder`（.cpp L353–462）— 不重建、只改參數

用途：串流中途解析度改變（如自適應位元率、多段拼接）時，**重用同一個 decoder**，省下重建的時間。

```cpp
// ── 不支援的變更：位元深度、色度格式 ──
if (bit_depth_luma_minus8 != m_videoFormat.bit_depth_luma_minus8 || bit_depth_chroma_minus8 != ...)
    NVDEC_THROW_ERROR("Reconfigure Not supported for bit depth change", ...);   // 位元深度變 → 只能重建
if (chroma_format != m_videoFormat.chroma_format)
    NVDEC_THROW_ERROR("Reconfigure Not supported for chroma format change", ...); // 色度格式變 → 只能重建

// ── 判斷「變了什麼」 ──
bool bDecodeResChange = !(coded_width == 舊 coded_width && coded_height == 舊 coded_height); // 編碼解析度是否改變
bool bDisplayRectChange = !(display_area 四個邊界全相同);                                     // 顯示區是否改變

int nDecodeSurface = pVideoFormat->min_num_decode_surfaces;   // 新序列的 DPB 大小

// ── 超過建立時的上限 ──
if (coded_width > m_nMaxWidth || coded_height > m_nMaxHeight) {
    if ((m_eCodec != cudaVideoCodec_VP9) || m_bReconfigExternal)
        NVDEC_THROW_ERROR("Reconfigure Not supported when width/height > maxwidth/maxheight", ...);
    return 1;     // VP9 例外：交給驅動自己處理（回傳 1 = 成功但不動作）
}

// ── 只有顯示區變、編碼解析度沒變、也沒有外部要求（例如 1920x1080 ↔ 1920x1088）──
if (!bDecodeResChange && !m_bReconfigExtPPChange) {
    if (bDisplayRectChange) {
        m_nWidth = 新顯示區寬;  m_nLumaHeight = 新顯示區高;     // 只更新輸出尺寸記錄
        m_nChromaHeight = (int)ceil(m_nLumaHeight * GetChromaHeightFactor(m_eOutputFormat));
        m_nNumChromaPlanes = GetChromaPlaneCount(m_eOutputFormat);
    }
    return 1;     // 不需要呼叫 cuvidReconfigureDecoder
}

// ── 準備重設參數 ──
CUVIDRECONFIGUREDECODERINFO reconfigParams = { 0 };
reconfigParams.ulWidth  = m_videoFormat.coded_width  = pVideoFormat->coded_width;   // 新編碼寬（同時更新快取）
reconfigParams.ulHeight = m_videoFormat.coded_height = pVideoFormat->coded_height;  // 新編碼高
// 預設：沿用舊的 display_area 與目標尺寸 → 解碼器會把新解析度「縮放成原本輸出尺寸」，輸出大小不變，顯示端不會閃動
reconfigParams.display_area.* = m_displayRect.*;
reconfigParams.ulTargetWidth  = m_nSurfaceWidth;
reconfigParams.ulTargetHeight = m_nSurfaceHeight;

// ── 若是外部明確要求（setReconfigParams 設旗標），才完整更新顯示區與目標尺寸 ──
if ((m_bReconfigExternal && bDecodeResChange) || m_bReconfigExtPPChange) {
    m_bReconfigExternal = false;          // 旗標消耗掉
    m_bReconfigExtPPChange = false;
    m_videoFormat = *pVideoFormat;        // 整份格式更新
    // 其後邏輯與 F-1 第六段（裁切／縮放）相同：算出 m_nWidth/m_nLumaHeight、reconfigParams.display_area、ulTarget*
    ...
    m_nChromaHeight = ...;  m_nNumChromaPlanes = ...;     // 重新計算衍生量
    m_nSurfaceHeight = reconfigParams.ulTargetHeight;     // 更新 surface 尺寸記錄
    m_nSurfaceWidth  = reconfigParams.ulTargetWidth;
    m_displayRect.* = reconfigParams.display_area.*;      // 更新顯示區記錄
}

reconfigParams.ulNumDecodeSurfaces = nDecodeSurface;      // DPB 大小

START_TIMER
CUDA_DRVAPI_CALL(cuCtxPushCurrent(m_cuContext));
NVDEC_API_CALL(cuvidReconfigureDecoder(m_hDecoder, &reconfigParams));  // ★ 真正重設
CUDA_DRVAPI_CALL(cuCtxPopCurrent(NULL));
STOP_TIMER("Session Reconfigure Time: ");
return nDecodeSurface;
```

**決策表**

| 情況 | 行為 |
|---|---|
| 位元深度／色度格式改變 | 丟例外（只能銷毀重建） |
| 新解析度 > 建立時 `MaxWidth/Height` | 丟例外（VP9 且無外部要求則交給驅動） |
| 只有顯示區改變 | 只更新 `m_nWidth` 等記錄，不呼叫 API |
| 編碼解析度改變、無外部要求 | `cuvidReconfigureDecoder`，**輸出尺寸維持不變**（硬體縮放） |
| 有 `setReconfigParams` 要求 | 輸出尺寸依新的裁切／縮放設定更新 |

### F-3 `setReconfigParams`（.cpp L464–505）— 外部要求更改裁切／縮放

```cpp
int NvDecoder::setReconfigParams(const Rect *pCropRect, const Dim *pResizeDim)
{
    m_bReconfigExternal = true;           // 標記「外部有要求重設」
    m_bReconfigExtPPChange = false;       // 先假設後處理（crop/resize）沒變
    if (pCropRect) {
        if (!(四邊與目前 m_cropRect 全相同)) {   // 有差異才處理
            m_bReconfigExtPPChange = true;        // 標記「後處理參數確實有變」
            m_cropRect = *pCropRect;              // 更新記錄
        }
    }
    if (pResizeDim) {
        if (!(w/h 與 m_resizeDim 相同)) { m_bReconfigExtPPChange = true; m_resizeDim = *pResizeDim; }
    }

    // 輸出尺寸會變 → 舊尺寸的幀池全部作廢，逐一釋放
    uint8_t *pFrame = NULL;
    while (!m_vpFrame.empty()) {
        pFrame = m_vpFrame.back();            // 從尾端取
        m_vpFrame.pop_back();                 // 移出 vector
        if (m_bUseDeviceFrame) {
            CUDA_DRVAPI_CALL(cuCtxPushCurrent(m_cuContext));
            CUDA_DRVAPI_CALL(cuMemFree((CUdeviceptr)pFrame));  // GPU 記憶體釋放
            CUDA_DRVAPI_CALL(cuCtxPopCurrent(NULL));
        } else {
            delete pFrame;                    // ⚠ 應為 delete[] pFrame（配置時是 new uint8_t[]）
        }
    }
    return 1;
}
```

> [!important] 生效時機
> `setReconfigParams` 本身**不會立刻改變 decoder**，只是設定旗標與清幀池。真正套用要等**下一次** `HandleVideoSequence`（也就是串流再次出現序列標頭、通常是新 IDR＋新 SPS）進入 `ReconfigureDecoder` 時。
> 另外它**沒有上鎖**，呼叫時必須確保沒有其他執行緒正在取用幀池。

---

## G. 解碼回呼：`HandlePictureDecode`（.cpp L507–530）

```cpp
int NvDecoder::HandlePictureDecode(CUVIDPICPARAMS *pPicParams) {
    if (!m_hDecoder) {                         // decoder 還沒建立（沒收到序列標頭就來了圖片）
        NVDEC_THROW_ERROR("Decoder not initialized.", CUDA_ERROR_NOT_INITIALIZED);
        return false;                          // 不會執行到（已丟例外）
    }
    m_nPicNumInDecodeOrder[pPicParams->CurrPicIdx] = m_nDecodePicCnt++;
    // 記錄「此 surface 索引」對應的「解碼順序編號」，之後解碼出錯時能印出是第幾張

    CUDA_DRVAPI_CALL(cuCtxPushCurrent(m_cuContext));
    NVDEC_API_CALL(cuvidDecodePicture(m_hDecoder, pPicParams));   // ★ 把這張圖送進 NVDEC（非同步，立即返回）

    if (m_bForce_zero_latency && ((!pPicParams->field_pic_flag) || (pPicParams->second_field)))
    {
        // 強制零延遲：建構子把 pfnDisplayPicture 設成 NULL，所以解析器不會呼叫顯示回呼，改在此「手動」觸發
        // 條件：是整幀（非場），或是場圖中的第二場（兩場湊齊一幀）
        CUVIDPARSERDISPINFO dispInfo;
        memset(&dispInfo, 0, sizeof(dispInfo));
        dispInfo.picture_index = pPicParams->CurrPicIdx;            // 要顯示的 surface 索引
        dispInfo.progressive_frame = !pPicParams->field_pic_flag;   // 非場圖 = 逐行幀
        dispInfo.top_field_first = pPicParams->bottom_field_flag ^ 1; // 底場旗標取反 = 頂場優先
        HandlePictureDisplay(&dispInfo);                            // 直接呼叫顯示處理
    }
    CUDA_DRVAPI_CALL(cuCtxPopCurrent(NULL));
    return 1;                                  // 回傳 ≥1 = 成功
}
```

**零延遲的取捨**：解析器的顯示順序是依 DPB 重排序決定的，H.264 若 VUI 沒設 `num_reorder_frames=0` 就必然有顯示延遲（即使是全 I 幀或 IPPP）。強制零延遲＝**解碼順序就是顯示順序**，只適用於沒有 B-frame 的串流，否則畫面順序會錯亂。相關幀型概念見 [[Instantaneous_Decoder-Refresh_Frame]]。

---

## H. 顯示回呼：`HandlePictureDisplay`（.cpp L532–662）— 取出影格

這是整個類別**最核心**的函式：把 NVDEC 輸出的 surface 搬到使用者可用的緩衝區。

### H-1 設定後處理參數（L536–541）

```cpp
CUVIDPROCPARAMS videoProcessingParameters = {};
videoProcessingParameters.progressive_frame = pDispInfo->progressive_frame;      // 是否逐行幀
videoProcessingParameters.second_field = pDispInfo->repeat_first_field + 1;      // 第二場旗標（交錯處理用）
videoProcessingParameters.top_field_first = pDispInfo->top_field_first;          // 頂場優先
videoProcessingParameters.unpaired_field = pDispInfo->repeat_first_field < 0;    // 落單場（沒有配對的場）
videoProcessingParameters.output_stream = m_cuvidStream;                         // 後處理使用的 CUDA stream
```

### H-2 SEI 輸出（L543–582）

```cpp
if (m_bExtractSEIMessage)
{
    if (m_SEIMessagesDisplayOrder[pDispInfo->picture_index].pSEIData)   // 這張圖有 SEI 資料
    {
        uint8_t *seiBuffer = (uint8_t *)(…pSEIData);                    // SEI 資料緩衝區起點
        uint32_t seiNumMessages = …sei_message_count;                   // 此圖有幾筆 SEI 訊息
        CUSEIMESSAGE *seiMessagesInfo = …pSEIMessage;                   // 每筆訊息的描述（型別、大小）
        if (m_fpSEI)
        {
            for (uint32_t i = 0; i < seiNumMessages; i++)
            {
                if (m_eCodec == cudaVideoCodec_H264 || cudaVideoCodec_H264_SVC || cudaVideoCodec_H264_MVC || cudaVideoCodec_HEVC)
                {   // ⚠ 這個 || 串也是「後三項恆為 true」的寫法錯誤，等於永遠進入
                    switch (seiMessagesInfo[i].sei_message_type)
                    {
                        case SEI_TYPE_TIME_CODE:                         // 136：時間碼
                            fwrite((HEVCSEITIMECODE *)seiBuffer, sizeof(HEVCSEITIMECODE), 1, m_fpSEI); break;
                        case SEI_TYPE_USER_DATA_UNREGISTERED:            // 5：使用者自訂資料
                            fwrite(seiBuffer, seiMessagesInfo[i].sei_message_size, 1, m_fpSEI); break;
                    }
                }
                if (m_eCodec == cudaVideoCodec_AV1)                      // AV1：不分型別直接寫
                    fwrite(seiBuffer, seiMessagesInfo[i].sei_message_size, 1, m_fpSEI);
                seiBuffer += seiMessagesInfo[i].sei_message_size;        // 指標移到下一筆訊息
            }
        }
        free(…pSEIData);      // 釋放 GetSEIMessage 時 malloc 的資料
        free(…pSEIMessage);   // 釋放訊息描述陣列
    }
}
```

### H-3 Map 解碼結果（L584–596）

```cpp
CUdeviceptr dpSrcFrame = 0;                // 取得的 GPU 端 surface 位址
unsigned int nSrcPitch = 0;                // 該 surface 的 pitch（每列位元組數，含對齊）
CUDA_DRVAPI_CALL(cuCtxPushCurrent(m_cuContext));
NVDEC_API_CALL(cuvidMapVideoFrame(m_hDecoder, pDispInfo->picture_index, &dpSrcFrame, &nSrcPitch, &videoProcessingParameters));
// Map：等待該圖解碼完成，並執行後處理（縮放／裁切／去交錯），回傳可被 CUDA 讀取的位址
// 這是「同步點」：硬體還沒解完會在這裡阻塞

CUVIDGETDECODESTATUS DecodeStatus;
memset(&DecodeStatus, 0, sizeof(DecodeStatus));
CUresult result = cuvidGetDecodeStatus(m_hDecoder, pDispInfo->picture_index, &DecodeStatus); // 查詢硬體解碼狀態
if (result == CUDA_SUCCESS && (DecodeStatus.decodeStatus == cuvidDecodeStatus_Error || DecodeStatus.decodeStatus == cuvidDecodeStatus_Error_Concealed))
{
    printf("Decode Error occurred for picture %d\n", m_nPicNumInDecodeOrder[pDispInfo->picture_index]);
    // 位元流有錯（含「已遮蔽」錯誤）→ 只印訊息，不中斷；用前面記錄的解碼序號指出是哪一張
}
```

### H-4 從幀池取得一塊緩衝區（L598–624）

```cpp
uint8_t *pDecodedFrame = nullptr;
{
    std::lock_guard<std::mutex> lock(m_mtxVPFrame);     // 區塊作用域鎖，離開大括號自動解鎖（[[std__mutex]]）
    if ((unsigned)++m_nDecodedFrame > m_vpFrame.size())
    {   // 先把「本次已解出幀數」+1；若超過池內現有數量 → 庫存不夠，新配置一塊
        m_nFrameAlloc++;                                // 統計：總共新配置過幾次
        uint8_t *pFrame = NULL;
        if (m_bUseDeviceFrame)
        {
            if (m_bDeviceFramePitched)
                cuMemAllocPitch((CUdeviceptr *)&pFrame, &m_nDeviceFramePitch,
                    GetWidth() * m_nBPP,                                        // 每列有效位元組數
                    m_nLumaHeight + (m_nChromaHeight * m_nNumChromaPlanes), 16); // 總列數；16 = 元素大小提示
                // 驅動會回傳對齊後的 pitch 存入 m_nDeviceFramePitch
            else
                cuMemAlloc((CUdeviceptr *)&pFrame, GetFrameSize());             // 連續線性配置，pitch = 寬 × BPP
        }
        else
            pFrame = new uint8_t[GetFrameSize()];                               // 主機記憶體
        m_vpFrame.push_back(pFrame);                    // 放進幀池
    }
    pDecodedFrame = m_vpFrame[m_nDecodedFrame - 1];     // 取第 N 塊（N = 這是本次第幾幀）
}
```

> **幀池機制**：池子是 `std::vector<uint8_t*>`（[[std__vector]]），第 N 次 `Decode()` 內的第 k 張幀固定用 `m_vpFrame[k-1]`。所以**下一次 `Decode()` 會覆蓋同一批緩衝區**，這就是 `GetFrame()` 回傳的指標「只在下次 Decode 前有效」的原因。要長期持有請用 `GetLockedFrame()`（見 J）。

### H-5 複製像素（L626–653）

```cpp
CUDA_MEMCPY2D m = { 0 };                                  // 2D 複製描述結構，清零
m.srcMemoryType = CU_MEMORYTYPE_DEVICE;                   // 來源：GPU 記憶體
m.srcDevice = dpSrcFrame;                                 // 來源位址 = NVDEC surface
m.srcPitch = nSrcPitch;                                   // 來源 pitch
m.dstMemoryType = m_bUseDeviceFrame ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST; // 目的：GPU 或主機
m.dstDevice = (CUdeviceptr)(m.dstHost = pDecodedFrame);   // 同時設 dstHost/dstDevice（兩者是 union 概念，依 MemoryType 取其一）
m.dstPitch = m_nDeviceFramePitch ? m_nDeviceFramePitch : GetWidth() * m_nBPP; // 目的 pitch：有對齊用對齊值，否則緊密排列
m.WidthInBytes = GetWidth() * m_nBPP;                     // 每列要複製的位元組數（只複製有效寬度，丟掉右側填充）
m.Height = m_nLumaHeight;                                 // 亮度平面列數
CUDA_DRVAPI_CALL(cuMemcpy2DAsync(&m, m_cuvidStream));     // 非同步 2D 複製「亮度平面」

// ── 色度平面 ──
// NVDEC 輸出的亮度高度會對齊成偶數，色度緊接在其後 → 來源偏移 = pitch × 對齊後的 surface 高
m.srcDevice = (CUdeviceptr)((uint8_t *)dpSrcFrame + m.srcPitch * ((m_nSurfaceHeight + 1) & ~1));
// (h+1)&~1：向上取偶數（奇數 +1 後清除最低位元）
m.dstDevice = (CUdeviceptr)(m.dstHost = pDecodedFrame + m.dstPitch * m_nLumaHeight); // 目的偏移：接在亮度之後
m.Height = m_nChromaHeight;                               // 色度列數
CUDA_DRVAPI_CALL(cuMemcpy2DAsync(&m, m_cuvidStream));     // 複製「第 1 個色度平面」（NV12 即 UV 交錯平面）

if (m_nNumChromaPlanes == 2)                              // 4:4:4 才有第 2 個色度平面（V）
{
    m.srcDevice = dpSrcFrame + m.srcPitch * ((m_nSurfaceHeight + 1) & ~1) * 2;  // 來源：亮度＋第 1 色度之後
    m.dstDevice = (m.dstHost = pDecodedFrame + m.dstPitch * m_nLumaHeight * 2); // 目的：亮度高度 ×2 之後
    m.Height = m_nChromaHeight;
    CUDA_DRVAPI_CALL(cuMemcpy2DAsync(&m, m_cuvidStream));
}
CUDA_DRVAPI_CALL(cuStreamSynchronize(m_cuvidStream));     // 等 stream 上全部複製完成（之後 Unmap 才安全）
CUDA_DRVAPI_CALL(cuCtxPopCurrent(NULL));
```

**輸出緩衝區版面（NV12，W×H）**

```
┌───────────────────────────┐ ← pDecodedFrame
│  Y 平面： H 列 × W bytes     │
├───────────────────────────┤ ← + dstPitch × H
│  UV 交錯： H/2 列 × W bytes   │
└───────────────────────────┘
```

### H-6 時間戳與 Unmap（L655–662）

```cpp
if ((int)m_vTimestamp.size() < m_nDecodedFrame) {
    m_vTimestamp.resize(m_vpFrame.size());                // 時間戳陣列與幀池同步擴大
}
m_vTimestamp[m_nDecodedFrame - 1] = pDispInfo->timestamp; // 記錄此幀的時間戳（來自 Decode 傳入的 nTimestamp）

NVDEC_API_CALL(cuvidUnmapVideoFrame(m_hDecoder, dpSrcFrame)); // 還回 surface 給 NVDEC 重用（務必配對 Map）
return 1;
```

> [!tip] 效能觀察
> 每一幀都有 `cuStreamSynchronize` 與一次「NVDEC surface → 使用者緩衝」的 `cuMemcpy2DAsync`。這份拷貝是為了讓使用者緩衝區的生命週期獨立於 NVDEC 內部 surface，代價是多一次 GPU 記憶體頻寬。若追求極致吞吐（例如多路 [[x86_NVIDIA_dGPU_硬體解編碼研究筆記]] 中的 AppDecPerf 測試），可改成不複製、直接把 `dpSrcFrame` 交給後續 kernel 處理後再 Unmap。

---

## I. SEI 與 AV1 SVC

### I-1 `GetSEIMessage`（.cpp L664–701）— 保存每張圖的 SEI

**呼叫時機**：解析器解析完某張圖的所有未註冊使用者 SEI 時（發生在該圖顯示之前）。本函式把 SEI **深拷貝**到 `m_SEIMessagesDisplayOrder[picIdx]`，等到 `HandlePictureDisplay` 輪到這張圖才寫檔並 `free`。

```cpp
int NvDecoder::GetSEIMessage(CUVIDSEIMESSAGEINFO *pSEIMessageInfo)
{
    uint32_t seiNumMessages = pSEIMessageInfo->sei_message_count;   // 這張圖共幾筆 SEI
    CUSEIMESSAGE *seiMessagesInfo = pSEIMessageInfo->pSEIMessage;   // 每筆的型別／大小描述
    size_t totalSEIBufferSize = 0;                                  // 所有 SEI 資料總位元組
    if ((pSEIMessageInfo->picIdx < 0) || (pSEIMessageInfo->picIdx >= MAX_FRM_CNT))
    {   printf("Invalid picture index (%d)\n", ...);  return 0;  }  // 索引超出 0~31 → 失敗（防陣列越界）
    for (uint32_t i = 0; i < seiNumMessages; i++)
        totalSEIBufferSize += seiMessagesInfo[i].sei_message_size;  // 累加總大小
    if (!m_pCurrSEIMessage) { printf("Out of Memory..."); return 0; }
    // 暫存結構不存在（建構子沒開 SEI 卻被呼叫）→ 失敗

    m_pCurrSEIMessage->pSEIData = malloc(totalSEIBufferSize);       // 配置資料緩衝區
    if (!m_pCurrSEIMessage->pSEIData) { printf(...); return 0; }
    memcpy(m_pCurrSEIMessage->pSEIData, pSEIMessageInfo->pSEIData, totalSEIBufferSize); // 複製 SEI 內容

    m_pCurrSEIMessage->pSEIMessage = (CUSEIMESSAGE *)malloc(sizeof(CUSEIMESSAGE) * seiNumMessages); // 配置描述陣列
    if (!m_pCurrSEIMessage->pSEIMessage)
    {   free(m_pCurrSEIMessage->pSEIData);  m_pCurrSEIMessage->pSEIData = NULL;  return 0;  } // 失敗要回收前一塊
    memcpy(m_pCurrSEIMessage->pSEIMessage, pSEIMessageInfo->pSEIMessage, sizeof(CUSEIMESSAGE) * seiNumMessages);
    m_pCurrSEIMessage->sei_message_count = pSEIMessageInfo->sei_message_count;
    m_SEIMessagesDisplayOrder[pSEIMessageInfo->picIdx] = *m_pCurrSEIMessage;
    // 結構「淺拷貝」進陣列（指標被轉移所有權），之後由 HandlePictureDisplay 負責 free
    return 1;
}
```

> [!warning] 潛在洩漏
> 若某張圖被解析但最後沒有被顯示（例如串流提早結束或被丟棄），其 SEI 的兩塊 `malloc` 記憶體不會被釋放。

SEI 在串流中的位置與用途見 [[NALU_Network_Abstraction_Layer_Unit]]。

### I-2 `GetOperatingPoint`（.cpp L142–162）— AV1 可擴展視訊

```cpp
int NvDecoder::GetOperatingPoint(CUVIDOPERATINGPOINTINFO *pOPInfo)
{
    if (pOPInfo->codec == cudaVideoCodec_AV1)
    {
        if (pOPInfo->av1.operating_points_cnt > 1)          // >1 才代表 SVC（可擴展）剪輯
        {
            if (m_nOperatingPoint >= pOPInfo->av1.operating_points_cnt)
                m_nOperatingPoint = 0;                      // 使用者指定的編號超出範圍 → 退回 0
            printf("AV1 SVC clip: operating point count %d  ", ...);
            printf("Selected operating point: %d, IDC 0x%x bOutputAllLayers %d\n", ...);
            return (m_nOperatingPoint | (m_bDispAllLayers << 10));
            // 回傳值編碼：bit0~9 = operating point 編號；bit10 = 是否輸出所有層；其餘 bit 必須為 0
        }
    }
    return -1;     // <0 = 失敗／不適用（非 AV1 或非 SVC，解析器採預設行為）
}
```

使用者透過 `SetOperatingPoint(opPoint, bDispAllLayers)`（.h L232）在 `Decode()` 之前設定。

---

## J. 影格取出：`GetFrame` / `GetLockedFrame` / `UnlockFrame`

### J-1 `GetFrame`（.cpp L800–812）— 借用，下次 Decode 前有效

```cpp
uint8_t* NvDecoder::GetFrame(int64_t* pTimestamp)
{
    if (m_nDecodedFrame > 0)                                  // 還有未取的幀
    {
        std::lock_guard<std::mutex> lock(m_mtxVPFrame);       // 上鎖保護幀池
        m_nDecodedFrame--;                                    // 剩餘可取幀數 −1
        if (pTimestamp)
            *pTimestamp = m_vTimestamp[m_nDecodedFrameReturned];   // 同步輸出時間戳（呼叫端可傳 nullptr 忽略）
        return m_vpFrame[m_nDecodedFrameReturned++];          // 回傳池內第 k 塊，並把已取索引 +1
    }
    return NULL;                                              // 沒有幀可取
}
```

**標準取幀迴圈**

```cpp
int nFrameReturned = dec.Decode(pPacket, nPacketSize);   // 餵一包位元流
for (int i = 0; i < nFrameReturned; i++) {
    uint8_t *pFrame = dec.GetFrame();                    // 依序取出（顯示順序）
    // 使用 pFrame：若 bUseDeviceFrame=true 這是 GPU 指標，不可直接用 CPU 讀取
}
```

### J-2 `GetLockedFrame`（.cpp L814–834）— 取走所有權

```cpp
uint8_t* NvDecoder::GetLockedFrame(int64_t* pTimestamp)
{
    uint8_t *pFrame;
    uint64_t timestamp;                                       // 註：型別是 uint64_t，與 int64_t 混用（輸出前會轉型）
    if (m_nDecodedFrame > 0) {
        std::lock_guard<std::mutex> lock(m_mtxVPFrame);
        m_nDecodedFrame--;
        pFrame = m_vpFrame[0];                                // 永遠取「池子最前面」那一塊
        m_vpFrame.erase(m_vpFrame.begin(), m_vpFrame.begin() + 1);  // 從池中移除 → 之後 Decode 會自動補新配置
        timestamp = m_vTimestamp[0];
        m_vTimestamp.erase(m_vTimestamp.begin(), m_vTimestamp.begin() + 1); // 時間戳同步移除
        if (pTimestamp) *pTimestamp = timestamp;
        return pFrame;                                        // 所有權交給呼叫端
    }
    return NULL;
}
```

### J-3 `UnlockFrame`（.cpp L836–844）— 歸還緩衝區

```cpp
void NvDecoder::UnlockFrame(uint8_t **pFrame)
{
    std::lock_guard<std::mutex> lock(m_mtxVPFrame);
    m_vpFrame.insert(m_vpFrame.end(), &pFrame[0], &pFrame[1]);  // 把這一塊放回池尾；範圍 [0,1) 只有 1 個元素
    uint64_t timestamp[2] = {0};
    m_vTimestamp.insert(m_vTimestamp.end(), &timestamp[0], &timestamp[1]); // 補一筆假時間戳，維持兩個 vector 等長
}
```

| 項目 | `GetFrame` | `GetLockedFrame` + `UnlockFrame` |
|---|---|---|
| 緩衝區所有權 | 解碼器擁有 | 取走後呼叫端擁有 |
| 有效期間 | 到下一次 `Decode()` | 直到呼叫 `UnlockFrame` |
| 是否額外配置 | 否 | 池子少一塊，下次 `Decode` 會 `cuMemAlloc` 新的 |
| 適用情境 | 單執行緒、立即處理 | 多執行緒／丟給推論或編碼佇列非同步處理（可搭配 [[ringbuffer]]、[[memory_pool]]） |

> [!note] 介面小瑕疵
> `UnlockFrame(uint8_t **pFrame)` 標頭註解寫「array of frames / nFrame」，但實作只處理 `pFrame[0]` 一塊，一次只能歸還一個。

---

## K. 查詢介面與統計（.h L106–245）

### K-1 尺寸與格式 getter

| 函式 | 回傳 | 說明 |
|---|---|---|
| `GetContext()` | `CUcontext` | 目前使用的 CUDA context |
| `GetWidth()` | `int` | 輸出寬；NV12/P016 會補成**偶數**：`(m_nWidth + 1) & ~1`（因 UV 交錯，寬需成對） |
| `GetDecodeWidth()` | `int` | 實際解碼寬（不補偶數） |
| `GetHeight()` | `int` | 亮度高 `m_nLumaHeight` |
| `GetChromaHeight()` | `int` | 色度高 `m_nChromaHeight` |
| `GetNumChromaPlanes()` | `int` | 色度平面數（1 或 2） |
| `GetFrameSize()` | `int` | `GetWidth() × (亮度高 + 色度高 × 色度平面數) × BPP` |
| `GetLumaPlaneSize()` | `int` | `GetWidth() × 亮度高 × BPP` |
| `GetChromaPlaneSize()` | `int` | `GetWidth() × (色度高 × 色度平面數) × BPP` |
| `GetDeviceFramePitch()` | `int` | 若用 pitched 配置則回傳驅動給的 pitch，否則 `寬 × BPP` |
| `GetBitDepth()` | `int` | `m_nBitDepthMinus8 + 8` |
| `GetBPP()` | `int` | 每樣本位元組數（8bit=1、>8bit=2） |
| `GetOutputFormat()` | `cudaVideoSurfaceFormat` | NV12 / P016 / YUV444 / YUV444_16Bit |
| `GetVideoFormatInfo()` | `CUVIDEOFORMAT` | 整份串流資訊（複製回傳） |
| `GetCodecString(eCodec)` | `const char*` | 編碼名稱字串 |
| `GetVideoInfo()` | `std::string` | `HandleVideoSequence` 整理好的文字報表 |

多數 getter 前面的 `assert(m_nWidth)` 表示：**必須在第一次 `HandleVideoSequence` 之後（至少已經 `Decode` 過一包）才能呼叫**，否則在 Debug 版會直接中止。

**計算範例**（1080p NV12，8bit）：`GetWidth()=1920`、`GetHeight()=1080`、`GetChromaHeight()=540`、`GetFrameSize()=1920×(1080+540×1)×1=3110400` bytes。

### K-2 計時與 session 統計

```cpp
void   startTimer() { m_stDecode_time.Start(); }          // 啟動 StopWatch（來自 NvCodecUtils.h）
double stopTimer()  { return m_stDecode_time.Stop(); }    // 停止並回傳經過秒數

void setDecoderSessionID(int sessionID) { decoderSessionID = sessionID; } // 設定本物件所屬 session（常用執行緒編號）
int  getDecoderSessionID() { return decoderSessionID; }

static void addDecoderSessionOverHead(int sessionID, int64_t duration) { sessionOverHead[sessionID] += duration; }
static int64_t getDecoderSessionOverHead(int sessionID) { return sessionOverHead[sessionID]; }
// 靜態 map：累計「初始化 + 反初始化」耗時；供多執行緒 benchmark（如 AppDecPerf）扣除 session 建立成本
```

> [!warning] 執行緒安全
> `sessionOverHead` 是 `std::map` 且 `operator[]` 對不存在的 key 會**插入**，多個執行緒同時存取沒有鎖。原始碼預先放了 key 0、1 才避免插入，但超過 2 個 session 時理論上有資料競爭。

---

## L. 成員變數速查（.h L309–360）

| 分類 | 成員 | 用途 |
|---|---|---|
| CUDA 資源 | `m_cuContext`、`m_ctxLock`、`m_cuvidStream` | context、context 鎖、專屬 stream（見 [[cudaStream_t]]） |
| CUVID 物件 | `m_hParser`、`m_hDecoder` | 解析器、解碼器 handle（opaque handle 風格） |
| 輸出尺寸 | `m_nWidth`、`m_nLumaHeight`、`m_nChromaHeight`、`m_nNumChromaPlanes` | 使用者看到的輸出幀大小 |
| Surface 尺寸 | `m_nSurfaceWidth`、`m_nSurfaceHeight` | NVDEC 內部輸出 surface 的大小（算色度偏移用） |
| 格式 | `m_eCodec`、`m_eChromaFormat`、`m_eOutputFormat`、`m_nBitDepthMinus8`、`m_nBPP` | 編碼、色度、輸出格式、位元深度 |
| 串流資訊 | `m_videoFormat`、`m_displayRect`、`m_videoInfo` | 目前序列格式、顯示區、文字報表 |
| 幀池 | `m_vpFrame`、`m_vTimestamp`、`m_mtxVPFrame` | 影格緩衝區、對應時間戳、保護它們的互斥鎖 |
| 計數 | `m_nDecodedFrame`、`m_nDecodedFrameReturned`、`m_nFrameAlloc` | 本次可取幀數、已取數、累計配置次數 |
| 解碼序號 | `m_nDecodePicCnt`、`m_nPicNumInDecodeOrder[32]` | 錯誤訊息用的解碼順序編號 |
| 輸出模式 | `m_bUseDeviceFrame`、`m_bDeviceFramePitched`、`m_nDeviceFramePitch` | GPU/主機輸出、是否 pitch 對齊 |
| 後處理 | `m_cropRect`、`m_resizeDim`、`m_bReconfigExternal`、`m_bReconfigExtPPChange`、`m_nMaxWidth/Height` | 裁切、縮放、重設旗標、解碼器預留上限 |
| SEI | `m_bExtractSEIMessage`、`m_pCurrSEIMessage`、`m_SEIMessagesDisplayOrder[32]`、`m_fpSEI` | SEI 暫存、依顯示索引保存、輸出檔 |
| AV1 | `m_nOperatingPoint`、`m_bDispAllLayers` | operating point 選擇 |
| 延遲 | `m_bForce_zero_latency` | 強制解碼後立即顯示 |

---

## M. 最小使用範例

```cpp
#include "NvDecoder/NvDecoder.h"

// 1) 先建立 CUDA context（建構子內 cuStreamCreate 需要有當前 context）
CUdevice cuDevice = 0;
cuInit(0);
cuDeviceGet(&cuDevice, 0);
CUcontext cuContext = NULL;
cuCtxCreate(&cuContext, 0, cuDevice);           // 建立並綁定到目前執行緒

// 2) 建立解碼器：輸出放 GPU 記憶體、H.264、低延遲
NvDecoder dec(cuContext, /*bUseDeviceFrame=*/true, cudaVideoCodec_H264, /*bLowLatency=*/true);

// 3) 餵資料（pkt 由 demuxer 提供，Annex-B 格式）
int n = dec.Decode(pkt.data, pkt.size, 0, pkt.pts);
for (int i = 0; i < n; i++) {
    int64_t ts;
    uint8_t *frame = dec.GetFrame(&ts);          // GPU 上的 NV12，大小 dec.GetFrameSize()
    // 例：丟給 CUDA kernel 轉 RGB 或做推論
}

// 4) 串流結束：沖出殘留幀
n = dec.Decode(NULL, 0);
for (int i = 0; i < n; i++) dec.GetFrame();
```

---

## N. 已發現的問題與改進清單

| # | 位置 | 問題 | 影響 | 建議 |
|---|---|---|---|---|
| 1 | .cpp L73 | `aCodecName[eCodec]` 應為 `[i]` | FourCC 類型越界讀取 | 改 `aCodecName[i].name` |
| 2 | .cpp L243 | `|| cudaVideoChromaFormat_Monochrome` 非比較式（恆 false） | 單色影片未走預期分支（結果碰巧是 NV12） | 補 `m_eChromaFormat ==` |
| 3 | .cpp L555 | `|| cudaVideoCodec_H264_SVC || ...` 恆為 true | 非 H.264/HEVC（如 AV1）也會進入 switch | 每項補 `m_eCodec ==` |
| 4 | .cpp L500 | `delete pFrame` 對應 `new uint8_t[]` | 未定義行為（應 `delete[]`） | 改 `delete[] pFrame` |
| 5 | .cpp L715／739 | `cuStreamCreate` 無對應 `cuStreamDestroy` | 每個物件洩漏一個 stream | 解構子補銷毀 |
| 6 | .cpp L199、213… | `NVDEC_THROW_ERROR` 後的 `return` 為死碼 | 無（僅冗餘） | 可移除 |
| 7 | .cpp L505 | `setReconfigParams` 無上鎖 | 與取幀執行緒同時操作幀池會競爭 | 加 `lock_guard` |
| 8 | .cpp L664–701 | 被丟棄圖的 SEI 不會 `free` | 小量洩漏 | 解構子掃描陣列釋放 |
| 9 | .h L244 | 靜態 `sessionOverHead` 無鎖 | 多執行緒 >2 session 競爭 | 加互斥鎖或 atomic |
| 10 | .cpp L721 | SEI 檔名寫死 `sei_message.txt` | 多路同時抽取會互相覆蓋 | 檔名帶 session ID |

---

## 關聯筆記

- 硬體架構：[[NVIDIA硬體解編碼器架構]]
- dGPU 解碼實測：[[x86_NVIDIA_dGPU_硬體解編碼研究筆記]]
- Jetson 對應實作：[[NvVideoDecoder]]
- FFmpeg 搭配：[[ffmpeg_nvidia硬體解碼器系列]]、[[AVPacket]]
- 位元流格式：[[Annex_B]]、[[NALU_Network_Abstraction_Layer_Unit]]、[[Slice_level_decoding]]
- 影像格式：[[NV12_YV12_YUV的主要格式]]、[[影像取樣格式(YUV_RGB)詳解]]
- 同步與容器：[[std__mutex]]、[[std__lock_guard]]、[[std__vector]]
