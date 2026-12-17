---
categorization: streaming_media/codec
tags: [jetson, mmapi, nvdec, nvenc, h264, h265, hevc, cbr, bitrate, v4l2, dmabuf]
aliases: [NvVideoDecoder 參數, NvVideoEncoder 參數, Jetson 編解碼參數, MMAPI 編解碼]
---

# Jetson MMAPI 編解碼參數（解碼器與編碼器）

本筆記整理 Jetson Multimedia API（MMAPI）的 `NvVideoDecoder` 與 `NvVideoEncoder` 常用參數，以及 x86 NVDEC 的對應設定。參數名稱以 MMAPI 標頭為準（`/usr/src/jetson_multimedia_api/include/NvVideoDecoder.h`、`NvVideoEncoder.h`），實際使用情況以個人專案為例說明。

相關筆記：[[GOP_pattern]]、[[EGLImage]]、[[DRM_PRIME]]、[[Bitrate_Control_RBR_CBR_VBR]]。

---

## 1. 核心架構概述

MMAPI 的編解碼器都是 V4L2 M2M 模型：

- **output plane**：送入位元流（解碼）或原始影格（編碼）。
- **capture plane**：取回解碼後的影格（解碼）或編碼後的位元流（編碼）。
- 緩衝可用 `V4L2_MEMORY_MMAP`（CPU 可讀寫）或 `V4L2_MEMORY_DMABUF`（零複製，可交給 CUDA、EGL 使用）。

設定順序很重要：必須先設定格式（`setCapturePlaneFormat`、`setOutputPlaneFormat`），之後才能設定位元率、profile 等參數，最後才建立緩衝（`setupPlane`）並啟動串流。

---

## 2. 解碼器（`NvVideoDecoder`）

### 2.1 格式與緩衝

| 參數 | 用途 | 注意事項 |
|---|---|---|
| `setOutputPlaneFormat(pixfmt, sizeimage)` | 輸入位元流格式與每塊緩衝大小 | H.264 通常設 4 MB 左右，避免單一 access unit 超過緩衝 |
| `setCapturePlaneFormat(pixfmt, w, h)` | 輸出影格格式與尺寸 | 解析度變更事件（`RESOLUTION_CHANGE`）時要重新設定 |
| `getMinimumCapturePlaneBuffers(num)` | 驅動要求的最少 capture 緩衝數 | 作為 DMABUF 池大小的下限 |

### 2.2 效能與跳幀

| 參數 | 用途 | 注意事項 |
|---|---|---|
| `setMaxPerfMode(flag)` | 最高效能模式（提高時脈） | 耗電增加；用於需要最低延遲的情境 |
| `setSkipFrames(type)` | 跳過不需要的影格 | 只解碼需要的幀，例如只看 I 幀 |
| `setFrameInputMode`、`setSliceMode` | 位元流輸入方式（整幀或切片） | 依來源封包方式選擇 |

### 2.3 使用上的陷阱

- 解碼器的 ioctl 應由同一把 mutex 保護；多執行緒同時呼叫容易死鎖。
- 建立 decoder 時使用 `O_NONBLOCK`。阻塞模式的 `dqBuffer` 在 capture 執行緒與主執行緒之間容易死鎖。
- 事件用非阻塞輪詢（`dqEvent(ev, 0)`），且不與 `qBuffer` 併行。
- capture 的 DMABUF 是 block-linear 格式，要用 `NvBufSurfTransform`（VIC）轉成 pitch-linear 才能給 CUDA 使用。

---

## 3. 編碼器（`NvVideoEncoder`）

### 3.1 格式與緩衝

| 參數 | 用途 | 注意事項 |
|---|---|---|
| `setCapturePlaneFormat(pixfmt, w, h, sizeimage)` | 輸出位元流格式與緩衝大小 | H.264 用 `V4L2_PIX_FMT_H264`，H.265 用 `V4L2_PIX_FMT_H265` |
| `setOutputPlaneFormat(pixfmt, w, h)` | 輸入影格格式與尺寸 | NV12 使用 `V4L2_PIX_FMT_NV12M`（多平面） |

### 3.2 碼率控制

| 參數 | 用途 | 注意事項 |
|---|---|---|
| `setBitrate(bps)` | 目標位元率 | 以 bps 為單位，例如 5 Mbps 為 5000000 |
| `setRateControlMode(mode)` | 碼率控制模式 | `V4L2_MPEG_VIDEO_BITRATE_MODE_CBR`（固定）或 `VBR` |
| `setPeakBitrate(bps)` | 峰值位元率 | 只在 VBR 有意義 |
| `setVirtualBufferSize(size)` | 虛擬緩衝大小 | CBR 的平滑程度，影響碼率波動 |
| `setQpRange`、`setInitQP`、`setConstantQp` | QP 範圍、初始 QP、固定 QP | 固定 QP（CQP）時畫質一致，檔案大小不固定，適合比較畫質 |

CBR 下檔案大小 ≈ 位元率 × 時長，與編碼格式關係很小。要比較 H.264 與 H.265 的效率，應比較 PSNR／SSIM（同位元率）或在相同畫質下比較檔案大小。

### 3.3 幀率與 GOP

| 參數 | 用途 | 注意事項 |
|---|---|---|
| `setFrameRate(num, den)` | 幀率（分子／分母） | 30 fps 為 `(30, 1)`；29.97 fps 為 `(30000, 1001)` |
| `setIFrameInterval(n)` | I 幀間隔 | 每 n 幀一個 I 幀；控制隨機存取點與碼率波動，參見 [[GOP_pattern]] |
| `setIDRInterval(n)` | IDR 間隔 | 與 I 幀分開設定；IDR 會清空參考幀 |
| `setNumBFrames(n)` | B 幀數 | 0 為低延遲；增加 B 幀可提高壓縮率，但增加延遲與解碼端負擔 |
| `setNumReferenceFrames(n)` | 參考幀數 | 影響壓縮率與解碼端的 DPB 需求 |

### 3.4 Profile、Level 與熵編碼

| 參數 | 用途 | 注意事項 |
|---|---|---|
| `setProfile(profile)` | 編碼設定檔 | H.264 用 `V4L2_MPEG_VIDEO_H264_PROFILE_HIGH`；H.265 用 `V4L2_MPEG_VIDEO_H265_PROFILE_MAIN` |
| `setLevel(level)` | H.264／H.265 level | 未設定時由驅動決定，可能影響播放器相容性 |
| `setCABAC(enabled)` | H.264 熵編碼（CABAC／CAVLC） | CABAC 壓縮率較高 |
| `setInsertSpsPpsAtIdrEnabled(enabled)` | 每個 IDR 前寫入 SPS／PPS | 開啟後，中途接入的播放器也能解碼 |

### 3.5 色彩與 VUI

| 參數 | 用途 | 注意事項 |
|---|---|---|
| `setInsertVuiEnabled(enabled)` | 寫入 VUI（視訊可用性資訊） | 配合色彩參數使用 |
| `setSampleAspectRatioWidth/Height` | 像素寬高比 | 通常為 1:1 |
| `setExtendedColorFormat(enabled)` | 擴充色彩格式 | 色彩資訊要與來源一致，否則播放時顏色會偏差 |

來源為 BT.709 有限範圍時，應明確寫入色彩資訊，否則播放器可能用錯色彩矩陣。

### 3.6 效能與硬體預設

| 參數 | 用途 | 注意事項 |
|---|---|---|
| `setHWPresetType(type)` | 硬體預設（速度與品質的取捨） | 影響編碼速度與畫質 |
| `setMaxPerfMode(flag)` | 最高效能模式 | 耗電增加 |
| `setSliceIntrarefresh(interval)` | 逐行刷新 | 抗封包遺失，但增加碼率 |
| `setSliceLength(type, length)` | 切片長度 | 影響抗錯誤與延遲 |

### 3.7 未設定參數的風險

未設定的參數會使用驅動預設值，預設值可能隨 JetPack 版本改變。要讓不同機器的結果可比，應把參數全部明確設定，並把設定值寫入記錄。

### 3.8 個人專案實機驗證（2026-12-16）

以錄影器實際寫入的參數為準（AGX 為 JetPack R36，ONX 為 R36）。來源為 1080p H.264 樣本，以 ffmpeg `-re -stream_loop -1` 轉成 UDP 串流餵入，300 幀處理、303 幀錄出，無丟幀。

| 項目 | 設定 | AGX 結果 | ONX 結果 |
|---|---|---|---|
| Profile | High | High | High |
| Level | 4.1 | 41 | 41 |
| B 幀 | 0 | 0 | 0 |
| 色彩矩陣（`setOutputPlaneFormat` 色彩空間） | REC709 | bt709 | **bt470bg（BT.601）** |
| 色彩範圍 | 有限範圍 | tv | tv |
| VUI 插入（`setInsertVuiEnabled(false)`） | 關閉 | 仍含 VUI 與 BT.709，**無效** | 未測 |

觀察：
- mp4 檔直接作為輸入時，解碼輸出為 0 幀（舊版程式同樣），需改用即時串流。
- 關閉 VUI 插入的設定無效，因此專案不開放此設定，固定寫入。原因見下方「VUI 插入開關實驗」。
- ONX 的色彩矩陣寫成 BT.601，原因未確認（懷疑 VIC 縮放或驅動），與 NX 的既有問題相符。

#### VUI 插入開關實驗（AGX，2026-12-16）

以四種組合各錄 150 幀，檢查 SPS 中的 `vui_parameters_present_flag` 與色彩欄位（ffmpeg `trace_headers`）：

| 組合 | VUI 插入 | 色彩空間參數（`setOutputPlaneFormat`） | VUI 存在 | 色彩描述 | 結果色彩 |
|---|---|---|---|---|---|
| A | 開 | REC709 | 是 | 是 | bt709 |
| B | 關 | REC709 | **是** | 是 | bt709 |
| C | 開 | 不指定 | 是 | 是 | smpte170m（BT.601） |
| D | 關 | 不指定 | **是** | 是 | smpte170m（BT.601） |

結論：
- 色彩欄位由「色彩空間參數」決定：指定 REC709 得 bt709；不指定則為 smpte170m。
- 補充實驗（AGX，2026-12-16）：**完全不呼叫 `setInsertVuiEnabled`** 時，輸出沒有 VUI；呼叫並傳 `true` 或 `false` 都會有 VUI。因此關鍵不是參數值，而是「呼叫了這個控制」本身會寫入 VUI。
- 範例程式（`01_video_encode`）不加 `--insert-vui` 時也沒有 VUI，與上述一致。
- 早先「驅動忽略 false」的推測已修正。

### 3.9 其餘函式（專案未使用）

以下函式存在於 `NvVideoEncoder.h`（AGX 與 ONX 相同，共 40 個 set／get），但本節前面未列出，專案也未設定：`setTemporalTradeoff`、`setSliceLevelEncode`、`setPocType`、`setFramesToEncode`、`setAlliFramesEncode`、`setLossless`、`setDisableAMP`、`setChromaFactorIDC`、`setInsertAudEnabled`、`setEncoderCommand`、`setROIParams`、`setPPEInitParams`、`getMetadata`、`getMotionVectors`。

---

## 4. x86 NVDEC 對照（Video Codec SDK）

x86 的解碼使用 `CUVIDDECODECREATEINFO` 與 `CUVIDPARSERPARAMS`，與 MMAPI 的 `NvVideoDecoder` 不同。

| 參數 | 用途 | 注意事項 |
|---|---|---|
| `CodecType` | 編碼格式 | H.264 為 `cudaVideoCodec_H264` |
| `ChromaFormat` | 色度格式 | 由 SPS 決定（4:2:0） |
| `OutputFormat` | 輸出像素格式 | NV12；位元深度 > 8 時為 P016 |
| `DeinterlaceMode` | 去交錯 | 逐行幀用 `cudaVideoDeinterlaceMode_Weave` |
| `ulNumDecodeSurfaces` | 解碼表面數（DPB） | 由 SPS 決定，另加緩衝 |
| `ulMaxDisplayDelay`（parser） | 顯示延遲（幀數） | 0 為解出即輸出，低延遲 |

注意：NVDEC 的 device 指標只在回呼內有效，回呼結束後會 `cuvidUnmapVideoFrame`。要在回呼外使用，必須先複製。

x86 NVENC 使用 `NV_ENC_*` 參數，與 MMAPI 不同，需另外整理。

---

## 5. 與 DMABUF 零複製的關係

- 解碼輸出與編碼輸入都可以用 DMABUF，避免 CPU 複製。
- 解碼 capture 的 DMABUF 格式（block-linear）與編碼需要的 pitch-linear 不同，中間通常要用 VIC 做一次轉換。
- EGLImage 與 CUDA 的映射流程參見 [[EGLImage]]；DRM 格式參見 [[DRM_PRIME]]。

---

## 6. 待釐清與後續研究方向

- 多路編碼時，硬體編碼器的同時路數上限與 buffer 配置方式（NvBufSurface 與 CUDA 的對接）需要實測。
- H.265 與 H.264 在同位元率下的 PSNR／SSIM 差異，需要以同一參考影片實測。
- ONX（R36）錄出的色彩矩陣為 BT.601，儘管程式指定 REC709。原因（VIC 縮放或驅動）未確認。
- 不呼叫 `setInsertVuiEnabled` 即可沒有 VUI（見 3.8 補充實驗）；呼叫後無法用 false 關閉。
- 固定 QP 與 CBR 的檔案大小、畫質差異尚未驗證。
- Level 僅驗證 4.1；其他 level 的 V4L2 enum 名稱在標頭中未完整列出，待確認。
- `setQpRange`、`setIDRInterval`、`setHWPresetType` 等未用參數，尚未實機測試。
- x86 NVENC 參數（`NV_ENC_*`）的整理，待有 RTX 5060 環境後補充。
