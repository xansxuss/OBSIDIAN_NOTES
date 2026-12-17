---
title: cuviddec.h 標頭檔解析（NVDECODE API 解碼器層）
source: NVIDIA Video Codec SDK - Interface/cuviddec.h
author: NVIDIA Corporation
published:
created: 2026-10-22
description: 依功能分類逐項解析 NVDECODE 的 cuviddec.h：列舉、能力查詢、解碼器建立、各編碼格式圖像參數、解碼與取畫面、重新設定與 Context 鎖。
categorization: processor_architecture/GPU/nvidia/codec
tags:
  - NVIDIA
  - NVDEC
  - cuvid
  - cuviddec
  - hardware-decode
  - video-codec-sdk
  - CUDA
  - C-API
  - H264
  - HEVC
  - AV1
---

# cuviddec.h 標頭檔解析（NVDECODE API 解碼器層）

> 檔案：`cuviddec.h`（Copyright 2010-2022 NVIDIA，MIT 授權）、共 1188 行。
> 定位：NVDECODE API 的**最底層解碼器介面**。只負責「把已經解析好的圖像參數 + 位元流餵給 NVDEC 硬體，再把解碼結果映射成 CUDA 裝置指標」，**不負責**解析位元流。
> 位元流解析（SPS/PPS/Slice header → 填好 `CUVIDPICPARAMS`）由 [[nvcuvid_h標頭檔解析]] 內的 Parser 負責，Parser 透過回呼（callback）呼叫本檔的 `cuvidDecodePicture`。
> 實務封裝可參考 [[NvDecoder類別解析]] 與 [[NvCodecUtils]]；整體硬體架構見 [[NVIDIA硬體解編碼器架構]]、[[x86_NVIDIA_dGPU_硬體解編碼研究筆記]]。

---

## 1. 整體架構與分類總覽

### 1.1 檔案內容依功能分類

| 分類 | 內容 | 原始行號 |
|---|---|---|
| A. 前置與平台巨集 | include guard、`cuda.h`、64 位元指標巨集、`extern "C"` | 34–49 |
| B. 不透明控制代碼 | `CUvideodecoder`、`CUvideoctxlock` | 51–52 |
| C. 列舉型別 | 編碼格式、輸出格式、去交錯、色度格式、建立旗標、解碼狀態 | 54–146 |
| D. 解碼器能力與建立參數 | `CUVIDDECODECAPS`、`CUVIDDECODECREATEINFO` | 148–227 |
| E. 各編碼格式圖像參數 | H264(DPB/MVC/SVC)、MPEG2、MPEG4、VC1、JPEG、HEVC、VP8、VP9、AV1 | 229–899 |
| F. 解碼輸入總結構 | `CUVIDPICPARAMS`（含 `CodecSpecific` union） | 901–937 |
| G. 後處理與狀態結構 | `CUVIDPROCPARAMS`、`CUVIDGETDECODESTATUS`、`CUVIDRECONFIGUREDECODERINFO` | 939–1010 |
| H. 解碼器函式 | GetDecoderCaps / Create / Destroy / DecodePicture / GetDecodeStatus / Reconfigure | 1012–1088 |
| I. 取畫面函式 | MapVideoFrame / UnmapVideoFrame（32/64 位元版本） | 1090–1127 |
| J. Context 鎖 | cuvidCtxLockCreate / Destroy / Lock / Unlock、`CCtxAutoLock` | 1129–1185 |

### 1.2 標準呼叫流程（檔案 1012–1034 行註解整理）

```mermaid
sequenceDiagram
    participant App as 應用程式
    participant Parser as nvcuvid Parser
    participant Dec as cuviddec / NVDEC
    App->>Dec: cuvidGetDecoderCaps（確認硬體支援）
    App->>Dec: cuvidCreateDecoder
    loop 每一張圖像 N
        Parser->>Dec: cuvidDecodePicture(N)
        App->>Dec: cuvidMapVideoFrame(N-4)
        App->>App: 在 CUDA 內處理該畫面
        App->>Dec: cuvidUnmapVideoFrame(N-4)
    end
    App->>Dec: cuvidDestroyDecoder
```

重點（原檔註解）：
- 為了降低延遲，**解碼佇列中任何時刻至少要有 2 張圖像**，才能讓所有解碼引擎保持忙碌。
- 同時被映射（mapped）的畫面數有上限，即 `ulNumOutputSurfaces`。
- `cuvidDecodePicture` 在待解碼圖像太多時**可能阻塞**呼叫執行緒。
- 若 CUDA context 是從 D3D 裝置建立，該 D3D 裝置必須帶 `D3DCREATE_MULTITHREADED` 旗標。
- 流程中的 `N-4`、`N-3` 表示：「解碼第 N 張，同時取出幾張之前已解完的畫面」，把解碼與後處理流水線化，避免一解完就立刻等待。

---

## 2. A. 前置與平台巨集（34–49 行）

```c
#if !defined(__CUDA_VIDEO_H__)      // 34：include guard，避免重複引入
#define __CUDA_VIDEO_H__            // 35

#ifndef __cuda_cuda_h__             // 37：若尚未引入 CUDA Driver API
#include <cuda.h>                   // 38：取得 CUresult、CUcontext、CUdeviceptr、CUstream 等型別
#endif
```

```c
#if defined(_WIN64) || defined(__LP64__) || defined(__x86_64) || defined(AMD64) || defined(_M_AMD64)   // 41：判斷是否為 64 位元平台
#if (CUDA_VERSION >= 3020) && (!defined(CUDA_FORCE_API_VERSION) || (CUDA_FORCE_API_VERSION >= 3020))   // 42：CUDA 3.2 之後裝置指標為 64 位元
#define __CUVID_DEVPTR64            // 43：開啟「64 位元裝置指標模式」
#endif
#endif
```
- `__CUVID_DEVPTR64` 會影響第 10 章「取畫面函式」中 `cuvidMapVideoFrame` 實際指向哪一個版本（見第 10 章）。

```c
#if defined(__cplusplus)
extern "C" {                        // 48：C++ 引入時，以 C 連結（避免名稱修飾 name mangling）
#endif
```
- 對應的結尾在 1174–1175 行的 `}`。因為 `libnvcuvid` 是 C 介面的動態庫，C++ 必須用 `extern "C"` 才找得到符號。

---

## 3. B. 不透明控制代碼（51–52 行）

```c
typedef void *CUvideodecoder;                          // 51：解碼器物件的控制代碼，內部結構完全隱藏
typedef struct _CUcontextlock_st *CUvideoctxlock;      // 52：Context 鎖控制代碼，指向「只宣告未定義」的結構
```
- 這是典型的 [[C++_Opaque_Handle_不透明控制程式碼）]] 手法：使用者只能持有、傳遞，無法存取內部成員，使 ABI 穩定。
- `CUvideodecoder` 用 `void*`，`CUvideoctxlock` 用「不完整型別指標」，後者在編譯期型別檢查更嚴格（不會被誤傳成別的指標）。

---

## 4. C. 列舉型別（54–146 行）

### 4.1 `cudaVideoCodec`：編碼格式（59–79 行）

| 列舉 | 值 | 說明 |
|---|---|---|
| `cudaVideoCodec_MPEG1` | 0 | MPEG-1 |
| `cudaVideoCodec_MPEG2` | 1 | MPEG-2 |
| `cudaVideoCodec_MPEG4` | 2 | MPEG-4 |
| `cudaVideoCodec_VC1` | 3 | VC-1 |
| `cudaVideoCodec_H264` | 4 | H.264/AVC |
| `cudaVideoCodec_JPEG` | 5 | JPEG（Motion JPEG） |
| `cudaVideoCodec_H264_SVC` | 6 | H.264 可擴展視訊編碼 |
| `cudaVideoCodec_H264_MVC` | 7 | H.264 多視角視訊編碼 |
| `cudaVideoCodec_HEVC` | 8 | H.265/HEVC |
| `cudaVideoCodec_VP8` | 9 | VP8 |
| `cudaVideoCodec_VP9` | 10 | VP9 |
| `cudaVideoCodec_AV1` | 11 | AV1 |
| `cudaVideoCodec_NumCodecs` | 12 | 壓縮格式的數量（哨兵值，用於迴圈上限，非真實格式） |

後面是「未壓縮 YUV」格式，以 **FourCC**（四個字元組成的 32 位元整數）表示，用於 `CUVIDPROCPARAMS` 的原始 YUV 擴充：

```c
cudaVideoCodec_YUV420 = (('I'<<24)|('Y'<<16)|('U'<<8)|('V'))   // 'IYUV'：Y,U,V 三個平面（4:2:0）
cudaVideoCodec_YV12   = (('Y'<<24)|('V'<<16)|('1'<<8)|('2'))   // 'YV12'：Y,V,U 三個平面（4:2:0，U/V 順序與 IYUV 相反）
cudaVideoCodec_NV12   = (('N'<<24)|('V'<<16)|('1'<<8)|('2'))   // 'NV12'：Y 平面 + 交錯 UV 平面（4:2:0）
cudaVideoCodec_YUYV   = (('Y'<<24)|('U'<<16)|('Y'<<8)|('V'))   // 'YUYV'/YUY2：打包 4:2:2
cudaVideoCodec_UYVY   = (('U'<<24)|('Y'<<16)|('V'<<8)|('Y'))   // 'UYVY'：打包 4:2:2
```
- 邏輯：把 4 個 ASCII 字元左移 24/16/8/0 位元再 OR，得到唯一整數，數值遠大於 `NumCodecs`，不會與前面的編碼格式衝突。
- 相關格式觀念見 [[NV12_YV12_YUV的主要格式]]、[[影像取樣格式(YUV_RGB)詳解]]。

### 4.2 `cudaVideoSurfaceFormat`：解碼輸出格式（86–93 行）

| 列舉 | 值 | 說明 |
|---|---|---|
| `cudaVideoSurfaceFormat_NV12` | 0 | 半平面 YUV 4:2:0，先 Y 平面，後交錯 UV 平面（8 位元，最常用） |
| `cudaVideoSurfaceFormat_P016` | 1 | 16 位元半平面 YUV；可承載 10 位元（低 6 位元為 0）或 12 位元（低 4 位元為 0）資料 |
| `cudaVideoSurfaceFormat_YUV444` | 2 | 全平面 YUV 4:4:4（Y、U、V 三平面） |
| `cudaVideoSurfaceFormat_YUV444_16Bit` | 3 | 16 位元全平面 4:4:4，同樣可承載 10/12 位元 |

- 10/12 位元資料放在 16 位元的**高位元**，低位元補 0，所以取出實際值需右移（10 位元右移 6、12 位元右移 4）。
- 此列舉的值會用在 `CUVIDDECODECAPS::nOutputFormatMask` 的「位元位置」。

### 4.3 `cudaVideoDeinterlaceMode`：去交錯模式（102–106 行）

| 列舉 | 說明 |
|---|---|
| `Weave = 0` | 兩個場（field）交織合併，等於**不去交錯**；漸進式（progressive）內容請用此項 |
| `Bob` | 只保留一個場（丟棄另一場），由單場補成整張 |
| `Adaptive` | 自適應去交錯，**需要比其他模式更多的顯示記憶體** |

### 4.4 `cudaVideoChromaFormat`：色度取樣格式（113–118 行）

`Monochrome = 0`（黑白）、`420`（4:2:0）、`422`（4:2:2）、`444`（4:4:4）。

### 4.5 `cudaVideoCreateFlags`：解碼路徑選擇（125–130 行）

| 列舉 | 值 | 說明 |
|---|---|---|
| `cudaVideoCreate_Default` | 0x00 | 預設：使用專用視訊引擎（NVDEC） |
| `cudaVideoCreate_PreferCUDA` | 0x01 | 使用以 CUDA 實作的解碼器（多執行緒時需要有效的 `vidLock`） |
| `cudaVideoCreate_PreferDXVA` | 0x02 | 盡量經由 DXVA（需 D3D9 互通，僅 Windows） |
| `cudaVideoCreate_PreferCUVID` | 0x04 | 直接使用專用視訊引擎 |

- 原檔註解：`Default` 與 `PreferCUVID` 是**最佳化程度最高**的路徑，能用就用。

### 4.6 `cuvidDecodeStatus`：解碼狀態（138–146 行）

| 列舉 | 值 | 說明 |
|---|---|---|
| `Invalid` | 0 | 狀態無效 |
| `InProgress` | 1 | 解碼進行中 |
| `Success` | 2 | 解碼完成且無錯誤 |
| （3–7） | — | 保留 |
| `Error` | 8 | 解碼完成但有錯誤（錯誤未被隱藏） |
| `Error_Concealed` | 9 | 解碼完成但有錯誤，且錯誤**已被隱藏（concealment）** |

---

## 5. D. 解碼器能力與建立參數（148–227 行）

### 5.1 `CUVIDDECODECAPS`：能力查詢（152–174 行）

用於 `cuvidGetDecoderCaps`。**IN** 欄位由應用程式填，**OUT** 欄位由驅動填。

| 欄位 | 方向 | 說明 |
|---|---|---|
| `eCodecType` | IN | 要查詢的編碼格式（`cudaVideoCodec_XXX`） |
| `eChromaFormat` | IN | 色度格式 |
| `nBitDepthMinus8` | IN | 位元深度減 8（8 位元填 0、10 位元填 2） |
| `reserved1[3]` | — | 保留，須填 0 |
| `bIsSupported` | OUT | 1 = 支援，0 = 不支援 |
| `nNumNVDECs` | OUT | 能支援此組參數的 NVDEC 引擎數量 |
| `nOutputFormatMask` | OUT | 位元遮罩；第 i 位元為 1 表示支援 `cudaVideoSurfaceFormat` 值為 i 的輸出格式 |
| `nMaxWidth` / `nMaxHeight` | OUT | 支援的最大編碼寬／高（像素） |
| `nMaxMBCount` | OUT | 最大巨集區塊數；**須滿足 寬 × 高 / 256 ≤ nMaxMBCount** |
| `nMinWidth` / `nMinHeight` | OUT | 支援的最小寬／高 |
| `bIsHistogramSupported` | OUT | 是否支援 Y 分量直方圖輸出（直方圖是在縮放、裁切等後處理**之前**的原始畫面上計算） |
| `nCounterBitDepth` | OUT | 直方圖計數器位元深度 |
| `nMaxHistogramBins` | OUT | 直方圖最大 bin 數 |
| `reserved3[10]` | — | 保留，須填 0 |

- 若 IN 參數不被支援，驅動會把所有 OUT 欄位設為 0（所以判斷 `bIsSupported` 即可）。
- 判斷輸出格式是否支援：`caps.nOutputFormatMask & (1 << cudaVideoSurfaceFormat_NV12)`。

### 5.2 `CUVIDDECODECREATEINFO`：建立解碼器參數（180–227 行）

用於 `cuvidCreateDecoder`。

| 欄位 | 說明 |
|---|---|
| `ulWidth` / `ulHeight` | 編碼序列的寬／高（像素） |
| `ulNumDecodeSurfaces` | 內部解碼 surface 的最大數量（用來存放參考畫面 + 解碼中畫面；通常取自 Parser 回報的最小需求值） |
| `CodecType` | 編碼格式 |
| `ChromaFormat` | 色度格式 |
| `ulCreationFlags` | 建立旗標（`cudaVideoCreateFlags`） |
| `bitDepthMinus8` | 位元深度減 8 |
| `ulIntraDecodeOnly` | 設 1 表示影片**全為 Intra 影格**，可節省顯示記憶體；僅 H264、HEVC、VP9 有效，其他格式忽略。若串流實際含 P/B 影格卻開啟，解碼可能失敗 |
| `ulMaxWidth` / `ulMaxHeight` | 序列的最大寬／高，配合 `cuvidReconfigureDecoder` 做解析度變更時使用 |
| `Reserved1` | 保留，填 0 |
| `display_area {left, top, right, bottom}` | 要顯示的畫面區域（可做來源裁切）；成員為 `short` |
| `OutputFormat` | 輸出格式（`cudaVideoSurfaceFormat`） |
| `DeinterlaceMode` | 去交錯模式 |
| `ulTargetWidth` / `ulTargetHeight` | 後處理（縮放）後的輸出寬／高，**須為 2 的倍數** |
| `ulNumOutputSurfaces` | 可**同時被映射**的輸出 surface 最大數量 |
| `vidLock` | 非 NULL 時，作為 CUDA context 擁有權同步用的鎖；使用 `cudaVideoCreate_PreferCUDA` 時必須提供 |
| `target_rect {left, top, right, bottom}` | 輸出畫面中的目標矩形（做長寬比轉換）；若為空矩形則使用 `{0, 0, ulTargetWidth, ulTargetHeight}` |
| `enableHistogram` | 是否啟用直方圖輸出（需硬體支援） |
| `Reserved2[4]` | 保留，填 0 |

注意事項：
- 多數欄位型別為 `unsigned long`：在 Linux（LP64）是 8 位元組，在 Windows（LLP64）是 4 位元組，但各自平台上標頭一致，只要用同一份標頭編譯即可。
- `display_area` 與 `target_rect` 的成員是 `short`，**最大 32767**，超高解析度要留意溢位。
- `ulNumOutputSurfaces` 太小會限制 Map 的並行數量（超過會失敗），太大則多佔顯示記憶體。
- 建立前務必先用 `memset` 清零整個結構，避免保留欄位殘留垃圾值。

---

## 6. E. 各編碼格式的圖像參數（229–899 行）

> 這些結構幾乎都是**對應各編碼標準規格書中的語法元素（syntax element）**，欄位名稱與規格書一致。由 Parser 從 SPS/PPS/Slice header 解析後填入，**一般應用程式不需手動填寫**。以下依「用途群組」說明，而不重複解釋規格書內每個語法元素的位元流定義。

### 6.1 H.264（229–362 行）

#### `CUVIDH264DPBENTRY`：DPB（解碼圖像緩衝區）單一項目（234–242 行）

| 欄位 | 說明 |
|---|---|
| `PicIdx` | 參考畫面的 picture index（對應 `CurrPicIdx`） |
| `FrameIdx` | 短期參考為 `frame_num`；長期參考為 `LongTermFrameIdx` |
| `is_long_term` | 0 = 短期參考，1 = 長期參考 |
| `not_existing` | 非實際存在的參考畫面（此時 `PicIdx` 應設為 -1） |
| `used_for_reference` | 0 = 未使用、1 = 頂場、2 = 底場、3 = 兩場 |
| `FieldOrderCnt[2]` | 頂場與底場的場序計數（POC） |

#### `CUVIDH264MVCEXT`：多視角擴充（249–259 行）

`num_views_minus1`（視角數 − 1，範圍 0–1023）、`view_id`、`inter_view_flag`（是否用於視角間預測）、`num_inter_view_refs_l0/l1`（RefPicList0/1 中的視角間參考數）、`MVCReserved8Bits`、`InterViewRefsL0[16]` / `InterViewRefsL1[16]`（視角間預測所用視角的 view id）。

#### `CUVIDH264SVCEXT`：可擴展編碼擴充（266–300 行）

- 層級資訊：`profile_idc`、`level_idc`、`DQId`、`DQIdMax`。
- 層間濾波與預測：`disable_inter_layer_deblocking_filter_idc`、`inter_layer_slice_alpha_c0_offset_div2`、`inter_layer_slice_beta_offset_div2`、`inter_layer_deblocking_filter_control_present_flag`、`constrained_intra_resampling_flag`、`tcoeff_level_prediction_flag`、`adaptive_tcoeff_level_prediction_flag`。
- 空間可擴展：`extended_spatial_scalability_idc`、`ref_layer_chroma_phase_x/y_plus1`、`chroma_phase_x_plus1_flag`、`chroma_phase_y_plus1`、`scaled_ref_layer_left/top/right/bottom_offset`。
- 其他：`DPBEntryValidFlag`、`slice_header_restriction_flag`、`store_ref_base_pic_flag`、`bRefBaseLayer`、保留欄位。
- `pNextLayer`：指向「下一層要解碼的 `CUVIDPICPARAMS`」，形成**鏈結串列**，終止於目標層。

#### `CUVIDH264PICPARAMS`：H.264 主結構（307–362 行）

| 群組 | 欄位 | 說明 |
|---|---|---|
| SPS | `log2_max_frame_num_minus4`、`pic_order_cnt_type`、`log2_max_pic_order_cnt_lsb_minus4`、`delta_pic_order_always_zero_flag`、`frame_mbs_only_flag`、`direct_8x8_inference_flag`、`num_ref_frames`（須符合 Level 4.1 限制）、`residual_colour_transform_flag`、`bit_depth_luma/chroma_minus8`（**必須為 0，只支援 8 位元**）、`qpprime_y_zero_transform_bypass_flag` | 序列層級參數 |
| PPS | `entropy_coding_mode_flag`（CAVLC/CABAC）、`pic_order_present_flag`、`num_ref_idx_l0/l1_active_minus1`、`weighted_pred_flag`、`weighted_bipred_idc`、`pic_init_qp_minus26`、`deblocking_filter_control_present_flag`、`redundant_pic_cnt_present_flag`、`transform_8x8_mode_flag`、`MbaffFrameFlag`、`constrained_intra_pred_flag`、`chroma_qp_index_offset`、`second_chroma_qp_index_offset` | 圖像層級參數 |
| 目前圖像 | `ref_pic_flag`、`frame_num`、`CurrFieldOrderCnt[2]` | 本張圖像資訊 |
| DPB | `dpb[16]` | 最多 16 個參考畫面項目 |
| 量化矩陣 | `WeightScale4x4[6][16]`、`WeightScale8x8[2][64]` | 以 raster 順序存放 |
| FMO/ASO | `fmo_aso_enable`、`num_slice_groups_minus1`、`slice_group_map_type`、`pic_init_qs_minus26`、`slice_group_change_rate_minus1`、`fmo`（union：`slice_group_map_addr` 或 `pMb2SliceGroupMap`） | 彈性巨集區塊排序，Baseline 才會用到 |
| 其他 | `Reserved[12]` | 保留 |
| SVC/MVC | 匿名 union：`mvcext` 或 `svcext` | 兩者擇一，節省空間 |

- `fmo` union 的兩種寫法是**同一個 64 位元位址**的不同視角（整數或指標），用於跨 32/64 位元對齊。

### 6.2 MPEG-1/2（364–388 行）：`CUVIDMPEG2PICPARAMS`

- 參考索引：`ForwardRefIdx`（前向參考，P/B）、`BackwardRefIdx`（後向參考，B）。
- 編碼型態與向量：`picture_coding_type`、`full_pel_forward_vector`、`full_pel_backward_vector`、`f_code[2][2]`。
- 圖像編碼參數：`intra_dc_precision`、`frame_pred_frame_dct`、`concealment_motion_vectors`、`q_scale_type`、`intra_vlc_format`、`alternate_scan`、`top_field_first`。
- 量化矩陣：`QuantMatrixIntra[64]`、`QuantMatrixInter[64]`（raster 順序）。
- 註：`CUVIDPICPARAMS` 中此結構「也用於 MPEG-1」。

### 6.3 MPEG-4（390–429 行）：`CUVIDMPEG4PICPARAMS`

```c
#define I_VOP 0   // Intra VOP
#define P_VOP 1   // Predictive VOP
#define B_VOP 2   // Bidirectional VOP
#define S_VOP 3   // Sprite VOP
```
- MPEG-4 用 **VOP（Video Object Plane）** 而非 picture 一詞，故另外定義類型巨集。
- VOL 層：`video_object_layer_width/height`、`vop_time_increment_bitcount`、`top_field_first`、`resync_marker_disable`、`quant_type`、`quarter_sample`、`short_video_header`、`divx_flags`。
- VOP 層：`vop_coding_type`、`vop_coded`、`vop_rounding_type`、`alternate_vertical_scan_flag`、`interlaced`、`vop_fcode_forward/backward`、`trd[2]`、`trb[2]`（時間距離）。
- 其他：`QuantMatrixIntra/Inter[64]`、`gmc_enabled`（全域運動補償）。

### 6.4 VC-1（431–474 行）：`CUVIDVC1PICPARAMS`

- 參考與尺寸：`ForwardRefIdx`、`BackwardRefIdx`、`FrameWidth`、`FrameHeight`。
- 圖像層：`intra_pic_flag`（I、BI 影格設 1）、`ref_pic_flag`（I、P 影格設 1）、`progressive_fcm`。
- 序列層：`profile`、`postprocflag`、`pulldown`、`interlace`、`tfcntrflag`、`finterpflag`、`psf`、`multires`、`syncmarker`、`rangered`、`maxbframes`。
- Entry point 層：`panscan_flag`、`refdist_flag`、`extended_mv`、`dquant`、`vstransform`、`loopfilter`、`fastuvmc`、`overlap`、`quantizer`、`extended_dmv`、`range_mapy_flag`、`range_mapy`、`range_mapuv_flag`、`range_mapuv`、`rangeredfrm`（範圍縮減狀態）。

### 6.4.1 JPEG（476–484 行）：`CUVIDJPEGPICPARAMS`

只有一個 `int Reserved`。JPEG 是每張獨立的 Intra 圖像，不需要額外參數。

### 6.5 HEVC（486–623 行）：`CUVIDHEVCPICPARAMS`

| 群組 | 主要欄位 | 說明 |
|---|---|---|
| 尺寸 | `pic_width_in_luma_samples`、`pic_height_in_luma_samples` | 亮度取樣寬／高 |
| SPS：區塊大小 | `log2_min_luma_coding_block_size_minus3`、`log2_diff_max_min_luma_coding_block_size`、`log2_min_transform_block_size_minus2`、`log2_diff_max_min_transform_block_size`、`max_transform_hierarchy_depth_intra/inter` | 決定 CTU/CU/TU 切分範圍 |
| SPS：PCM | `pcm_enabled_flag`、`log2_min/diff_max_min_pcm_luma_coding_block_size`、`pcm_sample_bit_depth_luma/chroma_minus1`、`pcm_loop_filter_disabled_flag` | PCM 模式（未壓縮區塊） |
| SPS：工具開關 | `strong_intra_smoothing_enabled_flag`、`amp_enabled_flag`、`separate_colour_plane_flag`、`sps_temporal_mvp_enabled_flag`、`sample_adaptive_offset_enabled_flag`、`scaling_list_enable_flag` | 各種編碼工具 |
| SPS：參考管理 | `log2_max_pic_order_cnt_lsb_minus4`、`num_short_term_ref_pic_sets`、`long_term_ref_pics_present_flag`、`num_long_term_ref_pics_sps` | POC 與參考集 |
| 圖像類型 | `IrapPicFlag`、`IdrPicFlag` | 是否為 IRAP／IDR 圖像（參見 [[Instantaneous_Decoder-Refresh_Frame]]） |
| 位元深度 | `bit_depth_luma_minus8`、`bit_depth_chroma_minus8` | HEVC 可到 10/12 位元 |
| SPS/PPS 擴充 | `log2_max_transform_skip_block_size_minus2`、`log2_sao_offset_scale_luma/chroma`、`high_precision_offsets_enabled_flag`、`reserved1[10]` | 範圍擴充 |
| PPS：旗標 | `dependent_slice_segments_enabled_flag`、`slice_segment_header_extension_present_flag`、`sign_data_hiding_enabled_flag`、`cu_qp_delta_enabled_flag`、`diff_cu_qp_delta_depth`、`constrained_intra_pred_flag`、`weighted_pred_flag`、`weighted_bipred_flag`、`transform_skip_enabled_flag`、`transquant_bypass_enabled_flag`、`entropy_coding_sync_enabled_flag`、`log2_parallel_merge_level_minus2`、`num_extra_slice_header_bits`、`output_flag_present_flag`、`lists_modification_present_flag`、`cabac_init_present_flag`、`pps_slice_chroma_qp_offsets_present_flag` | PPS 控制旗標 |
| PPS：QP | `init_qp_minus26`、`pps_cb_qp_offset`、`pps_cr_qp_offset` | 量化參數偏移 |
| PPS：迴圈濾波 | `loop_filter_across_tiles_enabled_flag`、`loop_filter_across_slices_enabled_flag`、`deblocking_filter_override_enabled_flag`、`pps_deblocking_filter_disabled_flag`、`pps_beta_offset_div2`、`pps_tc_offset_div2` | 去區塊濾波設定 |
| PPS：參考索引預設 | `num_ref_idx_l0/l1_default_active_minus1` | 預設啟用的參考數量 |
| Tile | `tiles_enabled_flag`、`uniform_spacing_flag`、`num_tile_columns_minus1`、`num_tile_rows_minus1`、`column_width_minus1[21]`、`row_height_minus1[21]` | 圖塊切分，最多 21 欄／列 |
| 範圍擴充（4:4:4 等） | `sps_range_extension_flag`、`transform_skip_rotation_enabled_flag`、`transform_skip_context_enabled_flag`、`implicit/explicit_rdpcm_enabled_flag`、`extended_precision_processing_flag`、`intra_smoothing_disabled_flag`、`persistent_rice_adaptation_enabled_flag`、`cabac_bypass_alignment_enabled_flag`、`pps_range_extension_flag`、`cross_component_prediction_enabled_flag`、`chroma_qp_offset_list_enabled_flag`、`diff_cu_chroma_qp_offset_depth`、`chroma_qp_offset_list_len_minus1`、`cb_qp_offset_list[6]`、`cr_qp_offset_list[6]` | HEVC Main 4:4:4 相關 |
| 參考圖像集 RefPicSets | `NumBitsForShortTermRPSInSlice`、`NumDeltaPocsOfRefRpsIdx`、`NumPocTotalCurr`、`NumPocStCurrBefore`、`NumPocStCurrAfter`、`NumPocLtCurr`、`CurrPicOrderCntVal` | 目前圖像的參考集統計 |
| 參考表 | `RefPicIdx[16]`（有效參考圖像索引，未使用為 −1）、`PicOrderCntVal[16]`、`IsLongTerm[16]`、`RefPicSetStCurrBefore[8]`、`RefPicSetStCurrAfter[8]`、`RefPicSetLtCurr[8]`、`RefPicSetInterLayer0/1[8]` | 以索引指向 `[0..15]` 的參考圖像 |
| 縮放列表 | `ScalingList4x4[6][16]`、`ScalingList8x8[6][64]`、`ScalingList16x16[6][64]`、`ScalingList32x32[2][64]`、`ScalingListDCCoeff16x16[6]`、`ScalingListDCCoeff32x32[2]` | 量化縮放矩陣（diag 順序） |
| 保留 | `reserved2[2]`、`reserved3[8]`、`reserved4[12]` | 須填 0 |

### 6.6 VP8（625–652 行）：`CUVIDVP8PICPARAMS`

- `width`、`height`、`first_partition_size`。
- 參考索引：`LastRefIdx`、`GoldenRefIdx`、`AltRefIdx`（VP8 的三種參考：Last / Golden / AltRef）。
- 匿名 union：位元欄位 `vp8_frame_tag`（`frame_type` 1 位元：0=KEYFRAME、1=INTERFRAME；`version` 3 位元；`show_frame` 1 位元；`update_mb_segmentation_data` 1 位元，未啟用分割時必須為 0；保留 2 位元），或整個以 `wFrameTagFlags` 位元組存取。
- `Reserved1[4]`、`Reserved2[3]`：保留。

### 6.7 VP9（654–723 行）：`CUVIDVP9PICPARAMS`

- 尺寸：`width`、`height`。
- 參考索引：`LastRefIdx`、`GoldenRefIdx`、`AltRefIdx`、`colorSpace`。
- 16 位元位元欄位：`profile`(3)、`frameContextIdx`(2)、`frameType`(1)、`showFrame`(1)、`errorResilient`(1)、`frameParallelDecoding`(1)、`subSamplingX`(1)、`subSamplingY`(1)、`intraOnly`(1)、`allow_high_precision_mv`(1)、`refreshEntropyProbs`(1)、保留 2 位元；`reserved16Bits`。
- 其他：`refFrameSignBias[4]`、`bitDepthMinus8Luma/Chroma`、`loopFilterLevel`、`loopFilterSharpness`、`modeRefLfEnabled`、`log2_tile_columns`、`log2_tile_rows`。
- 分割（segmentation）：位元欄位 `segmentEnabled`、`segmentMapUpdate`、`segmentMapTemporalUpdate`、`segmentFeatureMode`；`segmentFeatureEnable[8][4]`、`segmentFeatureData[8][4]`、`mb_segment_tree_probs[7]`、`segment_pred_probs[3]`。
- 量化：`qpYAc`、`qpYDc`、`qpChDc`、`qpChAc`。
- 其他控制：`activeRefIdx[3]`、`resetFrameContext`、`mcomp_filter_type`、`mbRefLfDelta[4]`、`mbModeLfDelta[2]`、`frameTagSize`、`offsetToDctParts`、`reserved128Bits[4]`。

### 6.8 AV1（725–899 行）：`CUVIDAV1PICPARAMS`

AV1 結構最大，大量使用位元欄位（bit-field）。依區段說明：

| 區段 | 欄位 | 說明 |
|---|---|---|
| 基本 | `width`（啟用 superres 時為放大後寬度）、`height`、`frame_offset`（即規格的 order_hint）、`decodePicIdx` | `decodePicIdx`：解碼輸出的圖像索引；若啟用 film grain，它保留「未加顆粒」的解碼結果，可當未來影格的參考 |
| 序列標頭 | `profile`(3)、`use_128x128_superblock`(1)、`subsampling_x/y`(各 1，1,1=420、1,0=422、0,0=444)、`mono_chrome`、`bit_depth_minus8`(4)、`enable_filter_intra`、`enable_intra_edge_filter`、`enable_interintra_compound`、`enable_masked_compound`、`enable_dual_filter`、`enable_order_hint`、`order_hint_bits_minus1`(3)、`enable_jnt_comp`、`enable_superres`、`enable_cdef`、`enable_restoration`、`enable_fgs`（= film_grain_params_present）、`reserved0_7bits` | 序列層級的工具開關 |
| 影格標頭 | `frame_type`(2)（0=Key、1=Inter、2=Intra only、3=S-frame）、`show_frame`、`disable_cdf_update`、`allow_screen_content_tools`、`force_integer_mv`、`coded_denom`(3)、`allow_intrabc`、`allow_high_precision_mv`（1/8 精度 MV）、`interp_filter`(3)、`switchable_motion_mode`、`use_ref_frame_mvs`、`disable_frame_end_update_cdf`、`delta_q_present`、`delta_q_res`(2)、`using_qmatrix`、`coded_lossless`、`use_superres`、`tx_mode`(2)、`reference_mode`、`allow_warped_motion`、`reduced_tx_set`、`skip_mode`、`reserved1_3bits` | 影格層級的設定 |
| 圖塊 Tiling | `num_tile_cols`(8)、`num_tile_rows`(8)（最多 64）、`context_update_tile_id`(16)、`tile_widths[64]`、`tile_heights[64]`（單位為 superblock） | 圖塊切分資訊 |
| CDEF | `cdef_damping_minus_3`(2)、`cdef_bits`(2)、`cdef_y_strength[8]`、`cdef_uv_strength[8]`（低 4 位元為 primary、高 4 位元為 secondary 強度） | 方向性增強濾波 |
| 跳躍模式 | `SkipModeFrame0`、`SkipModeFrame1` | skip_mode=1 時複合預測所用影格 |
| QP | `base_qindex`、`qp_y_dc_delta_q`、`qp_u_dc_delta_q`、`qp_v_dc_delta_q`、`qp_u_ac_delta_q`、`qp_v_ac_delta_q`、`qm_y`、`qm_u`、`qm_v` | 量化參數與量化矩陣層級 |
| 分割 Segmentation | `segmentation_enabled/update_map/update_data/temporal_update`、`segmentation_feature_data[8][8]`、`segmentation_feature_mask[8]` | 區域分段特徵 |
| 迴圈濾波 | `loop_filter_level[2]`、`loop_filter_level_u/v`、`loop_filter_sharpness`、`loop_filter_ref_deltas[8]`、`loop_filter_mode_deltas[2]`、`loop_filter_delta_enabled/update`、`delta_lf_present`、`delta_lf_res`、`delta_lf_multi` | 去區塊濾波強度設定 |
| 迴圈還原 | `lr_unit_size[3]`、`lr_type[3]` | Loop Restoration |
| 參考影格 | `primary_ref_frame`、`ref_frame_map[8]`、`temporal_layer_id`(4)、`spatial_layer_id`(4)、`reserved5_32bits[4]`、`ref_frame[7]`（每個含 `width`、`height`、`index`） | 目前影格可用的參考與時間／空間層 |
| 全域運動 | `global_motion[7]`（`invalid`、`wmtype`、`wmmat[6]`） | 每個參考影格的全域運動參數 |
| Film Grain | `apply_grain`、`overlap_flag`、`scaling_shift_minus8`、`chroma_scaling_from_luma`、`ar_coeff_lag`、`ar_coeff_shift_minus6`、`grain_scale_shift`、`clip_to_restricted_range`、`num_y/cb/cr_points`、`scaling_points_y[14][2]`、`scaling_points_cb[10][2]`、`scaling_points_cr[10][2]`、`random_seed`、`ar_coeffs_y[24]`、`ar_coeffs_cb[25]`、`ar_coeffs_cr[25]`、`cb/cr_mult`、`cb/cr_luma_mult`、`cb/cr_offset` | 影片顆粒合成參數 |
| 保留 | 各 `reservedN_xxbits`、`reserved[7]` | 規定必須設為 0 |

- 註解中的「section 6.x」指 AV1 規格 1.0.0（含 Errata 1）對應章節，可回查規格。

---

## 7. F. 解碼輸入總結構 `CUVIDPICPARAMS`（901–937 行）

這是 `cuvidDecodePicture` 唯一的參數結構。

| 欄位 | 說明 |
|---|---|
| `PicWidthInMbs` | 編碼影格寬度（以巨集區塊 MB = 16×16 為單位） |
| `FrameHeightInMbs` | 編碼影格高度（以 MB 為單位） |
| `CurrPicIdx` | 目前圖像的**輸出索引**（之後 `cuvidMapVideoFrame` 用這個索引取畫面） |
| `field_pic_flag` | 0 = 影格圖像、1 = 場圖像 |
| `bottom_field_flag` | 0 = 頂場、1 = 底場（`field_pic_flag = 0` 時忽略） |
| `second_field` | 是否為互補場對中的第二場 |
| `nBitstreamDataLen` | 位元流資料緩衝區的位元組數 |
| `pBitstreamData` | 指向本張圖像位元流資料（slice 層）的指標 |
| `nNumSlices` | 本張圖像的 slice 數量 |
| `pSliceDataOffsets` | 長度為 `nNumSlices` 的陣列，每項是該 slice 在位元流緩衝區內的偏移 |
| `ref_pic_flag` | 本圖像是否為參考圖像 |
| `intra_pic_flag` | 本圖像是否全為 Intra 編碼 |
| `Reserved[30]` | 保留 |
| `CodecSpecific` | **union**，依 `CodecType` 擇一使用 |

```c
union {
    CUVIDMPEG2PICPARAMS mpeg2;   // 也用於 MPEG-1
    CUVIDH264PICPARAMS  h264;
    CUVIDVC1PICPARAMS   vc1;
    CUVIDMPEG4PICPARAMS mpeg4;
    CUVIDJPEGPICPARAMS  jpeg;
    CUVIDHEVCPICPARAMS  hevc;
    CUVIDVP8PICPARAMS   vp8;
    CUVIDVP9PICPARAMS   vp9;
    CUVIDAV1PICPARAMS   av1;
    unsigned int CodecReserved[1024];   // 固定 4096 位元組，確保各版本結構大小一致（ABI 穩定）
} CodecSpecific;
```
- union 邏輯：同一時間只會解碼一種格式，所以把所有格式的參數**疊在同一塊記憶體**，大小取決於最大成員。`CodecReserved[1024]` 讓整體大小固定為 4096 位元組，未來增加欄位也不會改變結構大小。
- 關於 slice 與位元流單位的概念，可參考 [[Slice_level_decoding]]、[[H264_Slice]]、[[NALU_Network_Abstraction_Layer_Unit]]、[[Annex_B]]。

---

## 8. G. 後處理與狀態結構（939–1010 行）

### 8.1 `CUVIDPROCPARAMS`：取畫面時的後處理參數（945–964 行）

用於 `cuvidMapVideoFrame`。

| 欄位 | 說明 |
|---|---|
| `progressive_frame` | 輸入為漸進式（此時會忽略 `DeinterlaceMode`） |
| `second_field` | 輸出第二場（`Weave` 模式下忽略） |
| `top_field_first` | 輸入為頂場先（第 1 場為頂場、第 2 場為底場） |
| `unpaired_field` | 輸入只含一個場（第 2 場無效） |
| `reserved_flags`、`reserved_zero` | 保留，填 0 |
| `raw_input_dptr` | **原始 YUV 擴充**：輸入的 `CUdeviceptr` |
| `raw_input_pitch` | 原始 YUV 輸入的 pitch（位元組，需適當對齊） |
| `raw_input_format` | 輸入 YUV 格式（`cudaVideoCodec` 的 FourCC，如 `cudaVideoCodec_NV12`） |
| `raw_output_dptr` | 原始 YUV 擴充：輸出的 `CUdeviceptr` |
| `raw_output_pitch` | 輸出 pitch（位元組） |
| `Reserved1` | 保留 |
| `output_stream` | `cuvidMapVideoFrame` 所用的 `CUstream`（可讓後處理在指定串流上非同步執行，參見 [[cudaStream_t]]） |
| `Reserved[46]` | 保留 |
| `histogram_dptr` | **OUT**：直方圖輸出的裝置指標（直方圖擴充） |
| `Reserved2[1]` | 保留 |

- 「raw YUV 擴充」可讓你拿**已存在的 YUV 畫面**走同一條縮放／去交錯後處理路徑，不一定要經過解碼。

### 8.2 `CUVIDGETDECODESTATUS`：解碼狀態回報（971–976 行）

`decodeStatus`（`cuvidDecodeStatus`）、`reserved[31]`、`pReserved[8]`。目前只用到第一個欄位。

### 8.3 `CUVIDRECONFIGUREDECODERINFO`：重新設定參數（983–1010 行）

| 欄位 | 說明 |
|---|---|
| `ulWidth` / `ulHeight` | 新的編碼序列寬／高，**必須 ≤ 建立時的 `ulMaxWidth` / `ulMaxHeight`** |
| `ulTargetWidth` / `ulTargetHeight` | 新的後處理輸出寬／高 |
| `ulNumDecodeSurfaces` | 新的內部解碼 surface 最大數量 |
| `reserved1[12]` | 保留，填 0 |
| `display_area` | 顯示區域（用途：來源裁切） |
| `target_rect` | 輸出目標矩形（用途：長寬比轉換） |
| `reserved2[11]` | 保留，填 0 |

- 此結構欄位為 `unsigned int`，與 `CUVIDDECODECREATEINFO` 的 `unsigned long` 不同，注意賦值時型別轉換。

---

## 9. H. 解碼器函式（1012–1088 行）

### 9.1 `cuvidGetDecoderCaps`（1053 行）

```c
CUresult cuvidGetDecoderCaps(CUVIDDECODECAPS *pdc);
```
- 功能：依「編碼格式 + 色度格式 + 位元深度」查詢 NVDEC 硬體能力。
- 邏輯：應用程式填 IN 欄位 → 驅動檢查 → 支援就填 OUT 欄位，不支援則 OUT 全為 0。
- 原檔範例（GeForce GTX 960，H264 / 4:2:0 / 8 位元）：`bIsSupported = 1`、最小 48×16、最大 4096×4096、`nMaxMBCount = 65536`。
- **建議在 `cuvidCreateDecoder` 前一定先呼叫**，避免建立階段才失敗。

### 9.2 `cuvidCreateDecoder`（1059 行）與 `cuvidDestroyDecoder`（1065 行）

```c
CUresult cuvidCreateDecoder(CUvideodecoder *phDecoder, CUVIDDECODECREATEINFO *pdci);
CUresult cuvidDestroyDecoder(CUvideodecoder hDecoder);
```
- Create：依 `pdci` 建立解碼器，經 `phDecoder` 回傳控制代碼。
- Destroy：釋放解碼器物件。呼叫前須確認所有已 Map 的畫面都已 Unmap。

### 9.3 `cuvidDecodePicture`（1072 行）

```c
CUresult cuvidDecodePicture(CUvideodecoder hDecoder, CUVIDPICPARAMS *pPicParams);
```
- 功能：解碼**單張圖像（場或影格）**，啟動硬體解碼。
- 是**非同步**提交：回傳不代表解碼完成；取畫面時（Map）才會等待完成。
- 待處理圖像過多時會阻塞呼叫者。

### 9.4 `cuvidGetDecodeStatus`（1081 行）

```c
CUresult cuvidGetDecodeStatus(CUvideodecoder hDecoder, int nPicIdx, CUVIDGETDECODESTATUS *pDecodeStatus);
```
- 功能：查詢 `nPicIdx` 對應畫面的解碼狀態（見 `cuvidDecodeStatus`）。
- 限制：**Maxwell 及之後**的 GPU；目前僅支援 **HEVC、H264、JPEG**；不支援的 GPU 或編碼格式回傳 `CUDA_ERROR_NOT_SUPPORTED`。
- 備註：檔案中該函式的 `\fn` 註解只寫了前兩個參數，實際宣告有第三個參數 `pDecodeStatus`，以宣告為準。

### 9.5 `cuvidReconfigureDecoder`（1088 行）

```c
CUresult cuvidReconfigureDecoder(CUvideodecoder hDecoder, CUVIDRECONFIGUREDECODERINFO *pDecReconfigParams);
```
- 功能：**重複使用同一個解碼器處理多段影片**。目前支援：解析度變更、縮放參數、顯示區域、目標區域變更（編碼格式須相同）。
- 限制：必須在 `CUVIDPARSERPARAMS::pfnSequenceCallback`（Parser 的序列回呼）內呼叫。
- 好處：避免銷毀／重建解碼器的耗時與顯示記憶體重新配置。

---

## 10. I. 取畫面函式（1090–1127 行）

這組函式把解碼完成的畫面**後處理（縮放、去交錯等）並映射成 CUDA 裝置指標**，讓 CUDA kernel 或 `cuMemcpy` 能直接存取，不需經過 CPU。

### 10.1 32 位元版本（1091–1107 行）

```c
#if !defined(__CUVID_DEVPTR64) || defined(__CUVID_INTERNAL)
CUresult cuvidMapVideoFrame(CUvideodecoder hDecoder, int nPicIdx,
                            unsigned int *pDevPtr, unsigned int *pPitch, CUVIDPROCPARAMS *pVPP);
CUresult cuvidUnmapVideoFrame(CUvideodecoder hDecoder, unsigned int DevPtr);
#endif
```
- 只在**非 64 位元指標模式**或內部編譯時才宣告；裝置指標用 `unsigned int`（32 位元）。

### 10.2 64 位元版本（1109–1122 行）

```c
CUresult cuvidMapVideoFrame64(CUvideodecoder hDecoder, int nPicIdx,
                              unsigned long long *pDevPtr, unsigned int *pPitch, CUVIDPROCPARAMS *pVPP);
CUresult cuvidUnmapVideoFrame64(CUvideodecoder hDecoder, unsigned long long DevPtr);
```
- `nPicIdx`：要取的畫面索引（對應解碼時的 `CurrPicIdx`）。
- `pDevPtr`：輸出的 CUDA 裝置指標；`pPitch`：該畫面每列位元組數（pitch，含對齊填充，**複製時必須使用 pitch 而非寬度**）。
- `pVPP`：後處理參數（`CUVIDPROCPARAMS`）。
- Unmap 必須與 Map 成對呼叫，否則會耗盡 `ulNumOutputSurfaces`。

### 10.3 自動切換巨集（1124–1127 行）

```c
#if defined(__CUVID_DEVPTR64) && !defined(__CUVID_INTERNAL)
#define cuvidMapVideoFrame      cuvidMapVideoFrame64     // 64 位元平台上，呼叫舊名稱實際走 64 位元版本
#define cuvidUnmapVideoFrame    cuvidUnmapVideoFrame64
#endif
```
- 邏輯：讓舊程式碼寫 `cuvidMapVideoFrame` 也能在 64 位元平台自動使用 64 位元指標版本。
- 因此在 64 位元平台上，傳給 `cuvidMapVideoFrame` 的指標型別應是 `unsigned long long *`（或 `CUdeviceptr *`）。為避免混淆，新程式碼建議直接呼叫 `cuvidMapVideoFrame64` / `cuvidUnmapVideoFrame64`。

---

## 11. J. Context 鎖（1129–1185 行）

### 11.1 設計目的（1129–1143 行註解整理）

- 多執行緒共用同一個 CUDA context 時，需要主機端（host）互斥機制。
- 若在 `CUVIDDECODECREATEINFO::vidLock` 指定非 NULL 的鎖，驅動在進行任何 CUDA 呼叫前會先取得該鎖。
- 做法：建立 context 後立即 `cuCtxPopCurrent`，形成「浮動（floating）context」，再把它交給 `cuvidCtxLockCreate`。
- 使用浮動 context 時，**所有 CUDA 呼叫都必須在 `cuvidCtxLock` / `cuvidCtxUnlock` 區段內**。
- 它是 `cuCtxPushCurrent` / `cuCtxPopCurrent` 的**更安全替代品**，本質是包在 Push/Pop 外的臨界區（critical section），與視訊解碼器本身無直接關係。互斥鎖概念可參考 [[pthread_mutex_t]]。

### 11.2 四個函式

```c
CUresult cuvidCtxLockCreate(CUvideoctxlock *pLock, CUcontext ctx);   // 1151：為指定 context 建立鎖
CUresult cuvidCtxLockDestroy(CUvideoctxlock lck);                    // 1157：釋放鎖
CUresult cuvidCtxLock(CUvideoctxlock lck, unsigned int reserved_flags);    // 1163：取得鎖（flags 目前保留，傳 0）
CUresult cuvidCtxUnlock(CUvideoctxlock lck, unsigned int reserved_flags);  // 1169：釋放鎖（flags 傳 0）
```

### 11.3 `CCtxAutoLock`：C++ RAII 輔助類別（1174–1185 行）

```cpp
#if defined(__cplusplus)
}   // 1175：結束 extern "C"（因為 class 不能放在 extern "C" 內）
class CCtxAutoLock
{
private:
    CUvideoctxlock m_ctx;                                          // 保存鎖控制代碼
public:
    CCtxAutoLock(CUvideoctxlock ctx):m_ctx(ctx) { cuvidCtxLock(m_ctx,0); }   // 建構：自動上鎖
    ~CCtxAutoLock() { cuvidCtxUnlock(m_ctx,0); }                             // 解構：離開作用域自動解鎖
};
#endif
```
- 邏輯：**RAII（Resource Acquisition Is Initialization）**——物件生命週期結束時必定解鎖，即使中途 `return` 或例外也不會忘記解鎖。
- 使用方式：`{ CCtxAutoLock lock(vidLock); /* 此區塊內的 CUDA 呼叫受保護 */ }`。
- 沒有禁止複製建構，因此不要複製此物件（會造成重複解鎖）。

---

## 12. 最小可執行範例（C，說明各函式如何串接）

> 重點：示範「能力查詢 → 建立解碼器 → 解碼 → Map → 複製到主機 → Unmap → 銷毀」。`CUVIDPICPARAMS` 實務上由 Parser 回呼填好，這裡以參數傳入。
> 編譯（Linux 範例）：`gcc demo.c -I<SDK>/Interface -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcuda -lnvcuvid`

```c
#include <stdio.h>
#include <string.h>
#include <cuda.h>
#include "cuviddec.h"

/* 錯誤檢查巨集：呼叫失敗就印出位置與錯誤碼並回傳 -1 */
#define CK(call)                                                          \
    do {                                                                  \
        CUresult _r = (call);                                             \
        if (_r != CUDA_SUCCESS) {                                         \
            fprintf(stderr, "[%s:%d] %s 失敗，CUresult=%d\n",             \
                    __FILE__, __LINE__, #call, (int)_r);                  \
            return -1;                                                    \
        }                                                                 \
    } while (0)

/* ===== 功能 A：查詢硬體能力 =====
 * 回傳：1 = 支援，0 = 不支援，-1 = 呼叫錯誤 */
static int query_caps(cudaVideoCodec codec, cudaVideoChromaFormat chroma,
                      unsigned int bit_depth_minus8)
{
    CUVIDDECODECAPS caps;
    memset(&caps, 0, sizeof(caps));          /* 清零：保留欄位必須為 0 */
    caps.eCodecType      = codec;            /* IN：編碼格式 */
    caps.eChromaFormat   = chroma;           /* IN：色度格式 */
    caps.nBitDepthMinus8 = bit_depth_minus8; /* IN：位元深度 - 8 */

    CK(cuvidGetDecoderCaps(&caps));          /* 驅動填寫 OUT 欄位 */

    if (!caps.bIsSupported) {
        printf("此 GPU 不支援該格式\n");
        return 0;
    }
    /* nOutputFormatMask 的第 i 位元對應 cudaVideoSurfaceFormat 值為 i 的格式 */
    if (!(caps.nOutputFormatMask & (1u << cudaVideoSurfaceFormat_NV12))) {
        printf("不支援 NV12 輸出\n");
        return 0;
    }
    printf("支援：%ux%u ~ %ux%u，NVDEC 數量=%u\n",
           caps.nMinWidth, caps.nMinHeight,
           caps.nMaxWidth, caps.nMaxHeight, caps.nNumNVDECs);
    return 1;
}

/* ===== 功能 B：建立 H.264 8 位元 4:2:0 解碼器 ===== */
static int create_decoder(CUvideodecoder *out, unsigned int w, unsigned int h)
{
    CUVIDDECODECREATEINFO ci;
    memset(&ci, 0, sizeof(ci));

    ci.ulWidth             = w;                          /* 編碼寬高 */
    ci.ulHeight            = h;
    ci.ulMaxWidth          = w;                          /* 之後 Reconfigure 的上限 */
    ci.ulMaxHeight         = h;
    ci.ulNumDecodeSurfaces = 8;                          /* 實務上取 Parser 回報的最小值 */
    ci.CodecType           = cudaVideoCodec_H264;
    ci.ChromaFormat        = cudaVideoChromaFormat_420;
    ci.bitDepthMinus8      = 0;
    ci.OutputFormat        = cudaVideoSurfaceFormat_NV12;
    ci.DeinterlaceMode     = cudaVideoDeinterlaceMode_Weave;  /* 漸進式內容不去交錯 */
    ci.ulCreationFlags     = cudaVideoCreate_PreferCUVID;     /* 直接使用 NVDEC 專用引擎 */
    ci.ulTargetWidth       = w;                          /* 不縮放：輸出尺寸 = 編碼尺寸 */
    ci.ulTargetHeight      = h;
    ci.ulNumOutputSurfaces = 2;                          /* 同時最多 Map 2 張 */
    ci.display_area.left   = 0;                          /* 顯示整張畫面 */
    ci.display_area.top    = 0;
    ci.display_area.right  = (short)w;
    ci.display_area.bottom = (short)h;
    ci.vidLock             = NULL;                       /* 單執行緒不需要鎖 */

    CK(cuvidCreateDecoder(out, &ci));
    return 0;
}

/* ===== 功能 C：複製一個 plane（處理 pitch） ===== */
static int copy_plane(CUdeviceptr src, unsigned int src_pitch,
                      unsigned char *dst, unsigned int width_bytes, unsigned int rows)
{
    CUDA_MEMCPY2D m;
    memset(&m, 0, sizeof(m));
    m.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    m.srcDevice     = src;
    m.srcPitch      = src_pitch;      /* 來源每列位元組數（含對齊填充） */
    m.dstMemoryType = CU_MEMORYTYPE_HOST;
    m.dstHost       = dst;
    m.dstPitch      = width_bytes;    /* 目的緊密排列 */
    m.WidthInBytes  = width_bytes;    /* 每列實際複製的位元組數 */
    m.Height        = rows;
    CK(cuMemcpy2D(&m));
    return 0;
}

/* ===== 功能 D：解碼一張圖像並把 NV12 取回主機 =====
 * pp 實務上由 nvcuvid.h 的 Parser 回呼（pfnDecodePicture）提供 */
static int decode_and_fetch(CUvideodecoder dec, CUVIDPICPARAMS *pp,
                            unsigned int w, unsigned int h,
                            unsigned char *host_nv12 /* 大小 w*h*3/2 */)
{
    CUVIDPROCPARAMS vpp;
    memset(&vpp, 0, sizeof(vpp));
    vpp.progressive_frame = 1;        /* 漸進式 */
    vpp.output_stream     = 0;        /* 預設串流 */

    CK(cuvidDecodePicture(dec, pp));  /* 提交硬體解碼（非同步） */

    unsigned long long dptr  = 0;
    unsigned int       pitch = 0;
    /* 直接用 64 位元版本，避免 32/64 位元巨集混淆；Map 會等待解碼完成並做後處理 */
    CK(cuvidMapVideoFrame64(dec, pp->CurrPicIdx, &dptr, &pitch, &vpp));

    int ret = 0;
    /* Y plane：h 列，每列 w 位元組 */
    if (copy_plane((CUdeviceptr)dptr, pitch, host_nv12, w, h) != 0) ret = -1;
    /* UV plane：緊接 Y plane 之後，起點偏移 = pitch × (高度對齊到偶數)；共 h/2 列 */
    if (ret == 0 &&
        copy_plane((CUdeviceptr)(dptr + (unsigned long long)pitch * ((h + 1) & ~1u)),
                   pitch, host_nv12 + (size_t)w * h, w, h / 2) != 0) ret = -1;

    /* 無論複製成功與否都必須 Unmap，否則輸出 surface 會被耗盡 */
    if (cuvidUnmapVideoFrame64(dec, dptr) != CUDA_SUCCESS) ret = -1;
    return ret;
}

int main(void)
{
    CK(cuInit(0));
    CUdevice  dev;  CK(cuDeviceGet(&dev, 0));
    CUcontext ctx;  CK(cuDevicePrimaryCtxRetain(&ctx, dev));  /* 取得主要 context */
    CK(cuCtxSetCurrent(ctx));                                  /* 設為目前執行緒的 context */

    if (query_caps(cudaVideoCodec_H264, cudaVideoChromaFormat_420, 0) != 1)
        return 1;

    CUvideodecoder dec = NULL;
    if (create_decoder(&dec, 1920, 1080) != 0)
        return 1;

    /* ... 這裡用 Parser 取得 CUVIDPICPARAMS 後呼叫 decode_and_fetch() ... */

    cuvidDestroyDecoder(dec);
    cuDevicePrimaryCtxRelease(dev);
    return 0;
}
```

邏輯說明：
- `CK` 巨集統一檢查 `CUresult`，避免漏判錯誤。
- `query_caps` 先確認硬體支援，再用位元遮罩檢查輸出格式。
- `create_decoder` 全程先 `memset` 清零再填必要欄位，保留欄位自然為 0。
- `decode_and_fetch` 是核心流程：**Decode → Map → 複製（用 pitch）→ Unmap**。UV 平面起點偏移的算法參考 [[NvDecoder類別解析]] 的做法（pitch × 對齊後高度）。
- 若要避免 GPU→CPU 複製，可直接把 `dptr` 交給 CUDA kernel 或 TensorRT 前處理，這是搭配 [[zerocopy_pipeline_in_cuda]] 的典型用法。

---

## 13. 常見陷阱整理

1. **結構未清零**：保留欄位非 0 可能導致建立失敗或行為不穩，一律先 `memset`。
2. **忘記 Unmap**：`ulNumOutputSurfaces` 被占滿後，下一次 Map 會失敗或卡住。
3. **用寬度而非 pitch 複製**：Map 回傳的 `pitch` 通常大於寬度，逐列複製時要用 pitch 跳列。
4. **佇列太淺**：`cuvidDecodePicture` 之後立刻 Map 同一張，會失去 NVDEC 的流水線效益，建議 Map 較早解碼的畫面（見第 1.2 節）。
5. **H.264 位元深度**：`CUVIDH264PICPARAMS` 註解明確寫明只支援 8 位元（`bit_depth_*_minus8` 必須為 0）。
6. **解析度變更**：只能在 Parser 的序列回呼內呼叫 `cuvidReconfigureDecoder`，且新尺寸 ≤ 建立時的 `ulMaxWidth/ulMaxHeight`。
7. **`display_area` / `target_rect` 為 `short`**：超過 32767 的座標會溢位。
8. **`ulTargetWidth/Height` 須為 2 的倍數**：否則 NV12 的色度平面無法對齊。
9. **`cuvidGetDecodeStatus` 支援度有限**：僅 Maxwell 以上且僅限 HEVC/H264/JPEG。

---

## 14. 相關筆記

- 上層／同層：[[nvcuvid_h標頭檔解析]]（Parser 與 Source）、[[NvDecoder類別解析]]（SDK 範例封裝類別）、[[NvCodecUtils]]、[[NVIDIA硬體解編碼器架構]]、[[x86_NVIDIA_dGPU_硬體解編碼研究筆記]]
- Jetson 對應介面（iGPU 用 V4L2 而非 cuvid）：[[NvVideoDecoder]]
- FFmpeg 整合：[[ffmpeg_nvidia硬體解碼器系列]]、[[Multimedia_API_手刻ffmpeg_nvidia_hardware_decode]]
- 專案：[[自製 NVIDIA 專用硬體解編碼器]]、[[影像解編碼]]
- 位元流與影格概念：[[NALU_Network_Abstraction_Layer_Unit]]、[[Annex_B]]、[[Slice_level_decoding]]、[[GOP_pattern]]、[[Instantaneous_Decoder-Refresh_Frame]]
