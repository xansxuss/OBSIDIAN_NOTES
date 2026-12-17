---
title: 漸進式（Progressive）與交錯式（Interlaced）影格
source: 
author: 
published: 
created: 2026-10-22
description: 比較漸進式與交錯式掃描的差異，並整理位元串流旗標、NVDEC 去交錯參數與 Bob 去交錯範例。
categorization: 影像編解碼 / 影格資訊（Frame-Level Metadata）/ 掃描方式
tags:
  - progressive
  - interlaced
  - deinterlace
  - video-codec
  - NVDEC
  - H264
  - 影格
---

# 漸進式（Progressive）與交錯式（Interlaced）影格

## 核心比較

| 項目 | 漸進式（Progressive） | 交錯式（Interlaced） |
|---|---|---|
| 掃描方式 | 一個影格的所有掃描線依序一次掃完 | 一個影格拆成兩個圖場（field），奇偶行分開掃描 |
| 日文 | プログレッシブ（順次走査） | インターレース（飛び越し走査） |
| 標示 | 1080p、720p | 1080i |
| 動態畫面 | 無梳狀瑕疵 | 快速移動時可能出現梳狀（combing）瑕疵 |
| 後處理 | 不需要去交錯 | 需要去交錯（deinterlace） |

- 交錯式影格 = 頂場（top field，第 0、2、4… 行）+ 底場（bottom field，第 1、3、5… 行）。
- 計數單位不同：1080i/60 是每秒 60 個圖場，等於每秒 30 個影格。
- 常見交錯式來源：舊式廣播電視、DVD、部分監視器與錄影設備。

## 位元串流中的旗標

### H.264
- SPS：`frame_mbs_only_flag`
  - 為 1：只有影格圖像，一定是漸進式編碼。
  - 為 0：可能含圖場圖像，需再看下列旗標。
- Slice header：`field_pic_flag`（此圖像是影格還是圖場）。
- SPS：`mb_adaptive_frame_field_flag`（MBAFF，巨集區塊層級自適應影格/圖場編碼）。
- VUI / SEI：`pic_struct`（Picture Timing SEI，標示顯示時的圖場結構）。
- 相關：[[H264_Slice]]、[[NALU_Network_Abstraction_Layer_Unit]]

### HEVC
- 沒有 `field_pic_flag`，圖場被當成獨立圖像編碼。
- VUI 的 `field_seq_flag` 標示序列由圖場組成，搭配 Picture Timing SEI 的 `pic_struct`。

### MPEG-2
- `progressive_sequence`（序列擴充）、`progressive_frame`（圖像編碼擴充）。

> [!warning] 旗標描述的是「編碼方式」，不一定等於「內容本身」
> 漸進式的內容可以被包在交錯式的串流裡（例如 1080i 廣播的電影素材），所以不能只靠旗標就斷定畫面有梳狀瑕疵。

## 去交錯方法

| 方法 | 做法 | 優點 | 缺點 |
|---|---|---|---|
| Weave | 把兩個圖場直接交織成一個影格 | 靜止畫面完整保留解析度 | 動態畫面出現梳狀瑕疵 |
| Bob | 每個圖場各自補線成一個完整影格 | 無梳狀瑕疵，輸出幀率加倍 | 垂直解析度降低，可能閃爍 |
| Adaptive | 依逐像素動態偵測，靜止處用 Weave，動態處用 Bob | 畫質最好 | 運算量最大 |

- FFmpeg 常用濾鏡：`yadif`、`bwdif`。
- FFmpeg 的 [[AVFrame]]：舊版有 `interlaced_frame`、`top_field_first`，新版（7.1 起）改用 flags（`AV_FRAME_FLAG_INTERLACED`、`AV_FRAME_FLAG_TOP_FIELD_FIRST`）。

## NVDEC 相關

解碼完成後，顯示資訊會帶有圖場相關欄位，決定後續是否要去交錯：

| 欄位 | 意義 |
|---|---|
| `progressive_frame` | 1 表示漸進式影格 |
| `top_field_first` | 1 表示頂場先顯示 |
| `repeat_first_field` | 重複第一個圖場的次數（3:2 pulldown 等場景會用到） |
| `second_field` | 目前輸出的是不是第二個圖場 |
| `deinterlace_mode` | 去交錯模式：Weave / Bob / Adaptive |

```c
/* NVDEC 解碼完成回呼中，判斷是否需要去交錯（示意） */
if (!dispinfo->progressive_frame) {
    /* 交錯式影格：設定 deinterlace_mode，
       Weave：直接交織；Bob：每個圖場輸出一張；Adaptive：依動態自適應 */
}
```

- 設計硬體解碼 pipeline 時，要讀取旗標決定是否啟用去交錯，不要預設輸入都是漸進式。
- 相關：[[NVIDIA硬體解編碼器架構]]、[[cuviddec_h標頭檔解析]]、[[NvDecoder類別解析]]

## 範例：Bob 去交錯（純 C，不使用標準函式庫）

只處理 8-bit 的亮度平面（Y plane），目的是理解原理；YUV 格式請見 [[影像取樣格式(YUV_RGB)詳解]]。

```c
typedef unsigned char u8;

/*
 * bob_deinterlace：由交錯式影格中取出「一個圖場」，補成完整影格。
 *
 * src    : 輸入的交錯式亮度平面（兩個圖場已交織在一起）
 * dst    : 輸出的完整影格緩衝區
 * width  : 影像寬度（像素）
 * height : 影像高度（需 >= 2）
 * pitch  : 每一行的位元組數（可能大於 width，因為有對齊）
 * parity : 要保留的圖場，0 = 頂場（偶數行），1 = 底場（奇數行）
 */
void bob_deinterlace(const u8 *src, u8 *dst,
                     int width, int height, int pitch, int parity)
{
    for (int y = 0; y < height; y++) {
        const u8 *in  = src + y * pitch;
        u8       *out = dst + y * pitch;

        if ((y & 1) == parity) {
            /* 這一行屬於要保留的圖場：原樣複製 */
            for (int x = 0; x < width; x++)
                out[x] = in[x];
        } else {
            /* 這一行屬於被丟棄的圖場：用上下相鄰兩行的平均補出。
               邊界時上或下不存在，就改用另一側，避免越界讀取。 */
            int up   = (y - 1 >= 0)     ? y - 1 : y + 1;
            int down = (y + 1 < height) ? y + 1 : y - 1;
            const u8 *a = src + up   * pitch;
            const u8 *b = src + down * pitch;

            for (int x = 0; x < width; x++)
                out[x] = (u8)((a[x] + b[x] + 1) >> 1);   /* +1 為四捨五入 */
        }
    }
}
```

- 對同一張交錯式影格各呼叫一次 `parity = 0` 與 `parity = 1`，就得到兩張輸出，幀率因此加倍（例如 30 fps 變 60 fps）。
- 實務上 Adaptive 去交錯會再加入動態偵測，這個範例只做最簡單的線性內插。

## 相關主題：漸進式解碼更新（GDR）

「漸進式影格」不要和 [[Gradual_Decoder_Refresh]]（漸進式解碼更新）混淆：後者是把 intra 區塊分散到連續多個影格以平穩位元率，與掃描方式無關。相關概念還有 [[Instantaneous_Decoder-Refresh_Frame]] 與 [[GOP_pattern]]。

## 英文與日文小筆記

| 中文 | 英文 | 日文 |
|---|---|---|
| 漸進式掃描 | progressive scan | プログレッシブ走査 / 順次走査 |
| 交錯式掃描 | interlaced scan | インターレース走査 / 飛び越し走査 |
| 圖場 | field | フィールド |
| 影格 | frame | フレーム |
| 去交錯 | deinterlace | デインターレース |
| 梳狀瑕疵 | combing artifact | コーミングノイズ |

- *progressive scan* 指掃描方式，*progressive frame* 指影格屬性，口語常混用，但嚴格來說不同。
- 英文動詞用法：「to deinterlace a video」，被動為「the video is interlaced」。
