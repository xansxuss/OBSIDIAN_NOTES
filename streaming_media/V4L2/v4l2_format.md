---
title: V4L2 struct v4l2_format 結構解析
source: linux/videodev2.h
author:
published:
created: 2026-10-06
description: 說明 V4L2 的 v4l2_format 以 type 標籤決定 union 成員的設計，以及單平面與多平面格式的設定流程與注意事項。
categorization: streaming_media/V4L2
tags:
  - V4L2
  - Linux-kernel
  - video-capture
  - ioctl
  - C
  - tagged-union
  - multiplanar
---

# V4L2 `struct v4l2_format`

> 建議存放路徑：`streaming_media/V4L2/`
> 相關筆記：[[V4L2]]、[[FFmpeg]]、[[NvVideoDecoder]]、[[NvVideoEncoder]]、[[Memory_Alignment]]、[[NV12]]、[[Pixel_Payload_YUV_Data]]

## 1. 用途

- 定義於 `<linux/videodev2.h>`，用來描述**資料流格式**（解析度、像素格式、緩衝區大小等）。
- 搭配三個 ioctl 使用：
  - `VIDIOC_G_FMT`：查詢目前格式
  - `VIDIOC_S_FMT`：設定格式（driver 可能調整數值）
  - `VIDIOC_TRY_FMT`：只試探，不真的改變 driver 狀態

## 2. 核心設計：tagged union

```c
struct v4l2_format {
    __u32 type;              // 標籤：enum v4l2_buf_type
    union {
        struct v4l2_pix_format        pix;      // VIDEO_CAPTURE
        struct v4l2_pix_format_mplane pix_mp;   // VIDEO_CAPTURE_MPLANE
        struct v4l2_window            win;      // VIDEO_OVERLAY
        struct v4l2_vbi_format        vbi;      // VBI_CAPTURE
        struct v4l2_sliced_vbi_format sliced;   // SLICED_VBI_CAPTURE
        struct v4l2_sdr_format        sdr;      // SDR_CAPTURE
        struct v4l2_meta_format       meta;     // META_CAPTURE
        __u8 raw_data[200];                     // user-defined
    } fmt;
};
```

- `type` 是標籤，`fmt` 是 union，**同一時間只有一個成員有效**。
- `type` 設錯，driver 會用錯誤的成員解讀資料。
- `raw_data[200]`：預留擴充空間，並**固定 union 大小**，讓 ioctl 編號與 ABI 不因新增成員而改變。

### type 與成員對照表

| `type` | 使用成員 | 用途 |
|---|---|---|
| `V4L2_BUF_TYPE_VIDEO_CAPTURE` | `fmt.pix` | 一般攝影機擷取（單平面） |
| `V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE` | `fmt.pix_mp` | 多平面擷取（如 NV12 的 Y 與 UV 分開） |
| `V4L2_BUF_TYPE_VIDEO_OUTPUT` / `_MPLANE` | `pix` / `pix_mp` | 輸出端（硬體解碼器輸入、編碼器輸出） |
| `V4L2_BUF_TYPE_VIDEO_OVERLAY` | `win` | 影像疊加 |
| `V4L2_BUF_TYPE_VBI_CAPTURE` | `vbi` | 原始 VBI |
| `V4L2_BUF_TYPE_SLICED_VBI_CAPTURE` | `sliced` | 切片 VBI |
| `V4L2_BUF_TYPE_SDR_CAPTURE` | `sdr` | 軟體無線電 |
| `V4L2_BUF_TYPE_META_CAPTURE` | `meta` | 中繼資料 |

## 3. 常用成員（簡化）

```c
struct v4l2_pix_format {            // 單平面
    __u32 width;                    // 寬（像素）
    __u32 height;                   // 高（像素）
    __u32 pixelformat;              // FourCC：V4L2_PIX_FMT_YUYV、V4L2_PIX_FMT_NV12 ...
    __u32 field;                    // 掃描方式（逐行/交錯）
    __u32 bytesperline;             // 每列位元組數（含 padding/stride）
    __u32 sizeimage;                // 整張影像所需緩衝區大小
    __u32 colorspace;               // 色彩空間
};

struct v4l2_pix_format_mplane {     // 多平面
    __u32 width;
    __u32 height;
    __u32 pixelformat;
    __u32 field;
    __u32 colorspace;
    struct v4l2_plane_pix_format plane_fmt[VIDEO_MAX_PLANES]; // 每個 plane 各自的 sizeimage / bytesperline
    __u8  num_planes;               // 實際使用的 plane 數
};
```

- **單平面 vs 多平面**：`pix` 整張影像共用一組 `sizeimage` / `bytesperline`；`pix_mp` 則是每個 plane 各一組，要用 `plane_fmt[i]` 取得。

## 4. 範例：先試多平面，失敗退回單平面

```c
#include <errno.h>
#include <linux/videodev2.h>   // v4l2_format 等定義
#include <sys/ioctl.h>         // ioctl()

/* 包一層 ioctl，被訊號中斷（EINTR）時自動重試 */
static int xioctl(int fd, unsigned long req, void *arg)
{
    int r;
    do {
        r = ioctl(fd, req, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

/* 自製 memset，不依賴 <string.h>，用來把結構清零 */
static void zero_mem(void *p, unsigned long n)
{
    unsigned char *b = (unsigned char *)p;
    while (n--) *b++ = 0;
}

/*
 * 設定擷取格式。
 * 回傳 1：多平面；0：單平面；-1：失敗。
 * driver 可能調整要求的值，所以設定後要檢查回傳的結構。
 */
int set_capture_format(int fd, unsigned w, unsigned h, unsigned fourcc)
{
    struct v4l2_format fmt;

    /* ---- 先嘗試多平面 ---- */
    zero_mem(&fmt, sizeof(fmt));                       // 保留欄位必須為 0
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;     // 先設 type 再存取對應成員
    fmt.fmt.pix_mp.width       = w;
    fmt.fmt.pix_mp.height      = h;
    fmt.fmt.pix_mp.pixelformat = fourcc;
    fmt.fmt.pix_mp.field       = V4L2_FIELD_NONE;      // 逐行掃描

    if (xioctl(fd, VIDIOC_S_FMT, &fmt) == 0) {
        /* S_FMT 成功後，fmt 內是 driver 實際採用的值 */
        for (int i = 0; i < fmt.fmt.pix_mp.num_planes; i++) {
            /* 每個 plane 的大小與 stride 都要記下，之後配置緩衝區用 */
            unsigned sz = fmt.fmt.pix_mp.plane_fmt[i].sizeimage;
            unsigned bp = fmt.fmt.pix_mp.plane_fmt[i].bytesperline;
            (void)sz; (void)bp;
        }
        return 1;
    }

    /* ---- 退回單平面 ---- */
    zero_mem(&fmt, sizeof(fmt));
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width       = w;
    fmt.fmt.pix.height      = h;
    fmt.fmt.pix.pixelformat = fourcc;
    fmt.fmt.pix.field       = V4L2_FIELD_NONE;

    if (xioctl(fd, VIDIOC_S_FMT, &fmt) == 0) {
        /* 單平面直接用 sizeimage 配置整塊緩衝區 */
        return 0;
    }
    return -1;
}
```

## 5. 實務陷阱

1. **一定要先清零**：union 內有保留欄位，殘留垃圾值可能導致 `EINVAL`。
2. **先設 `type` 再填成員**：`type` 決定 driver 如何解讀 union。
3. **`S_FMT` 不保證照單全收**：driver 會調整成最接近的支援值（例如寬度對齊 16），要看回傳後的 `fmt`；只想試探用 `VIDIOC_TRY_FMT`。
4. **`bytesperline` ≠ `width × bytes_per_pixel`**：硬體常有對齊（stride），走行時必須用 `bytesperline`，參見 [[Memory_Alignment]]。
5. **ioctl 編號與結構大小綁定**：`VIDIOC_S_FMT` 的編號由 `sizeof(struct v4l2_format)` 編碼；`v4l2_window` 含指標，64 位元下整個結構為 8 位元組對齊，這是 32 位元程式跑在 64 位元 kernel 需要 compat ioctl 的原因之一。

## 6. 後續可延伸

- [ ] `REQBUFS` / `QBUF` / `DQBUF` / `mmap` 完整擷取流程
- [ ] 多平面格式（NV12 等）的記憶體排列與 stride 計算
- [ ] 硬體編解碼器 `OUTPUT` / `CAPTURE` 兩個 queue 的格式協商流程（見 [[NvV4l2ElementPlane]]）
