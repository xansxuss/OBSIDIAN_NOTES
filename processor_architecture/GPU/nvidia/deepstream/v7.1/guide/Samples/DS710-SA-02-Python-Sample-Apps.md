---
title: DeepStream 7.1 Python Sample Apps and Bindings Source Details
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Python_Sample_Apps.html
author: NVIDIA
published:
created: 2026-11-23
description: deepstream_python_apps（pyds）範例 19 個、binding 安裝需求與 Python 存取 metadata 的記憶體管理規則。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/Samples
tags:
  - DeepStream
  - deepstream-7.1
  - pyds
  - Python
---

# DeepStream 7.1 Python Sample Apps and Bindings Source Details

> 這是**傳統 pyds binding**（GStreamer Python + pyds）。DS 7.1 另有 pyservicemaker（Alpha），見 [[DS710-SM-03-Python-Overview]]。新版文件已將 pyds 標為 deprecated。

## 一、範例（`NVIDIA-AI-IOT/deepstream_python_apps` 下）

| 範例 | 路徑 | 重點 |
|------|------|------|
| test1 | `apps/deepstream-test1` | 單路：解碼 → mux → 主偵測 → OSD → 顯示 |
| test2 | `apps/deepstream-test2` | + tracker + 次級分類 |
| test3 | `apps/deepstream-test3` | uridecodebin 多來源 |
| test4 | `apps/deepstream-test4` | msgconv / broker、事件 meta、自訂 copy/free |
| USB 攝影機 | `apps/deepstream-test1-usbcam` | test1 改 USB 輸入 |
| RTSP 輸出 | `apps/deepstream-test1-rtsp-out` | 結果以 RTSP 推流 |
| 影像資料存取 | `apps/deepstream-imagedata-multistream` | 幀轉 NumPy、OpenCV 標註存檔 |
| SSD 解析 | `apps/deepstream-ssd-parser` | Triton SSD 自訂後處理、輸出 MP4 |
| 光流 | `apps/deepstream-opticalflow` | 光流 meta 轉 NumPy、OpenCV 視覺化 |
| 分割 | `apps/deepstream-segmentation` | 分割遮罩轉 NumPy |
| 分析 | `apps/deepstream-nvdsanalytics` | 讀取 nvdsanalytics meta |
| 執行期增減來源 | `apps/runtime_source_add_delete` | 動態新增 / 移除輸入 |
| 人臉遮蔽 | `apps/deepstream-imagedata-multistream-redaction` | 存取影像資料做人臉遮蔽 |
| RTSP 進出 | `apps/deepstream-rtsp-in-rtsp-out` | 多路 RTSP 輸入 + RTSP 輸出 |
| 前處理 | `apps/deepstream-preprocess-test` | nvdspreprocess ROI |
| Demux | `apps/deepstream-demux-multi-in-multi-out` | nvstreamdemux 拆路 |
| CuPy | `apps/deepstream-imagedata-multistream-cupy` | GPU buffer 以 CuPy 陣列原地修改 |
| Segmask | `apps/deepstream-segmask` | 取 mask 參數後縮放二值化 |
| 自訂 binding | `apps/deepstream-custom-binding-test` | 以 NvDsUserMeta 掛自訂 Python 結構 |

## 二、Binding 安裝

| 需求 | 版本 |
|------|------|
| OS | Ubuntu 22.04 |
| DeepStream | 7.0 以上 |
| Python | 3.10 |
| Gst Python | v1.20.3 |

```bash
cd /opt/nvidia/deepstream/deepstream/sources
git clone https://github.com/NVIDIA-AI-IOT/deepstream_python_apps
# 依 bindings/README 安裝對應版本 pyds wheel，再依各 app README 執行
```

## 三、Python 存取 metadata 規則

| 主題 | 規則 |
|------|------|
| 所有權 | GC 看不到 C/C++ 參照 → Python 以**參照**存取 metadata，不取得所有權 |
| 配置 | 用 `pyds.alloc_nvds_event_msg_meta()` 等 allocator（不要用 Python 建構子），記憶體才能留給下游 C 程式 |
| 字串 | 寫入字串會配置 C 端 buffer；讀取得到位址 → 用 `pyds.get_string()`；`NvOSD_TextParams.display_text` 重新指派時自動釋放 |
| 轉型 | GList 節點用 `cast()`，例 `pyds.NvDsFrameMeta.cast(l_frame.data)`；`glist_get_*` 已棄用 |
| 自訂 user meta | 需註冊 `pyds.set_user_copyfunc` / `pyds.set_user_releasefunc` |
| 結束清理 | 退出前呼叫 `pyds.unset_callback_funcs()` |
| callback 限制 | 每個應用只支援一組 callback，以最後註冊者為準 |
| 效能 | 部分操作（`NvOSD_ColorParams.set()`、`generate_ts_rfc3339`）在 C 端執行（實驗性） |
| 影像資料 | `pyds.get_nvds_buf_surface()` 取得 NumPy 陣列 |

### 典型 probe

```python
import pyds
from gi.repository import Gst

def osd_sink_pad_buffer_probe(pad, info, u_data):
    gst_buffer = info.get_buffer()
    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    l_frame = batch_meta.frame_meta_list
    while l_frame is not None:
        frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            obj = pyds.NvDsObjectMeta.cast(l_obj.data)
            print(frame_meta.frame_num, obj.class_id, obj.confidence)
            l_obj = l_obj.next
        l_frame = l_frame.next
    return Gst.PadProbeReturn.OK
```

## 相關筆記

- [[DS710-PG-01-MetaData]] — metadata 結構
- [[DS800-Samples-Python]] — DS 8.0 版本
