---
title: DeepStream 6.4 Sample Apps 原始碼解析索引
source:
author:
published:
created: 2026-12-12
description: v6.4/samples/ 資料夾索引：DeepStream 6.4 官方 C/C++ sample_apps 全部31支逐支原始碼解析筆記清單（已全數完成，較v7.1少3dLidarSensorFusion）。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - index
---

# DeepStream 6.4 Sample Apps 原始碼解析索引

> 與 `guide/Samples/`（官方文件導覽）不同，本資料夾是針對 `sources/apps/sample_apps/` 下每一支 C/C++ 範例程式的**逐支原始碼解析**（讀原始碼、拆解程式邏輯）。官方 SDK 全部 31 支 sample app 已全數解析完成（其中 2 支為已棄用、僅存 README 指向外部 repo 的空殼範例）。相較 [[v7.1/samples/_index|v7.1 版本]]的 33 支，6.4 少了 `deepstream-3d-lidar-sensor-fusion`（DS 7.0+ 才新增的功能，6.4 無對應目錄）。多數筆記採「對照 v7.1 既有分析、核對實際 6.4 原始碼確認邏輯一致後改編版本/路徑/連結」的策略產生，並於 test1~4、testsr 等範例實際讀取 6.4 原始碼逐一核對過。

| 編號 | 筆記 | 內容 |
|------|------|------|
| 01 | [[DS640-SRC-01-Test1]] | 最簡單單路管線：filesrc→解碼→PGIE→OSD |
| 02 | [[DS640-SRC-02-Test2]] | +Tracker + 雙 SGIE，手動 GKeyFile 解析 tracker 設定 |
| 03 | [[DS640-SRC-03-Test3]] | 多路 URI 來源、Ghost Pad、nvmultistreamtiler、PERF_MODE |
| 04 | [[DS640-SRC-04-Test4]] | nvmsgconv/nvmsgbroker 雲端訊息、tee分流、EventMsgMeta copy/free、物件JPEG編碼 |
| 05 | [[DS640-SRC-05-TestSR]] | gst-nvdssr Smart Record 實戰、雙tee（含框/不含框）錄影 |
| 06 | [[DS640-SRC-06-AppsrcTest]] | appsrc 手動餵料（need-data/enough-data）、appsink取Metadata |
| 07 | [[DS640-SRC-07-AppsrcCudaTest]] | 手動建構 NvBufSurface，CUDA device memory 直接餵 appsrc |
| 08 | [[DS640-SRC-08-ImageDecodeTest]] | jpegparse+nvv4l2decoder(mjpeg) 靜態圖片批次推論 |
| 09 | [[DS640-SRC-09-ImageMetaTest]] | NvDsObjEncCtx 整幀/物件裁切JPEG編碼、多GPU gpu-id傳遞 |
| 10 | [[DS640-SRC-10-DewarperTest]] | nvdewarper 魚眼校正、num-surfaces-per-frame展開批次 |
| 11 | [[DS640-SRC-11-GstMetadataTest]] | streammux前掛載自訂Metadata，transform_func轉nvds User Meta |
| 12 | [[DS640-SRC-12-NvofTest]] | 多來源 nvof/nvofvisual 光流，動態tiler排列 |
| 13 | [[DS640-SRC-13-OpencvTest]] | dsexample+OpenCV 高斯模糊，CPU/GPU pinned memory |
| 14 | [[DS640-SRC-14-UserMetadataTest]] | streammux後 NvDsUserMeta acquire/release 2函式模式 |
| 15 | [[DS640-SRC-15-SegmentationTest]] | 已棄用，README指向 deepstream_tao_apps/tao_segmentation |
| 16 | [[DS640-SRC-16-NvdsanalyticsTest]] | nvtracker+nvdsanalytics，ROI/LineCrossing/Direction/Overcrowding |
| 17 | [[DS640-SRC-17-PreprocessTest]] | nvdspreprocess 自訂ROI張量，input-tensor-meta |
| 18 | [[DS640-SRC-18-InferTensorMetaTest]] | output-tensor-meta手動解析+DBSCAN聚類 |
| 19 | [[DS640-SRC-19-MrcnnTest]] | 已棄用（6.4目錄名deepstream-mrcnn-app），README指向 deepstream_tao_apps/tao_detection |
| 20 | [[DS640-SRC-20-AudioApp]] | apps-common設定檔驅動架構、NvDsAudioFrameMeta、SONYC音訊分類 |
| 21 | [[DS640-SRC-21-AvsyncApp]] | audiomixer混音、nvdsasr(Riva)語音辨識、RTSP/RTMP輸出 |
| 22 | [[DS640-SRC-22-CanOrientationApp]] | ds3d Context C API封裝、工業罐頭旋轉角度偵測、Basler相機 |
| 23 | [[DS640-SRC-23-UcxTest]] | ucxserversink/ucxclientsrc，RDMA跨主機傳輸影音+序列化Meta |
| 24 | [[DS640-SRC-24-DeepstreamApp]] | 官方參考應用，apps-common元件總覽，Tiled Display互動放大 |
| 25 | [[DS640-SRC-25-Test5]] | nvmsgconv/nvmsgbroker完整IoT、extMsg自訂欄位、UTC檔名解析 |
| 26 | [[DS640-SRC-26-NmosApp]] | AMWA NMOS廣電IP控制平面，nvdsudpsrc/sink SMPTE ST 2110 |
| 27 | [[DS640-SRC-27-MultigpuNvlinkTest]] | gst-nvdsxfer模擬NVLINK跨GPU資料搬移 |
| 28 | [[DS640-SRC-28-ServerApp]] | nvmultiurisrcbin內建REST API，執行期動態增減串流/ROI/解碼參數 |
| 29 | [[DS640-SRC-29-TransferLearningApp]] | 信心值區間篩選+Producer/Consumer非同步落盤，CSV/JSON/KITTI標註 |
| 30 | [[DS640-SRC-30-LidarInferenceApp]] | ds3d dataloader/datafilter/datarender三段式，PointPillars光達偵測 |
| 31 | [[DS640-SRC-31-3dActionRecognition]] | nvdspreprocess時序批次，3D/2D TAO動作辨識，手動argmax分類 |
| 32 | [[DS640-SRC-32-3dDepthCamera]] | RealSense深度相機，depth2point轉3D點雲，GLES點雲渲染 |

> 註：編號跳號至 32（無 33）是沿用 v7.1 的編號對應關係，v7.1 的第 33 篇（3dLidarSensorFusion）在 6.4 無對應項目。
