---
title: DeepStream 7.1 Troubleshooting
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_troubleshooting.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream 7.1 疑難排解：版本遷移、推論、效能調校 13 項、Tracker、Triton、雜項錯誤與 Graph Composer 問題對照解法。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/Troubleshooting
tags:
  - DeepStream
  - deepstream-7.1
  - Troubleshooting
  - 效能調校
---

# DeepStream 7.1 Troubleshooting

> 找不到答案時，到 NVIDIA DeepStream 開發者論壇發問。

## 一、版本遷移

| 問題 | 解法 |
|------|------|
| 從 DS 6.0 升級到 7.1 | dGPU：在 `/opt/nvidia/deepstream/deepstream/uninstall.sh` 設 `PREV_DS_VER=6.0` 後 `sudo ./uninstall.sh`；Jetson：重新燒錄最新 JetPack |

## 二、推論

| 問題 | 解法 |
|------|------|
| 換神經網路後應用無法執行 | 同步修改 app 設定檔對應 `[GIE]` 群組與 nvinfer 設定檔的網路參數；**不要沿用舊 engine 檔** |

## 三、效能（應用執行過慢）

**Jetson 先做**：
```bash
sudo nvpmodel -m 0
sudo jetson_clocks
```

**通用檢查清單**：

| # | 動作 |
|---|------|
| 1 | 量測各插件延遲：`export NVDS_ENABLE_LATENCY_MEASUREMENT=1`；元件層級：`export NVDS_ENABLE_COMPONENT_LATENCY_MEASUREMENT=1` |
| 2 | （dGPU）GPU 插在**頻寬最大的 PCIe 槽** |
| 3 | `[streammux]` `batched-push-timeout` 設為 `1/max_fps` |
| 4 | `[streammux]` `width` / `height` 設為串流原始解析度（避免多餘縮放） |
| 5 | RTSP 輸入：`[streammux] live-source=1`，所有 `[sink#] sync=0` |
| 6 | 次級推論：調大 `[secondary-gie#] batch-size` |
| 7 | （Jetson）改用 `Gst-nvdrmvideosink` 取代 `Gst-nv3dsink` |
| 8 | GPU 是瓶頸：調大 `[primary-gie]` 或 nvinfer 的 `interval` |
| 9 | 元件缺 buffer：調大 `[source#]` 或 `nvv4l2decoder` 的 `num-extra-surfaces` |
| 10 | Docker / console 執行 FPS 低：`[sink0] qos=0` |
| 11 | RTSP 抖動掉封包：調大 `[source*] latency`，或在 `deepstream_source_bin.c` 關閉 `drop-on-latency`（皆可能累積延遲） |
| 12 | （Jetson）GPU 未滿載：nvinfer 設 `scaling-compute-hw=1` |
| 13 | （dGPU）`nvv4l2decoder cudadec-memtype=0` 輸出到 device memory |

## 四、Tracker

| 問題 | 解法 |
|------|------|
| BBox 閃爍 | `interval=0`：調高 `minTrackerConfidence`；`interval>0`：未推論幀本來就不輸出 → 啟用 past-frame data 並以自訂模組合併即時與過去幀 meta |
| 附近沒物件仍頻繁換 ID | 調低 `minTrackerConfidence`（如 0.5）；依實際運動調整 state estimator，除錯時可先關閉 |
| 頻繁切換到附近物件的 ID | 調高 `minMatchingScore4SizeSimilarity`、`minMatchingScore4Iou`、`minMatchingScore4VisualSimilarity` |
| 「TAO model file does not exist」（NvDCF_accuracy / NvDeepSORT 設定） | 依 `sources/tracker_ReID/README` 準備 Re-ID 模型 |
| Jetson 升級 TRT 後 ONNX / explicit batch 網路失敗（no optimization profile） | 從 `sources/libs/nvdsinfer` 重新編譯 `libnvds_infer.so`（TensorRT ABI 變更） |
| 「Unable to acquire a user meta buffer」 | `user-meta-pool-size` 從預設 32 調到 64 以上 |

## 五、Triton

| 問題 | 解法 |
|------|------|
| nvinferserver 載入失敗（缺 `libtrtserver.so`） | 不用 Triton 可忽略；否則：(1) 改用 deepstream-triton 容器；(2) dGPU 自行編譯 Triton server 並修正動態連結；(3) Jetson 依 `samples/configs/deepstream-app-triton/README` |
| TensorFlow 模型 OOM / CUDA_ERROR_OUT_OF_MEMORY | 調整設定檔 `tf_gpu_memory_fraction` |

## 六、雜項錯誤

| 問題 | 解法 |
|------|------|
| `NvDsBatchMeta not found for input buffer` | 管線加入 `nvstreammux`（DS 4.0 起必要） |
| 參考應用無法啟動 / 插件載入失敗 | `rm -rf ${HOME}/.cache/gstreamer-1.0` → `gst-inspect-1.0` 看警告 → `ldd <plugin>.so` 找缺少的相依 |
| 超過 100 路串流出錯（`gst_poll_write_control` assertion） | 啟動前 `ulimit -Sn 4096` |
| 有 muxer + tiler 時移除所有來源後 crash | 在 tiler sink pad 加 probe，丟棄 `num_frames_in_batch == 0` 的 buffer |
| Jetson RGB 管線失敗（DS 6.1 起） | `nvvideoconvert compute-hw=GPU` |
| Jetson UYVP 管線失敗 | `nvvideoconvert nvbuf-memory-type=nvbuf-mem-cuda-device compute-hw=GPU`；dGPU 則移除 `nvegltransform` |
| 長時間播放 mp4/mkv 記憶體持續成長 | GStreamer baseparse bug（GitLab #468，RTSP 不受影響）：套 `gstbaseparse.c` 修補（`!key` 時略過 index entry）重編 `libgstbase` 替換（先備份） |
| RTSP 輸出出現舊畫面 | 改 `rtsp-port`（如 8660）與 `udp-port`（如 5500） |
| VLC 播 RTSP 卡頓 | `vlc --rtsp-tcp rtsp://...` |
| Docker 無 DISPLAY 時插件失敗（No EGL Display） | 要顯示：`export DISPLAY=:0` 並在主機 `xhost +`；不顯示：`unset DISPLAY` 或不傳入容器 |
| 安裝驅動時「nvidia-drm already loaded」 | 先依原安裝方式（runfile / deb）解除安裝舊驅動 |
| Jetson「No cameras available」 | `sudo python /opt/nvidia/jetson-io/jetson-io.py` 啟用 CSI 接頭與相機模組後重開機 |
| Jetson「Failed in mem copy」/「cuGraphicsEGLRegisterImage failed : 700」 | 使用 `nvbuf-mem-surface-array` 時，`nvvideoconvert copy-hw=2`（VIC） |

## 七、Graph Composer

| 問題 | 解法 |
|------|------|
| 註冊 extension 後元件不出現 | `registry extn info -n <extn>` 確認是否在 extension 內，若無在 `GXF_EXT_FACTORY` 區塊加 `GXF_EXT_FACTORY_ADD()`；`registry comp info -t <type>` 檢查是否被判為 abstract |
| 元件被註冊成 abstract | 實作缺少的純虛擬函式（宣告一個物件 `MyComponentType comp;` 讓編譯器列出） |
| 執行 graph 出現「No system specified. Nothing to do」 | graph 中加入 `NvDsScheduler` 元件 |

## 相關筆記

- [[DS710-TS-02-FAQ]] — 常見問題
- [[DS710-PG-Gst-nvtracker]] — Tracker 參數
- [[DS800-Troubleshooting]] — DS 8.0 版本（可對照）
