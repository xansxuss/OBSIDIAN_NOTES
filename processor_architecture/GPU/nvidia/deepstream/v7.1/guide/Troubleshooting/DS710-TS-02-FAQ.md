---
title: DeepStream 7.1 Frequently Asked Questions
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_FAQ.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream 7.1 常見問題 88 項：一般、記憶體類型、RTSP/NTP、效能瓶頸、Smart Record 與 Triton 設定。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/Troubleshooting
tags:
  - DeepStream
  - deepstream-7.1
  - FAQ
  - Triton
  - SmartRecord
---

# DeepStream 7.1 Frequently Asked Questions

## 一、一般問題

### 安裝 / 環境

| # | 問題 | 答案 |
|---|------|------|
| 1 | 解除安裝 | dGPU：DS ≤3.0 手動 `rm` 舊路徑；DS 4.0+ 在 `uninstall.sh` 設 `PREV_DS_VER=4.0` 後 sudo 執行。Jetson：重燒 JetPack |
| 2 | 支援輸入串流 | H.264、H.265、JPEG、MJPEG |
| 3 | dGPU 解碼吞吐量 | 見 NVIDIA Video Codec SDK 頁面 |
| 4 | 除錯模式 | `deepstream-app -c <cfg> --gst-debug=<level>`；SSH（PuTTY）X11 forwarding 不可用 |
| 5 | 範例位置 | 程式：`<DS>/sources/apps/sample_apps/`；設定：`<DS>/samples/configs/deepstream-app` |
| 6 | 確認 CUDA | `nvcc --version` |
| 10 | 官方 Docker | NGC `nvidia:deepstream`（dGPU）、`nvidia:deepstream-l4t`（Jetson）；Docker 不支援 `nvdrmvideosink` |
| 11 | 自建 Docker | 以 DS 映像為 base 加層；自訂 Triton base：`compose.py --backend tensorrt --backend onnxruntime --repoagent checksum` 後 `FROM tritonserver:latest` |
| 12 | VNC / X11 | 檢查 `DISPLAY`、先啟動 X；或改 sink type 1/3（fake/file）、Tesla 卡用 type 4（RTSP）、或虛擬顯示 |
| 21 | Jetson 容器內產生 engine 失敗 | TRT 10.3 bug（10.5 修正）：容器內裝 TRT 10.5，或在實機產生 engine 再複製 |
| 22 | RTSP 到 EOS 卡住 | rtpjitterbuffer 問題：安裝相依後執行 `update_rtpmanager.sh` |
| 23 | GLib `pthread_setspecific` 錯誤 | Ubuntu 22.04 預設 glib 2.0~2.72 bug → 升級 glib ≥ 2.76 |
| 24 | 編譯出現「CUDA_VER is not set」 | `export CUDA_VER=12.6` 後 `sudo -E make` |
| 52 | 「cannot allocate memory in static TLS block」 | `export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1` |
| 54 | 升級 GStreamer（如 1.22.6） | 裝 meson/ninja 等相依 → `apt-get remove *gstreamer*` → clone、checkout 版本 → `meson build --prefix=/usr && ninja -C build && ninja install` |
| 55/56 | 容器內「No decoder available for audio/mpeg」、libav 警告 | 容器內執行 `user_additional_install.sh` |
| 57 | T4 上 libEGL DRI3/DRI2 警告 | 無害 |
| 59 | Jetson Triton「built for driver 560.28」 | 無害 |
| 60 | x86「PTX was compiled with an unsupported toolchain」 | 僅資料中心 GPU：`apt-get install cuda-compat-12-x` 並加入 `LD_LIBRARY_PATH=/usr/local/cuda/compat` |
| 61 | 「Could not get EGL display connection」 | 有螢幕 `export DISPLAY=:0`；無螢幕 `unset DISPLAY` |
| 62 | SBSA / GH100 EGLSink error 219 | 不支援 nveglglessink，改 `nv3dsink` |
| 63 | DS 7.1 dGPU ARM 參考應用 segfault | 已知限制，依安裝指南 workaround 讓 nv3dsink 可用 |

### 效能 / 量測

| # | 問題 | 答案 |
|---|------|------|
| 7 | console FPS 怎麼看 | 第一個數字：每路 5 秒平均；括號：整體平均；間隔由 `perf-measurement-interval-sec` 決定 |
| 15 | Profiling | NVIDIA Nsight Systems |
| 16 | dGPU GPU/記憶體用量 | `nvidia-smi` / `nvidia-settings` |
| 19 | AGX Orin 迴圈執行 FPS 低 | 初始載入 CPU 競爭使 decodebin 掉幀 → `[sink0] qos=0` |
| 37 | 即時攝影機掉 buffer、輸出抖動 | mux `live-source=1`；sink `sync=0 qos=0` |
| 41 | Jetson 螢幕閒置後 FPS 下降 | GNOME：`gsettings set org.gnome.desktop.session idle-delay 0` 等；純 X：`xset s off; xset s noblank; xset -dpms` |
| 50 | 最多幾路 | 只受記憶體、解碼、運算能力限制 |
| 51 | 找瓶頸 | dGPU：`nvidia-smi dmon`、溫度功耗、`htop`；Jetson：`sudo tegrastats` |
| 53 | 用開源元件量延遲 | 在 decoder sink pad 與 sink 的 sink pad 加 probe 取時間差 |
| 58 | Hopper/Ampere/Ada 跑 200+ 路（僅測試） | 停 display-manager、卸載 nvidia_drm/modeset、以 `NVreg_RegistryDwords` 重新載入 nvidia |
| 65 | NVTX profiling | `nsys-ui` → 目標 `deepstream-app -c <cfg>` → 勾選 Collect NVTX trace |

### 1080p 記憶體用量（#17）

| batch | 解碼 | nvinfer |
|-------|------|---------|
| 1 | 32 MB | 333 MB |
| 2 | 64 MB | 341 MB |
| 4 | 128 MB | 359 MB |
| 8 | 256 MB | 391 MB |
| 16 | 512 MB | 457 MB |

nvstreammux：解析度一致時 0 MB；不一致時 `buffers × 1.5 × W × H × 不一致路數`（buffers = 4）。

### RTSP / 時間戳記

| # | 問題 | 答案 |
|---|------|------|
| 9 | 輸出 RTSP | 啟用 RTSP sink（如 `[sink2] enable=1`），程式會印出 URL；VLC 用 `--rtsp-tcp` |
| 28 | 降低 RTSP FPS 抖動 | `sysctl -w net.core.rmem_max=52428800`；`[source] udp-buffer-size=2000000 latency=1000 rtsp-reconnect-interval-sec=30`；test5 用 `--no-force-tcp` |
| 32 | 取得 NTP 時間戳記 | nvstreammux `attach-sys-ts=FALSE` |
| 33 | NTP 時間戳記為 0 | RTCP sender report 沒有 NTP 資料，用 Wireshark 確認 |
| 36 | H.265 RTSP `gstrtph265depay` assertion | payload < 4 bytes 的損壞封包 → 套用論壇修補函式庫 |
| 38 | uridecodebin RTSP「No Sources found at the input of muxer」 | uridecodebin 與 nvstreammux 之間加 `queue` |

### 管線 / 插件行為

| # | 問題 | 答案 |
|---|------|------|
| 13 | nvof「Device Does NOT support Optical Flow」 | 僅 AGX Orin、Orin NX 與 Turing 以後 GPU |
| 14 | 為何必須 nvstreammux | 負責批次化並建立 `NvDsBatchMeta`，下游插件依賴它 |
| 18 | Orin Nano 編碼失敗 | Orin Nano **沒有硬體編碼器**，改用軟體編碼 |
| 20 | Jetson USB 設定檔「incorrect camera parameters」 | `nvdrmvideosink` 不能與 Xorg 並存，見 README 第 3 點 |
| 25 | 範例 gst 管線 | `nvv4l2decoder → nvstreammux → nvinfer → nvtracker → nvinfer → nvmultistreamtiler → nvdsosd → nveglglessink`（Jetson `nv3dsink`） |
| 26/27 | dewarper 校正參數 | `focal-length`（fx,fy）、`src-x0`/`src-y0`（cx,cy）；透視 k0..k4 ↔ OpenCV (k1,k2,k3,p1,p2)；魚眼 k0..k3 ↔ (k1..k4)；也可由 EXIF 推算 |
| 30 | 10-bit 支援 | 解碼支援 P010_10LE / I420_12LE；Y444_10/12LE 僅 x86；多數元件需 8-bit → 用 nvvideoconvert 轉換 |
| 31 | mux vs nvinfer batch-size | mux：一個 buffer 合幾幀；nvinfer：一次推論幾幀（primary）/ 幾物件（secondary）；mux 設為來源數或 PGIE batch-size |
| 34 | 信心值顯示 -0.1 | Group Rectangles 分群不保留信心；只被追蹤未被偵測的物件為 -0.1 |
| 35 | 使用 OSS TensorRT 插件 | `export LD_PRELOAD=/path/to/oss/libnvinfer_plugin.so` |
| 39 | v4l2src 只有 15 FPS | 調整曝光：`v4l2-ctl --set-ctrl=exposure_auto=1`、`exposure_absolute=300` |
| 40 | Jetson multifilesrc JPEG 輸出都一樣 | `nvv4l2decoder mjpeg=1` |
| 42 | 用 nvstreamdemux 拆路 | `d.src_N ! queue ! ...`，未用的 pad 可不接 |
| 43 | 「ip_surf 0 muxer 3」記憶體不一致 | 來源與 mux 記憶體類型要一致（或讓 mux 縮放） |
| 44 | SGIE 如何裁切縮放 | 依 PGIE BBox 從批次 buffer 裁切，一步完成縮放與色彩轉換 |
| 45 | 從 GstBuffer 存幀 | `gst_buffer_map` → 轉 `NvBufSurface*` → `gst_buffer_unmap`；參考 `gst_dsexample_transform_ip()` |
| 48 | cudaMalloc 記憶體給 NvBufSurfTransform 影像扭曲 | 用 `NvBufSurfaceCreate`，或 pitch 為 32 倍數、每 plane 128-byte 對齊 |
| 49 | Jetson 小於 16×16 轉換失敗 | VIC 硬體最小限制 |
| 64 | `outputReidTensor: 1` 出現 GPUassert | `maxTargetsPerStream` 需大於所有串流物件總數 |

### 記憶體類型（#46、#47）

| 類型 | dGPU | Jetson |
|------|:---:|:---:|
| `NVBUF_MEM_DEFAULT` | ✅（CUDA device） | ✅（surface array） |
| `NVBUF_MEM_CUDA_PINNED` | ✅ | ✅ |
| `NVBUF_MEM_CUDA_DEVICE` | ✅ | ✅ |
| `NVBUF_MEM_CUDA_UNIFIED` | ✅ | ❌ |
| `NVBUF_MEM_SURFACE_ARRAY` | ❌ | ✅ |
| `NVBUF_MEM_HANDLE` | ❌ | 內部用 |
| `NVBUF_MEM_SYSTEM` | ✅ | ✅ |

轉換：dGPU 用 `NvBufSurfaceCopy()`、nvvideoconvert `nvbuf-memory-type`、`NvBufSurfTransform()`（CUDA→SYSTEM 不能直接）；Jetson 不能直接 CUDA 間複製，VIC 不能輸出到 CUDA 或 SYSTEM。

## 二、Smart Record

| # | 問題 | 答案 |
|---|------|------|
| 66 | 本地影片可用嗎 | 可（本地檔或 RTSP 的已編碼幀）；deepstream-test5 只支援 RTSP |
| 67 | 同一來源平行錄影 | 不行，需先停止目前錄影 |
| 68/69 | 忘了停 / 提前停 | 預設時長到自動停；可隨時停止 |
| 70 | 預設錄影時長 | 10 秒 |
| 71 | 預設影像快取 | 30 秒 |
| 72 | 最大快取 | 無固定上限，受系統記憶體限制 |
| 73 | 錄影能疊 BBox 嗎 | 不行（快取的是未轉碼的已編碼幀）→ 對錄影檔再推論存檔，或在 OSD 後加編碼器再接 smart record |

## 三、Triton

| # | 問題 | 答案 |
|---|------|------|
| 74 | Jetson vs dGPU | dGPU：TensorRT、TF、TF-TRT、ONNX、PyTorch；Jetson：TensorRT、TF、TF-TRT |
| 75 | TF / ONNX 啟用 TensorRT 加速 | `config.pbtxt` 加 `optimization { execution_accelerators { gpu_execution_accelerator: [{ name: "tensorrt" }] } }`；ONNX 僅 dGPU |
| 76 | TF GPU 記憶體 | `tf_gpu_memory_fraction`（對應 `per_process_gpu_memory_fraction`） |
| 77 | 首次執行 `libtrtserver.so` 警告 | 無害（未安裝 Triton；Jetson 已內含） |
| 78 | 「Failed to query video capabilities」 | 無害的 nvv4l2decoder bug |
| 79 | Triton 不支援的運算 | `LD_PRELOAD=./libcustomOp.so` 或 `infer_config { custom_lib { path: "./libcustomOp.so" } }` |
| 80 | 跨 process / 容器 | 可，透過 gRPC 連獨立 Triton server；C-API 模式只能單一 process |
| 81 | 同 process 不同 model repo | 不行，必須共用同一 `model_repo` |
| 82 | `prepare_classification_test_video.sh` 失敗 | `apt-get install --reinstall libflac8 libmp3lame0 libxvidcore4 ffmpeg` |
| 83 | DeepStream vs Triton 分類 | DS：`postprocess { labelfile_path; classification { threshold } }`；Triton 原生：`postprocess { triton_classification { topk; threshold } }` + `config.pbtxt` `label_filename` |
| 84 | `max_batch_size: 0` | 非批次模型，第一維即 batch；動態批次用 `dims: [-1, ...]` 並在插件設 `max_batch_size` |
| 85 | Ensemble | 見 nvinferserver 文件 Triton Ensemble 章節 |
| 86 | 多 instance group | 可，於 `config.pbtxt` 設 `instance_group`，並開 warmup 避免首幀逾時 |
| 87 | 多 GPU | 尚不支援；指定單一 GPU `instance_group { count: 1 gpus: 0 kind: KIND_GPU }` |
| 88 | 三處 batch-size 差異 | 插件 `max_batch_size` 決定預配置 buffer；deepstream-app `[primary-gie] batch-size` 執行期覆寫；Triton `config.pbtxt` `max_batch_size` 必須 ≥ 實際使用值 |

## 相關筆記

- [[DS710-TS-01-Troubleshooting]]
- [[DS710-PG-Gst-nvinferserver]]
- [[DS710-PG-Gst-nvurisrcbin]] — Smart Record 屬性
