---
title: DeepStream 7.1 PipeTuner Guide
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/Pipetuner-guide.html
author: NVIDIA
published:
created: 2026-11-28
description: PipeTuner 1.0 自動調參：環境需求、容器與範例資料、資料集格式（MOT gt / seqinfo / MTMC）、設定參數空間與最佳化器、launch / 結果分析指令與輸出結構。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/Tools
tags:
  - DeepStream
  - deepstream-7.1
  - PipeTuner
  - MOT
  - 自動調參
---

# DeepStream 7.1 PipeTuner Guide

PipeTuner **1.0**（`nvcr.io/nvidia/pipetuner:1.0`），概念與手動調參比較見 [[DS710-Accuracy]]。

## 一、需求

- x86_64、Ubuntu 22.04
- 驅動 **535.104 或 535.161**
- Docker（免 sudo）、NVIDIA Container Toolkit
- DeepStream 使用者：`nvcr.io/nvidia/deepstream:7.0-triton-multiarch`
- Metropolis 使用者：Metropolis Standalone Deployment + `mdx-perception` 容器（需申請企業存取）

## 二、準備

```bash
docker login nvcr.io           # Username: $oauthtoken / Password: NGC API key
# Metropolis 使用者另需
ngc config set                 # org: nfgnkvuikvjm、team: mdx-v2-0

unzip pipe-tuner-sample.zip
cd pipe-tuner-sample/scripts
bash setup.sh deepstream       # 下載 PeopleNet 與 ReID 模型到 ../models
bash setup.sh metropolis
```

## 三、資料集格式

| 項目 | 格式 |
|------|------|
| 影片 | MP4、1920×1080，放 `data/<dataset>/` |
| `seqmap.txt` | 第一行 `name`，之後每行一個影片名（不含 .mp4） |
| MOT GT | `<datasetPath>/<video>/gt/gt.txt`：`frame_num, object_id, left, top, width, height, included_for_eval, class_id, visibility_ratio` |
| `seqinfo.ini` | `[Sequence]` 開頭，必填 `seqLength=<幀數>` |
| MTMC | 校正 JSON（`mtmcCalibrationPath`）、GT（`camera, id, frame, left, top, width, height, x_on_ground, y_on_ground`）、Kafka schema 播放 JSON（`mtmcPlaybackPath`） |

- `rootPath` 執行時被覆寫，其他路徑相對於它
- **PGIE 與 tracker 設定路徑必須是絕對路徑**，需手動更新

## 四、設定

範例（`configs/config_PipeTuner/`）：
- `SDG_sample_PeopleNet-ResNet34_NvDCF-ResNet50_MOT.yml`
- `SDG_sample_PeopleNet-Transformer_NvDCF-SWIN-3D_MOT.yml`
- `SDG_sample_MTMC_only.yml`
- `SDG_sample_PeopleNet-ResNet34_NvDCF-ResNet50_MTMC.yml`
- `SDG_sample_PeopleNet-Transformer_NvDCF-SWIN-3D_MTMC.yml`

其他：`config_CameraMatrix`、`config_GuiTool`、`config_MTMC`、`config_PGIE`、`config_Tracker`

| Key | 說明 |
|-----|------|
| 路徑 | `datasetPath`、`seqmapPath`、`pgiePath`、`trackerPath`、`mtmcPath`、`mtmc*Path` |
| `Eval` | `MOTA` / `IDF1` / `HOTA` |
| `parameter_space` | `name: [lower, upper, distribution, data_type]`；未列者保持原值 |
| `bbo` | `problem_type_is_min`、`job_batch_size` |
| `optimizers` | `name`、`max_iteration`（預設 100）、`redundancy`、`batch_size` |
| `worker_number` | 建議等於 optimizer 數 |
| `optim_manager` | `threshold_zero_scores`（10）、`threshold_ds_app_fails`（3） |

最佳化器：pysot、tpe、hyper、opentuner、scikit（通常 2~3 個就夠）

## 五、執行

```bash
cd pipe-tuner-sample/scripts
bash launch.sh <deepstream 或 mdx-perception 映像> <config.yml>
bash launch.sh nvcr.io/nvidia/deepstream:7.0-triton-multiarch \
    ../configs/config_PipeTuner/SDG_sample_PeopleNet-ResNet34_NvDCF-ResNet50_MOT.yml

# 停止：CTRL+C（結果仍會保存），再清容器
docker ps
docker rm -f tuner_<timestamp> ds_<timestamp>

# 結果分析：畫收斂圖並複製最佳 checkpoint
bash result_analysis.sh ../output/SDG_sample_PeopleNet-ResNet34_NvDCF-ResNet50_MOT.yml_output/ HOTA

# 資料增強：產生遮擋影片
bash create_aug_videos.sh ../data/SDG_1min_videos/
```

## 六、輸出（`output/<config>_output/`）

| 路徑 | 內容 |
|------|------|
| `checkpoints/DsAppRun_output_<ts>/` | 每次迭代的參數、精度、`log_DsAppRun.log` |
| `results/configs_<ts>/` | 產生的 PGIE / tracker 設定 |
| `results/<config>-<ts>_accuracy.csv` | 全部迭代精度與參數 |
| `results/accuracy_plot.png` | 精度 vs 迭代 |
| `results/<最佳 checkpoint>/` | 分析步驟複製，可直接部署 |

另有 `output/log_client_<ts>`、`output/log_server_<ts>`。

## 七、支援管線

| 管線 | 調整範圍 |
|------|---------|
| DS 感知 | PGIE + MOT（Decoder → PGIE → MOT） |
| MTMC（凍結感知） | 只調 MTMC 參數 |
| MTMC 端對端 | 感知 + MTMC 一起 |

- 偵測：ResNet34 / Transformer PeopleNet；ReID：ResNet50 TAO、SWIN Transformer
- Tracker：任何 DS tracker（NvDCF_accuracy、NvDeepSORT、NvSORT）；MTMC 用 NvDCF；支援 SV3DT（需相機矩陣）

## 八、限制

- 每個範例管線 **3~40 小時**；實驗時把 `max_iteration` 降到 5~10
- 第一次迭代多 10~30 分鐘（建 TensorRT engine）
- DeepStream 使用者只能調 DS 感知；MTMC 需 Metropolis
- 可能過擬合資料集；資料增強目前只有基本遮擋

## 相關筆記

- [[DS710-Accuracy]]
- [[DS710-PG-Gst-nvtracker]]
