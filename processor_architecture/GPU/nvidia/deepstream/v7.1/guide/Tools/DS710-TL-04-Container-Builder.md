---
title: DeepStream 7.1 Container Builder
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/GraphComposer_Container_Builder.html
author: NVIDIA
published:
created: 2026-11-28
description: Container Builder：功能與 stage 適用表、build/push/multiarch 指令、設定檔主控區與 stage 區欄位規格、多階段範例與 deepstream-test1 建映像步驟。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/Tools
tags:
  - DeepStream
  - deepstream-7.1
  - ContainerBuilder
  - Docker
---

# DeepStream 7.1 Container Builder

> ⚠️ 7.1 本頁拒絕自動擷取，依通用版（7.0）同章節與 7.1 搜尋摘要整理；base image tag 請改成 7.1。

為 Composer 建立的圖建 Docker 映像並推送到雲端；與 Registry 互動下載 extension、產生中間工作目錄與最佳化 Dockerfile。

## 一、功能與適用 stage

| 功能 | 適用 |
|------|------|
| 本地檔案 / 資料夾複製 | 兩者 |
| 從其他 stage / 映像複製 | 兩者 |
| apt / pip3 套件安裝 | 兩者 |
| HTTP 封存下載安裝 | 兩者 |
| 安裝多個 DeepStream 圖 | 最終映像 |
| Registry repo 建立 / 銷毀 | 最終映像 |
| Multi-stage build | 最終映像 |
| docker build 選項（platform、args、network、cache、squash） | 最終映像 |
| 推送到雲端 | 最終映像 |
| git clone 並自訂建置 | **compile_stage only** |
| 自訂指令 | clean_stage |
| Dockerfile 雜項（base、WORKDIR、ENV、ENTRYPOINT、LABEL） | clean_stage |
| 跨平台建置（x86_64 建 ARM64） | — |

stage 模型：
- **compile_stage**：額外工作，如從原始碼編譯、安裝編譯工具
- **clean_stage**：乾淨的最終 / 執行映像

## 二、指令

```bash
container_builder build -c config.yaml -d <graph_target_key>     # key: x86 或 aarch64
container_builder push  -c config.yaml -d graph_target.yaml
# multiarch（必須設定 docker_push）
container_builder build -c cfg_x86.yaml cfg_arm.yaml -d x86 aarch64 -wd <working_dir>
container_builder -h
# --log-level DEBUG --log-file cb.log 除錯
```

- graph target key 對應 `/opt/nvidia/graph-composer/graph_targets.yaml`
- 前置：Docker、`docker login`；squash 需在 `/etc/docker/daemon.json` 啟用 `"experimental": true`；ARM 建置需 QEMU / binfmt

## 三、主控區（`container_builder: <name>`，每檔一個）

| 欄位 | 說明 |
|------|------|
| `graph.graph_files` | 圖檔清單 |
| `graph.graph_dst` / `graph.manifest_dst` | 映像內路徑（**`manifest_dst` 必填**） |
| `graph.ext_install_root` | extension 安裝前綴 |
| `docker_build.image_name` | 映像名（省略則隨機） |
| `docker_build.no_cache` / `squash` / `network` | build 選項 |
| `docker_build.stage_steps` | 多階段建置順序 |
| `docker_push[].url` | 必填 |
| `docker_push[].username` / `password` / `password_env` | 已登入可省略 |
| `debug.docker_file` / `debug.docker_folder` | 保留產生的 Dockerfile / 建置目錄 |

## 四、Stage 區

| 欄位 | 說明 |
|------|------|
| `target` | x86 / aarch64（multiarch 用） |
| `unique_stage` | 唯一名稱（必填） |
| `base_image` | stage 名或映像；`auto` 自動選（依 `/opt/nvidia/graph-composer/container_builder.yaml`） |
| `platform` | 預設 `linux/amd64` |
| `stage_model` | `compile_stage` / `clean_stage`（預設） |
| `build_args` | build 參數字典 |
| `apt_deps` / `pip3_deps` | 套件（用 pip3 需在 apt_deps 加 `python3-pip`） |
| `resources_files` | 資源描述檔 |
| `local_copy_files` | `src`（相對設定檔）、`dst` |
| `stage_copy_files` | `src_stage`、`src`、`dst` |
| `http_archives` | `url`（必填）、`filename`、`post_cmd`、`post_env`、`curl_option` |
| `git_repo_list` | compile_stage only：`url`、`tag`、`repo_folder`、`build_cmd` |
| `ssh_key_host_copy` | compile_stage only，預設 false；**可能外洩私鑰** |
| `work_folder` | 預設工作目錄 |
| `custom_runs` | 建置最後執行的 shell 指令 |
| `disable_run_true` | 停用複製間自動插入的 `RUN true` |
| `env_list` / `entrypoint` | clean_stage only |

## 五、範例

```yaml
# stage 區
---
unique_stage: final_image
base_image: "nvcr.io/nvidia/deepstream:7.1-triton-multiarch"
stage_model: clean_stage
apt_deps: [curl, python3, python3-pip]
pip3_deps: ["PyYAML>=5.4.1"]
local_copy_files:
  - src: "/opt/nvidia/graph-composer/gxe"
    dst: "/opt/nvidia/graph-composer/"
work_folder: /workspace/test/
env_list:
  LD_LIBRARY_PATH: "/opt/nvidia/graph-composer/:$LD_LIBRARY_PATH"

# 主控區
---
container_builder: main
graph:
  graph_files: [deepstream-test1.yaml]
  graph_dst: /workspace/test/
  manifest_dst: /workspace/test/
  ext_install_root: /workspace/test/
docker_build:
  image_name: deepstream_test1:nvgcb_test
  no_cache: true
docker_push:
  - url: "nvcr.io/<org>/<user>/deepstream_test1:nvgcb_test"
```

### 多階段：安全取得私有資源

```yaml
---
unique_stage: download_stage
base_image: "ubuntu:22.04"
stage_model: compile_stage
git_repo_list:
  - url: https://private.example.com/models.git
    tag: main
    repo_folder: /tmp/models
---
unique_stage: final_image
base_image: "nvcr.io/nvidia/deepstream:7.1-triton-multiarch"
stage_model: clean_stage
stage_copy_files:
  - src_stage: download_stage
    src: /tmp/models/model.onnx
    dst: /workspace/models/
---
container_builder: main
docker_build:
  image_name: my_app:latest
  stage_steps: [download_stage, final_image]
```

中間 stage 被丟棄，憑證不會留在最終映像。

## 六、deepstream-test1 建映像

```bash
cd /opt/nvidia/deepstream/deepstream/reference_graphs/deepstream-test1
# 1. 編輯 ds_test1_container_builder_dgpu.yaml：base_image 對應 DS 版本、image_name: deepstream_test1_dgpu:nvgcb_test
gxf_server &                                        # 2. 啟動 server
container_builder build -c ds_test1_container_builder_dgpu.yaml -d x86 \
    -wd /opt/nvidia/deepstream/deepstream/reference_graphs/deepstream-test1/
docker run --gpus all -v /tmp/.X11-unix:/tmp/.X11-unix deepstream_test1_dgpu:nvgcb_test
```

## 相關筆記

- [[DS710-GC-03-App-Dev-Workflow]]
- [[DS710-GC-05-Reference-Graphs]]
