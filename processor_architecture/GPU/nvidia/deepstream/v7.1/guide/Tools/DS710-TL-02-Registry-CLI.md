---
title: DeepStream 7.1 Registry Command Line Interface
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/GraphComposer_Registry_CLI.html
author: NVIDIA
published:
created: 2026-11-28
description: registry CLI 全指令：cache、repo、extn（add/sync/import/list/info/versions/variants/dependencies/install）、comp、graph install 的必填與選填參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/Tools
tags:
  - DeepStream
  - deepstream-7.1
  - Registry
  - CLI
---

# DeepStream 7.1 Registry CLI

> ⚠️ 7.1 / 7.0 本頁拒絕自動擷取，依 6.1 原始檔與 7.x 搜尋摘要整理（`extn install` 取自 [[DS710-GC-03-App-Dev-Workflow]]）。

```bash
registry --help | --version
registry <command> [args]          # 每個指令都支援 -h/--help
```

## 一、cache

| 指令 | 選項 |
|------|------|
| `registry cache` | `-s/--set <path>` 設定路徑、`-c/--clean` 清除、`-r/--refresh` 刷新、`-v/--view` 檢視 |

## 二、repo

| 指令 | 必填 | 選填 | 說明 |
|------|------|------|------|
| `repo clean` | — | — | 清空預設 repository |
| `repo list` | — | `-d/--details` | 列出 repository |
| `repo info` | `-n/--name` | — | repository 資訊 |
| `repo sync` | `-n/--name` | — | 同步 repository 與其 extension 到 cache |

## 三、extn

| 指令 | 必填 | 選填 | 說明 |
|------|------|------|------|
| `extn add` | `-m/--manifest-name <path>` | — | 由 manifest 加入 extension |
| `extn install` | `-e <extension>` | — | 安裝 extension 到 workspace（7.x） |
| `extn sync` | `-r/--repo-name`、`-e/--extension-name`、`-s/--select-version` | — | 同步單一 extension |
| `extn import interface` | `-d/--output-directory`、`-s/--select-version`、`-n/--extn-name` | — | 從 NGC 匯入介面 |
| `extn import variant` | 同上 + `-a/--arch`、`-f/--distro`、`-o/--os` | `--cuda`、`--cudnn`、`--tensorrt`、`--deepstream`、`--triton`、`--vpi` | 從 NGC 匯入 variant |
| `extn list` | — | `-r/--repo-name`、`-n/--name`、`-a/--author`、`-l/--labels` | 列出（可過濾） |
| `extn info` | `-n/--extn-name` | — | extension 資訊 |
| `extn versions` | `-n/--name` | `-r/--repo-name` | 版本清單 |
| `extn variants` | `-n/--name`、`-v/--version` | — | variant 清單 |
| `extn dependencies` | `-n/--name`、`-s/--select-version` | — | 全部相依 |

## 四、comp

| 指令 | 必填 | 選填 | 說明 |
|------|------|------|------|
| `comp list` | — | `-b/--base-type`、`-r/--repo-name`、`-t/--typename` | 列出元件 |
| `comp info` | `-t/--type` | — | 元件資訊（typename、type_id、base typename、說明、是否抽象） |

## 五、graph

| 指令 | 必填 | 選填 | 說明 |
|------|------|------|------|
| `graph install` | `-g/--graph-file`、`-d/--target-file-path`、`-m/--manifest-file-path` | `-u/--output-directory`、`-r/--archive-dir-path`（解壓封存到目錄）、`-i/--in-export-dir-path` | 安裝圖：產生 manifest 與 extension 封存 |

## 六、常用範例

```bash
registry repo sync -n ngc-public
registry extn list -r ngc-public
registry extn info -n NvDsInferenceExt
registry extn versions -n StandardExtension
registry comp list -b nvidia::deepstream::INvDsElement
registry comp info -t nvidia::deepstream::NvDsInferVideo
registry graph install -g deepstream-test1.yaml \
    -d /opt/nvidia/graph-composer/config/target_x86_64.yaml \
    -m /tmp/manifest.yaml -u /tmp/ds_test1_install
```

## 相關筆記

- [[DS710-TL-01-Registry]]
- [[DS710-GC-10-Graph-Execution-Engine]]
