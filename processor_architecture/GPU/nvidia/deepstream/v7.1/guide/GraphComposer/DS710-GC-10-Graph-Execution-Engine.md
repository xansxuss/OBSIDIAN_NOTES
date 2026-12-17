---
title: DeepStream 7.1 Graph Execution Engine
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/GraphComposer_Graph_Runtime.html
author: NVIDIA
published:
created: 2026-11-28
description: GXE（gxe）執行 GXF 圖：命令列旗標、manifest 與 registry graph install、以 --param 覆寫單圖與子圖參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-7.1
  - GXE
  - GXF
---

# DeepStream 7.1 Graph Execution Engine

> ⚠️ 7.1 本頁拒絕自動擷取，依通用版同章節與 7.1 搜尋摘要整理。

## 一、概述

- 執行 AI 應用圖；可輸入**多個圖檔**，在**同一 process context** 執行
- 需 **manifest**：列出圖所需**全部** extension；可用 `registry graph install` 下載 extension 並產生 manifest
- 日常多用包裝腳本 `execute_graph.sh`（見 [[DS710-GC-03-App-Dev-Workflow]]）

## 二、`gxe` 旗標（`/opt/nvidia/graph-composer/gxe --help`）

| 旗標 | 型別 | 預設 | 說明 |
|------|------|------|------|
| `-app` | string | "" | 要執行的 app 檔（逗號分隔多個） |
| `-app_root` | string | "" | app 與子圖相對路徑的根目錄 |
| `-graph_directory` | string | "" | 搜尋圖檔的目錄 |
| `-log_file_path` | string | "" | log 檔 |
| `-manifest` | string | "" | manifest（逗號分隔多個） |
| `-severity` | int32 | 3 | 0 None、1 Error、2 Warning、3 Info、4 Debug |

```bash
registry graph install -g my_graph.yaml -m manifest.yaml -d target_x86_64.yaml   # 依 Registry CLI 慣例
/opt/nvidia/graph-composer/gxe -app my_graph.yaml -manifest manifest.yaml -severity 4
```

> `registry graph install` 的選項名稱依 Registry CLI 慣例補充，請以 `registry graph install --help` 為準。

## 三、`--param` 覆寫參數

### 單一圖檔

路徑以 `/` 分隔，最後的參數名用 `=` 接新值。

```yaml
name: Entity1
components:
- type: nvidia::gxf::PeriodicSchedulingTerm
  parameters:
    recess_period: 2000000
- type: nvidia::gxf::CountSchedulingTerm
  parameters:
    count: 100
```

```bash
--param=Entity1/nvidia::gxf::CountSchedulingTerm/count=101
```

### 多個子圖

巢狀子圖 / entity 名以 `.` 串接，到 component 型別前用 `/`，參數名前再用 `/`：

```bash
--param=gather_subgraph.forward_subgraph_1.counter/nvidia::gxf::test::StepCount/expected_count=101
```

## 相關筆記

- [[DS710-GC-03-App-Dev-Workflow]]
- [[DS710-GC-09-GXF-Internals]]
