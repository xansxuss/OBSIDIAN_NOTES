---
title: "DeepStream 8.0 Graph Execution Engine"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/GraphComposer_Graph_Runtime.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: gxe 執行引擎的命令列旗標與用 --param 以命令列覆寫圖檔參數（單一圖檔與多層 subgraph 寫法）
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - gxe
  - NVIDIA
---

Graph Execution Engine（GXE）用來執行 AI 應用圖。它可接受多個圖檔，所有圖在同一個 process context 中執行；同時需要 manifest 檔，列出要載入的 extension（必須列出圖中用到的所有 extension）。

```bash
/opt/nvidia/graph-composer/gxe --help
```

| 旗標 | 說明 | 預設 |
|---|---|---|
| `-app` | 要執行的 GXF app 檔，多個檔案以逗號分隔 | 空 |
| `-app_root` | app 與 subgraph 檔（相對路徑）的根目錄 | 空 |
| `-graph_directory` | 搜尋圖檔的目錄 | 空 |
| `-log_file_path` | 日誌檔路徑 | 空 |
| `-manifest` | 含 extension 的 GXF manifest 檔，多個以逗號分隔 | 空 |
| `-severity` | 日誌等級：0=None、1=Error、2=Warning、3=Info、4=Debug | 3 |

## 用命令列覆寫圖檔中的參數

用 `--param` 覆寫圖檔指定的參數。路徑以 `/` 分隔，唯一例外是最後要覆寫的值，以 `=` 分隔。

### 單一圖檔

路徑格式：`entity名/元件型別/參數=新值`。例如圖檔中 entity `Entity1` 有 `CountSchedulingTerm`（`count: 100`），要改成 101：

```bash
--param=Entity1/nvidia::gxf::CountSchedulingTerm/count=101
```

### 多個 subgraph 檔

使用多個 subgraph 時，各 subgraph 的 entity 名稱以 `.` 分隔，直到要覆寫參數的元件為止；之後元件型別與參數改用 `/` 分隔。例如 `test_subgraph.yaml` 引入 `gather_subgraph.yaml`，後者再引入 `forward_subgraph.yaml`（entity `counter` 內有 `StepCount`，`expected_count: 100`），要覆寫其值：

```bash
--param=gather_subgraph.forward_subgraph_1.counter/nvidia::gxf::test::StepCount/expected_count=101
```

相關：[[DS800-GC-09-GXF-Internals]]、[[DS800-GC-11-Containers]]。
