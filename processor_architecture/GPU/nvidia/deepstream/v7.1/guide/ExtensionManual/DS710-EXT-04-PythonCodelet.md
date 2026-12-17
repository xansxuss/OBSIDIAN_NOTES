---
title: DeepStream 7.1 Extensions Manual - Python Codelets
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/ExtensionsManual/Python_Codelet.html
author: NVIDIA
published:
created: 2026-11-28
description: Python Codelet 擴充：PyCodeletV0 包裝使用者 Python 類別、CodeletAdapter 生命週期與工具方法、YAML 設定與以 gxe.py 執行。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - Python
---

# DeepStream 7.1 Python Codelets

## 元件：`nvidia::gxf::PyCodeletV0`

C++ codelet 包裝使用者的 Python 程式；**所有 Python codelet 共用此一介面**，不需個別註冊。

| 參數 | 必填 | 說明 |
|------|------|------|
| `codelet_name` | ✓ | 實作 `CodeletAdapter` 的類別名稱 |
| `codelet_file` | ✓ | 實作檔**絕對路徑** |
| `codelet_params` | | 自訂參數（字串 / 字典） |

## CodeletAdapter（`gxf.python_codelet.codelet`）

| 方法 | 說明 |
|------|------|
| `start()` | 啟動時呼叫一次 |
| `tick()` | 依 scheduling term 呼叫 |
| `stop()` | entity 結束時清理 |
| `get_params()` | 取 YAML 設定的參數字典 |
| `eid()` / `cid()` / `name()` | 所屬 entity / 元件 ID / 名稱 |
| `get_execution_timestamp()` / `get_execution_time()` | 上次 start/tick/stop 時間（ns / 秒） |
| `get_delta_time()` | 距上次呼叫 |
| `get_execution_count()` | 執行次數 |
| `is_first_tick()` | 是否 start 後第一次 tick |

其他元件透過 Python 綁定存取，例如 `Receiver.get(self.context(), self.cid(), name).receive()`（`gxf.std`）。

## 範例

```yaml
---
name: rx
components:
- name: signal
  type: nvidia::gxf::DoubleBufferReceiver
- type: nvidia::gxf::MessageAvailableSchedulingTerm
  parameters:
    receiver: signal
    min_size: 1
- name: python_receiver
  type: nvidia::gxf::PyCodeletV0
  parameters:
    codelet_name: "PingRx"
    codelet_file: "some/path/to/PingRx.py"
    codelet_params:
      log_count: 5
      receiver: signal
```

```python
from gxf.python_codelet.codelet import CodeletAdapter
from gxf.std import Receiver

class PingRx(CodeletAdapter):
    def start(self):
        self.params = self.get_params()                          # 讀 codelet_params
        self.rx = Receiver.get(self.context(), self.cid(),
                               self.params["receiver"])          # 取得 receiver
    def tick(self):
        msg = self.rx.receive()
        if msg is None:
            raise Exception("null message")
        print(self.params["log_count"])
    def stop(self):
        return
```

> import 路徑與 `Receiver.get` 用法依官方描述整理。

## 執行

必須用 **`gxe.py`**（需先啟動 Python 直譯器），不能用 `gxe` 二進位：

```bash
registry graph install -g graph.yaml -m manifest.yaml -u output/directory -d target.yaml
# 把 core extension 複製到 output/directory/gxf，並加入 PYTHONPATH
export PYTHONPATH=$PYTHONPATH:output/directory
python3 output/directory/gxf/std/gxe.py --app path/to/graph.yaml --manifest path/to/manifest.yaml
```

## 範例 codelet（`gxf/python/tests`）

| 檔案 | 功能 |
|------|------|
| `PingTx.py` | 建空 Entity 訊息從第一個 transmitter 送出 |
| `PingRx.py` | 從第一個 receiver 收，null 時拋例外 |
| `VerifyEqual.py` | 兩個 receiver 收 tensor（必要時 device → host）比對相等 |
| `StreamGenerator` | 每次 tick 產生 2 個 host + 2 個 device tensor，以 `TensorDescription` reshape 後發佈 |
