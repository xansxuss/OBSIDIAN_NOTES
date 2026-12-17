---
title: DeepStream 6.4 Extensions Manual - Python Codelets
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/ExtensionsManual/Python_Codelet.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Python Codelet擴充：PyCodeletV0包裝使用者Python類別、CodeletAdapter生命週期與工具方法、YAML設定與以gxe.py執行。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - Python
---

# DeepStream 6.4 Python Codelets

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
        self.params = self.get_params()
        self.rx = Receiver.get(self.context(), self.cid(),
                               self.params["receiver"])
    def tick(self):
        msg = self.rx.receive()
        if msg is None:
            raise Exception("null message")
        print(self.params["log_count"])
    def stop(self):
        return
```

## 執行

必須用 **`gxe.py`**（需先啟動 Python 直譯器），不能用 `gxe` 二進位：

```bash
registry graph install -g graph.yaml -m manifest.yaml -u output/directory -d target.yaml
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

## 相關筆記

- [[DS640-GC-14-App-Python-APIs]]
