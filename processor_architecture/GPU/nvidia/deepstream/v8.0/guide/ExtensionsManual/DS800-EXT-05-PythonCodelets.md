---
title: "DeepStream 8.0 Python Codelets"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/ExtensionsManual/Python_Codelet.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: 以 PyCodeletV0 與 CodeletAdapter 用 Python 實作 codelet，並以 gxe.py 執行含 Python codelet 的 GXF 應用
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - GXF
  - Python
  - NVIDIA
---

Python Codelet 讓使用者以 Python 實作應用的一部分，不必另外建立自訂 extension。

## 一般概念

C++ codelet 各自登錄，而 Python codelet **全部透過同一個介面 `nvidia::gxf::PyCodeletV0` 登錄**。使用者實作 Python 基底類別 `CodeletAdapter`，其方法與 C++ codelet 對應：

| `PyCodeletV0` | 使用者的 Python codelet |
|---|---|
| `start()` | `start()`：啟動時呼叫一次，用於設定 |
| `tick()` | `tick()`：依 scheduling term 呼叫，放業務邏輯 |
| `stop()` | `stop()`：含此 codelet 的 entity 終止時呼叫，用於清理 |

Python 在機器學習社群廣泛使用，模擬感測器資料、視覺化輸出、對資料執行各種 ML 模型等，用 Python 實作的樣板程式碼很少。

## 實作 Python Codelet

### 實作類別

繼承 `gxf.python_codelet.codelet` 中的 `CodeletAdapter`，實作 `start()`、`tick()`、`stop()`。

### 加入圖中

與 C++ codelet 不同，Python codelet 的 `type` 是 `nvidia::gxf::PyCodeletV0`（而非 `nvidia::gxf::Codelet`）。其參數：

| 參數 | 必填 | 說明 |
|---|---|---|
| `codelet_name` | 必填 | 實作 `CodeletAdapter` 的 Python 類別名稱 |
| `codelet_file` | 必填 | 含實作的檔案絕對路徑 |
| `codelet_params` | 選填 | 字串／字典，使用者可自行解析以設定額外參數 |

範例：entity `rx` 含 Python codelet `python_receiver`、一個名為 `signal` 的 `DoubleBufferReceiver`，以及一個未命名的 `MessageAvailableSchedulingTerm`；實作位於 `PingRx.py` 的 `PingRx` 類別：

```yaml
---
name: rx
components:
- name: signal
  type: nvidia::gxf::DoubleBufferReceiver
- type: nvidia::gxf::MessageAvailableSchedulingTerm
  parameters: { receiver: signal, min_size: 1 }
- name: python_receiver
  type: nvidia::gxf::PyCodeletV0
  parameters:
    codelet_name: "PingRx"
    codelet_file: "some/path/to/PingRx.py"
    codelet_params:                 # 使用者自訂，在 start/tick/stop 中解析
      log_count: 5
      receiver: signal
```

### 存取參數

`CodeletAdapter.get_params()` 回傳 YAML 中列出的所有參數（dict）：

```python
class SampleCodelet(CodeletAdapter):
    def start(self):
        self.params = self.get_params()      # 取得 codelet_params
    def tick(self):
        print(self.params['log_count'])
    def stop(self):
        return
```

### 存取其他元件

```python
from gxf.std import Receiver
class SampleCodelet(CodeletAdapter):
    def start(self):
        self.params = self.get_params()
    def tick(self):
        # 以 context、本 codelet 的 cid 與 YAML 中的名稱取得 receiver
        rx = Receiver.get(self.context(), self.cid(), self.params["receiver"])
        msg = rx.receive()
    def stop(self):
        return
```

`CodeletAdapter` 的輔助方法：

| 方法 | 說明 |
|---|---|
| `eid()` / `cid()` / `name()` | 所屬 entity 的 ID／此 codelet 元件 ID／名稱 |
| `get_execution_timestamp()` | 最近一次 start、tick 或 stop 的時間戳（ns） |
| `get_execution_time()` | 同上，單位為秒（浮點數） |
| `get_delta_time()` | 本次呼叫與上次呼叫之間的時間差 |
| `get_execution_count()` | 已執行次數 |
| `is_first_tick()` | `start()` 後第一次 `tick()` 時為 True |

## 執行含 Python Codelet 的應用

必須使用 `gxe.py`，**不能**直接用 `gxe` 執行檔，因為需要先啟動 Python 直譯器。若已安裝 `graph-composer` 與 `registry`，步驟如下：

```bash
# 1) 安裝圖所需 extension 與檔案到輸出目錄（目標檔範例在 /opt/nvidia/graph-composer/）
registry graph install -g path/to/graph.yaml -m output/path/to/generated/manifest.yaml \
  -d path/to/target.yaml --output-directory output/directory
# 2) 複製 core extension 並加入 PYTHONPATH
cp -r /opt/nvidia/graph-composer/core output/directory/gxf
export PYTHONPATH=output/directory
# 3) 以 gxe.py 執行
python3 output/directory/gxf/std/gxe.py --app path/to/graph.yaml --manifest path/to/manifest/file.yaml
```

## 官方範例（`gxf/python/tests`）

| 範例 | 說明 |
|---|---|
| `PingTx.py` | 建立空訊息（Entity），從第一個 transmitter 送出 |
| `PingRx.py` | 從第一個 receiver 收訊息，非 null 即視為成功，否則 raise 例外 |
| `VerifyEqual.py` | 兩個 receiver 各收一則訊息，取出 tensor 資料（若在裝置上就複製到主機），斷言兩者相等 |
| `StreamGenerator` | 每次 tick 產生四個 tensor（兩個在主機、兩個在裝置），用 `TensorDescription` 重塑形狀；建立主機訊息與裝置訊息，分別從第一、第二個 transmitter 發布 |

相關：[[DS800-EXT-04-Standard]]（`gxf.std` 綁定）、[[DS800-GC-14-App-Python-APIs]]。
