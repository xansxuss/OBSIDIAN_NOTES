---
title: "DeepStream 8.0 Graph Composer 應用開發流程"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/GraphComposer_Getting_Started.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF 應用開發三種途徑：Python API（ComputeEntity/PyComputeEntity/分散式Segment）、C++ API（Application/Segment/ExecutionMode）、Graph Composer GUI 完整流程
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - GXF
  - 工作流程
  - NVIDIA
---

GXF 應用（也稱圖）可以用 Python／C++ 程式建立，也可用 Graph Composer 工具在無程式碼環境建立。以下分三種做法說明。

## Python 應用開發

GXF 提供豐富的 Python API。

### Python API 設定

前置條件：安裝 Graph Composer runtime debian 後，GXF Python 核心 API 位在 `/opt/nvidia/graph-composer/core`；並用 `registry` 工具同步所需的 GXF extension。

```bash
registry extn install -e StandardExtension       # 常用 extension
registry extn install -e PythonCodeletExtension
registry extn install -e MultimediaExtension
registry extn install -e SampleExtension
```

extension 會安裝到預設 GXF 工作區 `/var/tmp/gxf/.cache/gxf_workspace`（內有 `gxf/core -> /opt/nvidia/graph-composer/core`、`multimedia`、`python_codelet`、`sample`、`std`）。要把工作區加入 Python 路徑：建議在 `/home/$USER/.local/lib/python<版本>/site-packages/gxf.pth` 寫入該工作區路徑（可用 `site.getusersitepackages()` 取得 site-packages 目錄，再寫入 `.pth` 檔），或直接設 `export PYTHONPATH=$PYTHONPATH:/var/tmp/gxf/.cache/gxf_workspace`。

### ComputeEntity

`ComputeEntity` 自動在圖中加入具備基本排程條件的 entity，可加入 C++ 實作並有 Python 綁定的 codelet。組圖步驟：① 建立 GXF `Graph` 物件；② 設定 clock 與 scheduler；③ 加入帶 codelet 的 `ComputeEntity`；④ 連接 transmitter 與 receiver；⑤ 載入 extension、執行、銷毀。

```python
from gxf.core import Graph
from gxf import std
from gxf.std import RealtimeClock, GreedyScheduler, ComputeEntity
from gxf.sample import PingTx, PingRx

def main():
    g = Graph()
    clock = std.set_clock(g, RealtimeClock(name='clock'))                      # 設定時鐘
    std.set_scheduler(g, GreedyScheduler(max_duration_ms=1000000, clock=clock))# 設定排程器
    g.add(ComputeEntity("tx", count=5)).add_codelet(PingTx(clock=clock))       # 傳送端 entity（執行 5 次）
    g.add(ComputeEntity("rx")).add_codelet(PingRx())                           # 接收端 entity
    std.connect(g.tx.signal, g.rx.signal)                                       # 連接 transmitter 與 receiver
    g.load_extensions()
    g.run()
    g.destroy()
```

### PyComputeEntity

同樣自動加入具備基本排程條件的 entity，但可加入 **Python codelet**：先繼承 `CodeletAdapter` 實作 codelet（`start`／`tick`／`stop`；以 `self.txs = ["tx"]`、`self.rxs = ["input"]` 宣告傳送與接收端口），再用 `PyComputeEntity` 加入。

```python
class PyPingTx(CodeletAdapter):
    def __init__(self, some_param="what"):
        super().__init__()
        self.txs = ["tx"]                        # 宣告 transmitter 端口名稱
    def start(self):
        self.params = self.get_params(); self.count = 1
    def tick(self):                              # 排程器每次觸發時呼叫
        msg = MessageEntity(self.context())
        t = Tensor(np.array([1+self.count, 2+self.count, 3+self.count]))
        Tensor.add_to_entity(msg, t)            # 把 tensor 放進訊息
        self.tx.publish(msg, 1)
        self.count += 1
    def stop(self): pass

class PyPingRx(CodeletAdapter):
    def __init__(self):
        super().__init__(); self.rxs = ["input"]
    def start(self): self.count = 1
    def tick(self):
        msg = self.input.receive()
        t = Tensor.get_from_entity(msg)
        assert np.array_equal(np.array(t), [1+self.count, 2+self.count, 3+self.count])
        self.count += 1
    def stop(self): pass

g = Graph()
clock = std.set_clock(g, RealtimeClock(name='clock'))
std.set_scheduler(g, GreedyScheduler(max_duration_ms=1000000, clock=clock))
ptx = g.add(PyComputeEntity("PingTx", count=5)); ptx.add_codelet("somename", PyPingTx(some_param="some_value"))
prx = g.add(PyComputeEntity("PingRx", count=5)); prx.add_codelet("codelet", PyPingRx())
std.connect(g.PingTx.tx, prx.input)
g.load_extensions(); g.run(); g.destroy()
```

### 與其他框架的 Tensor 零拷貝

GXF 支援在 NumPy、CuPy、PyTorch、TensorFlow 等深度學習框架之間零拷貝交換 tensor 資料。

- 其他框架 → GXF：`Tensor.as_tensor(np_tensor)`（host）、`Tensor.as_tensor(cp_tensor)`（CUDA）。
- GXF → 其他框架：`np.asarray(gxf_tensor_host)`／`cp.asarray(gxf_tensor_cuda)`，或 `np.from_dlpack(...)`／`cp.from_dlpack(...)`。
- 範例應用：`TensorPairGenerator` codelet 在每次 `tick()` 用 NumPy／CuPy 建立一對 tensor，以 `Tensor.as_tensor` 零拷貝轉成 GXF tensor，並用 `Tensor.add_to_entity(msg, tensor, "host_tensor1")` 命名後經 `host_out`、`cuda_out` 兩個 transmitter 送出；下游的 `DotProduct` 等 codelet 再取出並計算。

### UCX 傳送／接收

跨主機或裝置傳送資料（例如系統 1 把含裝置資料的 Tensor 傳到遠端系統 2）。範例圖使用 `UCXSource`、`UCXSink`、`UCX` entity；未來 App API 會包裝這些實作並提供更簡潔的高階分散式執行 API。傳送端圖需要在一般圖之外加上：含 UCX context 的 UCX entity，以及含 UCX Transmitter 的 `UCXSink` entity；接收端則對應使用 `UCXSource`（UCX Receiver）。

## C++ 應用開發

C++ 提供由低而高的幾層：

| 層級 | 說明 |
| --- | --- |
| Graph Entity | 圖中的 entity，由 codelet 與排程條件組成 |
| Segment | 一組 graph entity 與其連線；用 `connect` 連接 entity |
| Application | 命令式建立應用的鷹架層，提供虛擬函式 `compose()` 供建構應用的各區塊；Application 繼承 Segment，所以也擁有 segment API 的所有好處 |
| Distributed Application | 多 segment 應用可分散到多個節點 |

最簡單的 Application 沒有 segment，只有由排程器管理的多個 graph entity。manifest 檔是 YAML，只有一個頂層項 `extensions`，後接 GXF extension 共享函式庫檔名清單。`Application` 支援 `ExecutionMode` 列舉：

| 模式 | 說明 |
| --- | --- |
| `kUnset` | 預設，未設定 |
| `kSingleSegment` | 應用只有一個 segment |
| `kMultiSegment` | 單一行程內平行執行多個 segment |
| `kDistributed` | 分散到多個節點，各 segment 在不同節點平行執行 |

**Runtime Codelet Registration**：應用層可在執行期註冊 codelet；除了使用 sample extension 的預先定義 codelet，也能即時註冊新的 codelet（如範例中的 `PingTxRuntime`）並在同一應用中使用。

### 分散式應用

多 segment 應用可分散到多個節點，segment 是分散的基本單位。使用者不必手動加入 UCX 連線：對一對 segment 呼叫 `connect()` 時，Application API 會自動完成。與單一 segment 應用不同，這裡建立並連接的是 segment 而不是 entity。分散式應用中**每個節點執行同一份應用執行檔**，但不必執行全部 segment；每個節點以 segment 設定檔指定要執行的 segment（沒給設定檔就執行全部）。Segment 以 `SegmentPortPair` 連成全域連線圖（支援一對 segment 間多條連線）；來源與目標 segment 不在同一應用實例上是正常的，啟用該 segment 的實例會自動完成對應的 UCX 元件。

Segment 設定檔是 YAML，以 `segment_config` 為識別，含三種成員：

1. `enabled_segments`（必填）：建立時以名稱指定要執行的 segment。
2. `worker`（必填）：指定 driver 的 IP 與埠，並可選擇指定自己的埠。
3. `driver`（選填）：可在任一應用實例或獨立實例上啟用 driver 成員。

例如同一個 `SampleSegmentApp` 執行檔在 3 個遠端行程各執行一個 segment：行程 1 執行 `TxSegment`、行程 2 執行 `FwdSegment`、行程 3 執行接收的 segment。

> 與 DeepStream 7.1 的差異：7.1 的對應章節只涵蓋 Composer GUI 操作流程；8.0 新增了完整的 Python（`ComputeEntity`／`PyComputeEntity`／UCX 零拷貝）與 C++（`Segment`／`Application`／`ExecutionMode`／分散式執行）程式化開發 API 說明。

## Graph Composer（GUI）

流程：啟動 Graph Composer → 從 NVIDIA 雲端儲存庫同步 extension → 用 Graph Composer 建立簡單應用 → 執行應用 → 為應用建立容器映像。安裝會把所有工具放在 `/opt/nvidia/graph-composer`，並在 `/usr/bin` 建立連結。

### 啟動

兩種方式：在原生工作站直接啟動 Composer；或使用 DeepStream SDK devel 容器映像（不需在本機安裝）。

### 同步 Extension

在執行任何圖或建置容器前，必須先從 NGC public repo 同步 extension：

1. 確認 `gxf_server` 已啟動（`systemctl --user status gxf_server`，若未執行用 `systemctl --user start gxf_server`；預設埠可修改，修改後也要在 Composer 中變更埠號）。
2. 確認沒有開啟任何圖（開著圖時 Registry 選單無法使用）。
3. 選單列 `Registry` → `Sync Repo`，下拉選 `ngc-public` 後按 `Sync`；進度條顯示狀態，完成後顯示成功訊息，按 OK 後元件清單自動更新。

### 建立圖（以 Ping Graph 為例）

使用 Sample Extension 與 Standard Extension 的元件：

1. 從元件面板拖放 `PingTx`、`PingRx`、`GreedyScheduler` 到圖視窗。
2. 把 `CountSchedulingTerm`、`PeriodicSchedulingTerm`、`MessageAvailableSchedulingTerm` 等拖進對應的 entity 節點。
3. 在 `PingTx` 的 signal 按右鍵建立 `DoubleBufferTransmitter`，`PingRx` 的 signal 與 `GreedyScheduler` 的 clock 也同樣操作（例如 `DoubleBufferTransmitter` 要連到 `DoubleBufferReceiver` 才能傳遞訊息；`PingTx/clock` 需連結 clock）。
4. 設定各元件必要參數，用 `File → Save Graph (as)` 存成 `yaml`（包含所有元件與連線）。

### 從 Composer 執行圖

按左側工具列的 `Run Graph` 開啟對話框：

- **本機**：確認本機 `gxf_server` 在執行、`Edit/Preferences` 的 IP 是本機；以檔案瀏覽器選擇適合的 Platform config 檔；按 `Run`，進度以主控台日誌顯示。
- **遠端系統**（Jetson 等）：遠端也需安裝 Graph Composer 套件並執行 `gxf_server`，Preferences 的 IP 設為遠端主機，Platform config 依遠端機器（aarch64 或 x86_64）選擇。

### 從命令列執行圖

用 `execute_graph.sh`：

```text
Usage: /opt/nvidia/graph-composer/execute_graph.sh [options] <graph-file> [additional graph files]
  -d, --graph-target "<graph-target-file>"   [必要] 圖目標設定檔
  -s, --subgraphs <subgraph1>,<subgraph2>,... [選用] 應用用到的子圖路徑（逗號分隔）
      --resources <graph-resources-file>     [選用] 圖資源檔
  -f, --fresh-manifest                       [選用] 重新安裝圖並產生新的 manifest
  -g, --with-gdb                             [選用] 在 gdb 下執行
  -m, --use-manifest <existing-manifest>     [選用] 使用現有 manifest
  -r, --remove-install-dir                   [選用] 結束時移除圖安裝目錄
  -t, --target <username@host>               [選用] 目標主機（使用 SSH）
      --target-env-vars "<env-vars>"         [選用] 在目標執行前設定的環境變數
  -a, --app-root <app-root>                  [選用] gxe 搜尋子圖的根路徑
```

```bash
# 本機（dGPU）
/opt/nvidia/graph-composer/execute_graph.sh <graph-file> -d /opt/nvidia/graph-composer/config/target_x86_64.yaml
# 遠端 Jetson
/opt/nvidia/graph-composer/execute_graph.sh <graph-file> -d /opt/nvidia/graph-composer/config/target_aarch64.yaml \
  -t <username@host> --target-env-vars "DISPLAY=:0"
```

注意：圖若有資源 YAML 檔，另加 `--resources <resources.yaml>`（資源會先複製到遠端）；使用子圖時須用 `-s` 傳入子圖路徑，不能把子圖當成圖檔引數傳入；遠端執行需安裝 `openssh-client`、`sshfs`，並用 `ssh-keygen` 產生金鑰、`ssh-copy-id ${TARGET}` 複製到目標（建議使用免密碼登入）。

### 從 Composer 建立容器映像

可為 Ubuntu 24.04 x86_64 或 Jetson 建立容器映像，但**只有 Ubuntu 24.04 x86_64 支援建置**。按上方工具列 `Build Container` 開啟視窗；本機建置需確認 `gxf_server` 在執行、Preferences 的 IP 為本機，用 `Configuration File` 旁按鈕選擇 container builder 設定檔，再用 `Platform config File` 旁按鈕選擇平台設定檔，按 `Build`，進度條顯示建置狀態，成功時顯示訊息。也支援遠端系統（Windows）。容器建置細節見 [[DS800-GC-11-Containers]]。

### DeepStream 應用

`File → Open Graph`（或 `Ctrl + O`）開啟有效圖檔，Composer 顯示應用圖；若要從獨立檔案載入元件參數，在圖上按右鍵選 `Load parameters`，選擇適用於目前圖的參數檔載入。範例見 [[DS800-GC-05-Reference-Graphs]]、[[DS800-GC-04-Create-AI-App]]。
