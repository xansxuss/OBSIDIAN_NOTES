---
title: DeepStream 7.1 Extension Development Workflow
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/GraphComposer_Dev_Workflow.html
author: NVIDIA
published:
created: 2026-11-28
description: 自訂 GXF extension 開發流程：環境準備、同步 registry、generate_codelet.py 產生範例、檔案結構、Bazel 建置、執行範例 app 與 GStreamer 元素包裝器產生。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-7.1
  - GXF
  - Extension
  - Bazel
---

# DeepStream 7.1 Extension 開發流程

> ⚠️ 7.1 本頁拒絕自動擷取，依通用版（7.0 內容）與 7.1 搜尋摘要整理；容器 tag 已改為 7.1。

## 一、環境

```bash
# 原生工作站
/opt/nvidia/graph-composer/extension-dev/install_dependencies.sh
sudo apt-get update && sudo apt-get -y install libtool autoconf gtk-doc-tools

# 或 devel 容器（相依已裝好）
docker pull nvcr.io/nvidia/deepstream:7.1-gc-triton-devel
```

## 二、同步 extension

```bash
registry repo sync -n ngc-public
registry extn list
registry comp list
```

## 三、產生範例 extension

```bash
python3 /opt/nvidia/graph-composer/extension-dev/generate_codelet.py \
    --output_dir /tmp/ --extn_name test --codelet_name HelloWorld
cd /tmp/test
```

```
WORKSPACE
.bazelrc
apps/
  app.yaml
extensions/test/
  BUILD
  HelloWorld.hpp
  HelloWorld.cpp
  test.cpp
```

### HelloWorld.hpp

```cpp
#include "gxf/std/codelet.hpp"

namespace sample {
namespace test {

// 在 start() 與 tick() 印 log
class HelloWorld : public nvidia::gxf::Codelet {
 public:
  gxf_result_t start() override;
  gxf_result_t tick() override;
  gxf_result_t stop() override { return GXF_SUCCESS; }
};

}  // namespace test
}  // namespace sample
```

### HelloWorld.cpp

```cpp
#include "HelloWorld.hpp"

namespace sample {
namespace test {

gxf_result_t HelloWorld::start() {
  GXF_LOG_INFO("HelloWorld::start");
  return GXF_SUCCESS;
}

gxf_result_t HelloWorld::tick() {
  GXF_LOG_INFO("HelloWorld::tick");
  return GXF_SUCCESS;
}

}  // namespace test
}  // namespace sample
```

### test.cpp（extension 註冊）

```cpp
#include "HelloWorld.hpp"
#include "gxf/std/extension_factory_helper.hpp"

GXF_EXT_FACTORY_BEGIN()
// extension UUID（兩個 64-bit）、名稱、說明、作者、版本、授權
GXF_EXT_FACTORY_SET_INFO(0xd8629d822909316d, 0xa9ee7410c8c1a7b6, "test",
                         "A Dummy Example", "", "1.0.0", "NVIDIA");
// component UUID、型別、基底型別、說明
GXF_EXT_FACTORY_ADD(0xd39d70014cab3ecf, 0xb397c9d200cf9e8d, sample::test::HelloWorld,
                    nvidia::gxf::Codelet, "Dummy example source codelet.");
GXF_EXT_FACTORY_END()
```

- UUID 為 128-bit（拆兩個 64-bit），**所有 extension 與 component 間必須唯一**
- 自訂行為：改寫 `start()` / `tick()`

## 四、建置

```bash
cd <extension_path>
bazel build ...                    # x86（預設）
bazel build ... --config=jetson    # Jetson aarch64
```

WORKSPACE 內含把 extension 註冊到本地 workspace 的 target → Composer 即可使用。

## 五、範例 app（`apps/app.yaml`）

```yaml
dependencies:
- extension: test
  uuid: d8629d82-2909-316d-a9ee-7410c8c1a7b6
  version: 1.0.0
---
name: source
components:
- type: sample::test::HelloWorld
- type: nvidia::gxf::CountSchedulingTerm
  parameters:
    count: 10                     # 執行 10 次
---
components:
- type: nvidia::gxf::GreedyScheduler
  parameters:
    realtime: false
    max_duration_ms: 1000000
```

> YAML 依官方描述重建，UUID 格式以實際產生檔為準。

```bash
/opt/nvidia/graph-composer/execute_graph.sh -d /opt/nvidia/graph-composer/config/target_x86_64.yaml apps/app.yaml
# 輸出含 HelloWorld::start、HelloWorld::tick
```

## 六、為 GStreamer 元素產生 GXF 包裝

需 DeepStream SDK + Reference Graphs 套件，或 devel 容器。

```bash
# element_list.txt，每行一個已安裝元素（gst-inspect-1.0 查詢）
#   timeoverlay
#   filesrc
#   filesink
python3 /opt/nvidia/deepstream/deepstream/tools/graph_extension_generator/generate_extensions.py \
    element_list.txt <output-directory>
cd <output-directory>
bazel build ...                    # x86_64
bazel build ... --config=jetson    # Jetson
# 若 freedesktop GitLab SSL 錯誤：
export GIT_SSL_NO_VERIFY=true
```

**Composer UI**：Tools → **Generate Extension** → Install Dependencies（每台一次，容器不需）→ 輸入逗號分隔元素清單、選輸出目錄 → Generate → Build

## 七、建圖測試

從元件清單拖入新元件、連線、儲存並執行。

## 相關筆記

- [[DS710-GC-07-Developing-DS-Extensions]]
- [[DS710-GC-09-GXF-Internals]]
