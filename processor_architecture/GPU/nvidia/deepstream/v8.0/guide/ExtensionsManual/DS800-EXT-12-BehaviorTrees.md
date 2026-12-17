---
title: "DeepStream 8.0 Behavior Trees"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/ExtensionsManual/Behavior_Tree.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF behavior tree codelet（Sequence/Selector/Parallel/Repeat/Switch/Timer/Constant）概念與 YAML 設定範例
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - BehaviorTree
  - NVIDIA
---

Behavior tree codelet 是 GXF 控制任務流程的機制之一，行為與經典 behavior tree 相同，並加入一些適合機器人應用的擴充。

## 一般概念

- Behavior tree 是 entity 組成的 n 元樹，每個節點可有零或多個子節點；父 entity 是否執行，取決於子節點的執行狀態。
- 執行從根節點開始，以固定頻率對子節點送出 tick；節點被允許執行時，會向父節點回報狀態（成功、失敗、執行中）。
- 每個 behavior 都需要 `BTSchedulingTerm`（`is_root: true` 標示根）與 controller（如 `EntityCountFailureRepeatController`，可設定失敗時重複執行的次數）。
- `children` 參數的命名慣例為 `<entity名>/<該entity的BTSchedulingTerm名>`。

## Behavior codelet 一覽

| Behavior | 行為 | 參數 |
|---|---|---|
| `ConstantBehavior` | 每次 tick 後切換為設定的常數狀態 | `s_term`（排程用 scheduling term）、`constant_status` |
| `ParallelBehavior` | 平行執行子節點；預設全部成功才成功、全部失敗才失敗 | `s_term`、`children`、`success_threshold`（成功所需的子節點數，-1 = 全部）、`failure_threshold`（失敗所需的子節點數，-1 = 全部） |
| `RepeatBehavior` | 重複執行唯一的子節點；預設子節點失敗時不重複 | `s_term`、`children`、`repeat_after_failure` |
| `SelectorBehavior` | 依序執行子節點直到其中一個成功就回報成功；全部失敗（或無子節點）則失敗 | `s_term`、`children` |
| `SequenceBehavior` | 依定義順序執行子節點；全部成功才成功，任一失敗立即失敗 | `s_term`、`children` |
| `SwitchBehavior` | 執行索引為 `desired_behavior` 的子節點 | `s_term`、`children`、`desired_behavior` |
| `TimerBehavior` | 等待指定延遲後切換為設定結果 | `s_term`、`clock`、`switch_status`、`delay` |

狀態值：`GXF_BEHAVIOR_SUCCESS`、`GXF_BEHAVIOR_FAILURE` 等（`constant_status: 1` 範例中對應失敗）。

## 設定範例

### Sequence（根）搭配 Constant（子）

child1 回傳常數成功、child2 回傳失敗，根節點（Sequence）因此失敗。child2 的 controller 可設定失敗後重複：

```yaml
name: root
components:
- name: root_controller
  type: nvidia::gxf::EntityCountFailureRepeatController
  parameters:
    max_repeat_count: 0                # 失敗時不重複
- name: root_st
  type: nvidia::gxf::BTSchedulingTerm
  parameters:
    is_root: true                      # 標示為樹根
- name: root_codelet
  type: nvidia::gxf::SequenceBehavior
  parameters:
    children: [ child1/child1_st, child2/child2_st ]
    s_term: root_st
---
name: child2
components:
- name: child2_controller
  type: nvidia::gxf::EntityCountFailureRepeatController
  parameters:
    max_repeat_count: 3                # 失敗最多重複 3 次
    return_behavior_running_if_failure_repeat: true   # 重複期間回報「執行中」
- name: child2_st
  type: nvidia::gxf::BTSchedulingTerm
  parameters:
    is_root: false
- name: child2_codelet
  type: nvidia::gxf::ConstantBehavior
  parameters:
    s_term: child2_st
    constant_status: 1
```

### Parallel

`failure_threshold: -1` 且 `success_threshold: 1` 時，只要有一個子節點成功，根就回傳成功：

```yaml
- name: root_codelet
  type: nvidia::gxf::ParallelBehavior
  parameters:
    children: [ child1/child1_st, child2/child2_st ]
    s_term: root_st
    success_threshold: 1
    failure_threshold: -1
```

### Repeat

```yaml
- name: repeat_codelet
  type: nvidia::gxf::RepeatBehavior
  parameters:
    s_term: repeat_knock_st
    children: [ knock_on_door/knock_on_door_st ]
    repeat_after_failure: true         # 子節點失敗後仍重複
```

### Selector

根依序啟動 child_1、child_2、child_3；即使前兩個失敗，只要第三個成功，根就回報成功。

```yaml
- name: root_sel_codelet
  type: nvidia::gxf::SelectorBehavior
  parameters:
    children: [ door_distance/door_distance_st, door_detected/door_detected_st, knock/knock_st ]
    s_term: root_st
```

### Sequence

與 Selector 相反：前面的子節點都成功、最後一個失敗時，根仍回報失敗。

```yaml
- name: root_codelet
  type: nvidia::gxf::SequenceBehavior
  parameters:
    children: [ child1/child1_st, child2/child2_st ]
    s_term: root_st
```

### Switch

`desired_behavior` 決定要執行哪個子節點（索引從 0 開始）；下例為 0，故執行 `scene`。

```yaml
- name: root_switch_codelet
  type: nvidia::gxf::SwitchBehavior
  parameters:
    children: [ scene/scene_st, ref/ref_st ]
    s_term: root_st
    desired_behavior: 0
```

### Timer

子節點等待 `delay` 後切換為失敗，根因此回傳失敗：

```yaml
- name: knock
  type: nvidia::gxf::TimerBehavior
  parameters:
    switch_status: 1
    clock: sched/clock
    delay: 1
    s_term: knock_on_door_st
```

相關：[[DS800-EXT-04-Standard]]（scheduling term、clock）。
