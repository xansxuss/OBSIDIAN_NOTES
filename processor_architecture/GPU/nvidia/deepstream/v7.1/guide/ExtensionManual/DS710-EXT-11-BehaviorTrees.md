---
title: DeepStream 7.1 Extensions Manual - Behavior Trees
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/ExtensionsManual/Behavior_Tree.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF 行為樹：BTSchedulingTerm、Constant / Parallel / Repeat / Selector / Sequence / Switch / Timer 行為 codelet 與 EntityCountFailureRepeatController。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - BehaviorTree
---

# DeepStream 7.1 Behavior Trees

> ⚠️ 7.1 / 7.0 本頁拒絕自動擷取，依 Holoscan 文件中相同的 GXF 行為樹章節整理。

## 概念

- 控制 GXF 任務流程的機制，延續經典行為樹並加入機器人應用的擴充
- 有向樹：root、控制流節點、執行節點（task）；連線兩端為 parent / child
- 從 root 以一定頻率送 tick 給子節點；子節點回報 **running / success / failure**
- 每個節點是一個 entity，用 `BTSchedulingTerm` 排程（root 設 `is_root: true`）
- **Controller**：`EntityCountFailureRepeatController` 控制終止策略 —— 失敗時重複最多 `max_repeat_count` 次後停用（0 = 不重複）

## 行為 codelet

| Codelet | 參數 | 語意 |
|---------|------|------|
| `ConstantBehavior` | `s_term`、`constant_status` | 每次 tick 回固定狀態 |
| `ParallelBehavior` | `s_term`、`children`、`success_threshold`、`failure_threshold` | 平行執行子節點；達門檻即成功 / 失敗，`-1` 表示全部 |
| `RepeatBehavior` | `s_term`、`repeat_after_failure` | 重複唯一子節點，子節點成功即成功 |
| `SelectorBehavior` | `s_term`、`children` | 依序執行直到有一個成功；全失敗或無子節點則失敗 |
| `SequenceBehavior` | `s_term`、`children` | 依序執行，全部成功才成功，遇失敗即失敗 |
| `SwitchBehavior` | `s_term`、`children`、`desired_behavior` | 只執行指定 index 的子節點 |
| `TimerBehavior` | `s_term`、`clock`、`delay`、`switch_status` | 等待 delay 後切換狀態 |

狀態：`GXF_BEHAVIOR_SUCCESS`、`GXF_BEHAVIOR_FAILURE`、Running；Python API `entity_get_state()` 對應 0 INIT、1 SUCCESS、2 RUNNING、3 FAILURE、4 UNKNOWN。

## 範例：Sequence root

```yaml
name: root
components:
- name: root_controller
  type: nvidia::gxf::EntityCountFailureRepeatController
  parameters:
    max_repeat_count: 0
- name: root_st
  type: nvidia::gxf::BTSchedulingTerm
  parameters:
    is_root: true
- name: root_codelet
  type: nvidia::gxf::SequenceBehavior
  parameters:
    children: [ child1/child1_st, child2/child2_st ]
    s_term: root_st
---
name: child1
components:
- name: child1_controller
  type: nvidia::gxf::EntityCountFailureRepeatController
  parameters:
    max_repeat_count: 3
- name: child1_st
  type: nvidia::gxf::BTSchedulingTerm
  parameters:
    is_root: false
- name: child1_codelet
  type: nvidia::gxf::ConstantBehavior
  parameters:
    s_term: child1_st
    constant_status: 1
```

## 相關筆記

- [[DS710-GC-09-GXF-Internals]] — BTSchedulingTerm
