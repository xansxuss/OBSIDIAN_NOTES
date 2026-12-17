---
title: DeepStream 6.4 GXF App C++ APIs
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/GXF_App_C%2B%2B_APIs.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: GXF應用層C++ API：Application/Segment/GraphEntity/Arg類別簽章、SchedulerType與以程式組圖的流程。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-6.4
  - GXF
  - API
  - Cpp
---

# DeepStream 6.4 GXF App C++ APIs

不寫 YAML、直接以 C++ 組圖的高階 API。

## 一、類別

| 類別 | 角色 |
|------|------|
| `Application` | 最上層容器；繼承並覆寫 `compose()` 建立 segment 與 entity |
| `Segment` | 共用**同一 GXF context 與 scheduler** 的一組 entity，由 Application 建立 |
| `GraphEntity` | 包裝 `nvidia::gxf::Entity`，持有 codelet、component、scheduling term |
| `Arg` | 設定 component / codelet 參數 key-value |
| `SchedulerType` | `kGreedy`、`kMultiThread` |

## 二、Application

```cpp
virtual void compose();
Expected<void> setConfig(const std::string &file_path);
template<typename SegmentT> std::shared_ptr<SegmentT> createSegment(const char *name);
Expected<void> loadExtensionManifest(const char *manifest);
Expected<void> connect(SegmentPtr source, SegmentPtr target, std::vector<SegmentPortPair> port_maps);
Expected<void> run();        // 阻塞
Expected<void> runAsync();
Expected<void> interrupt();
Expected<void> wait();
```

## 三、Segment

```cpp
virtual void compose();
template<typename CodeletT, typename ...Args> GraphEntityPtr makeEntity(const char *name, Args... args);
template<typename T, typename ...Args> ProxyComponent makeTerm(const char *name, Args... args);
template<typename ClockT, typename ...Args> Handle<Clock> setClock(const char *name, Args... args);
template<SchedulerType schedulerType, typename ...Args> Handle<Scheduler> setScheduler(Args... args);
Expected<void> connect(GraphEntityPtr &source, GraphEntityPtr &target);
Expected<void> activate();   Expected<void> deactivate();
Expected<void> run();  runAsync();  interrupt();  wait();
Expected<void> saveToFile(const char *filepath);          // 匯出 YAML
```

## 四、GraphEntity

```cpp
template<typename T, typename ...Args> Handle<T> add(const char *name = nullptr, Args... args);
template<typename T, typename ...Args> Handle<T> addCodelet(const char *name = nullptr, Args... args);
template<typename T, typename ...Args> Handle<T> addSchedulingTerm(const char *name = nullptr, Args... args);
template<typename T, typename ...Args> Handle<T> addTransmitter(const char *name, bool omit_term = false, Args... args);
template<typename T, typename ...Args> Handle<T> addReceiver(const char *name, bool omit_term = false, Args... args);
template<typename T> Handle<T> get(const char *name = nullptr) const;
```

- `omit_term=true`：加 tx/rx 時**不**自動加對應的 scheduling term

## 五、Arg

```cpp
Arg(const std::string &key);
template<typename T> Arg(const std::string &key, const T &value);
template<typename T> Arg(const std::string &key, const Handle<T> &value);
template<typename T> T as() const;
```

## 六、流程（依簽章整理）

```cpp
class PingSegment : public Segment {
 public:
  void compose() override {
    auto tx = makeEntity<PingTx>("tx",
                makeTerm<CountSchedulingTerm>("count", Arg("count", 10)));
    auto rx = makeEntity<PingRx>("rx");
    connect(tx, rx);
    setScheduler<SchedulerType::kGreedy>();
  }
};

class PingApp : public Application {
 public:
  void compose() override {
    createSegment<PingSegment>("ping");
  }
};
```

## 相關筆記

- [[DS640-GC-14-App-Python-APIs]]
- [[DS640-GC-15-Core-Cpp-APIs]]
