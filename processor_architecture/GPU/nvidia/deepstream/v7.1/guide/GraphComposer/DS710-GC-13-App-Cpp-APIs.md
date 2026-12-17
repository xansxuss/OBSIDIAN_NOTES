---
title: DeepStream 7.1 GXF App C++ APIs
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/GXF_App_C%2B%2B_APIs.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF 應用層 C++ API：Application / Segment / GraphEntity / Arg 類別簽章、SchedulerType 與以程式組圖的流程。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-7.1
  - GXF
  - API
  - Cpp
---

# DeepStream 7.1 GXF App C++ APIs

不寫 YAML、直接以 C++ 組圖的高階 API。

## 一、類別

| 類別 | 角色 |
|------|------|
| `Application` | 最上層容器；繼承並覆寫 `compose()` 建立 segment 與 entity |
| `Segment` | 共用**同一 GXF context 與 scheduler** 的一組 entity，由 Application 建立 |
| `GraphEntity` | 包裝 `nvidia::gxf::Entity`，持有 codelet、component、scheduling term |
| `Arg` | 設定 component / codelet 參數 key-value |
| `ArgInfo` / `ArgOverride<T>` | 參數型別資訊與覆寫（支援純量、Handle、vector、array、ProxyComponent） |
| `PortPair` / `SegmentPort` / `SegmentPortPair` | segment 內與跨 segment 的 tx/rx 連線 |
| `SchedulerType` | `kGreedy`、`kMultiThread`、`KEventBased` |

## 二、Application

```cpp
virtual void compose();
Expected<void> setConfig(const std::string &file_path);
Expected<void> setConfig(int argc, char **argv);
template<typename SegmentT> std::shared_ptr<SegmentT> createSegment(const char *name);
Expected<void> loadExtensionManifest(const char *manifest);
Expected<void> connect(SegmentPtr source, SegmentPtr target, std::vector<SegmentPortPair> port_maps);
Expected<void> run();        // 阻塞
Expected<void> runAsync();
Expected<void> interrupt();
Expected<void> wait();
template<typename ...Args> Expected<void> setWorker(const std::string &name, Args... args);
template<typename ...Args> Expected<void> setDriver(const std::string &name, Args... args);
gxf_result_t setSegmentSeverity(const char *name, gxf_severity_t severity);
```

## 三、Segment

```cpp
virtual void compose();
template<typename CodeletT, typename ...Args> GraphEntityPtr makeEntity(const char *name, Args... args);
template<typename ...Args> GraphEntityPtr makeEntity(const char *name, Args... args);
template<typename T, typename ...Args> ProxyComponent makeTerm(const char *name, Args... args);
template<typename T, typename ...Args> ProxyComponent makeResource(const char *name, Args... args);
template<typename ClockT, typename ...Args> Handle<Clock> setClock(const char *name, Args... args);
template<SchedulerType schedulerType, typename ...Args> Handle<Scheduler> setScheduler(Args... args);
Handle<Scheduler> setScheduler(const SchedulerType &scheduler, std::vector<Arg> arg_list = {});
Expected<void> connect(GraphEntityPtr &source, GraphEntityPtr &target);
Expected<void> connect(GraphEntityPtr &source, GraphEntityPtr &target, PortPair port_pair);
Expected<void> connect(GraphEntityPtr &source, GraphEntityPtr &target, std::vector<PortPair> port_pairs);
Expected<void> activate();   Expected<void> deactivate();
Expected<void> run();  runAsync();  interrupt();  wait();
Expected<void> saveToFile(const char *filepath);          // 匯出 YAML
Expected<void> loadParameterFile(const char *filepath);
Expected<void> createNetworkContext();
Handle<Component> createFromProxy(ProxyComponent &component, GraphEntityPtr &entity);
```

## 四、GraphEntity

```cpp
template<typename T, typename ...Args> Handle<T> add(const char *name = nullptr, Args... args);
template<typename T, typename ...Args> Handle<T> addCodelet(const char *name = nullptr, Args... args);
Handle<Codelet>   addCodelet(const char *type_name, const char *name = nullptr, const std::vector<Arg> &arg_list = {});
Handle<Component> addComponent(const char *type_name, const char *name = nullptr, const std::vector<Arg> &arg_list = {});
template<typename T, typename ...Args> Handle<T> addClock(const char *name = nullptr, Args... args);
Handle<Clock> getClock(const char *name = nullptr);
template<typename T, typename ...Args> Handle<T> addSchedulingTerm(const char *name = nullptr, Args... args);
template<typename T, typename ...Args> Handle<T> addTransmitter(const char *name, bool omit_term = false, Args... args);
template<typename T, typename ...Args> Handle<T> addReceiver(const char *name, bool omit_term = false, Args... args);
Handle<Transmitter> getTransmitter(const char *name);
Handle<Receiver>    getReceiver(const char *name);
template<typename T> Handle<T> get(const char *name = nullptr) const;
template<typename T> Expected<Handle<T>> try_get(const char *name = nullptr) const;
template<typename T, size_t N = kMaxComponents> FixedVector<Handle<T>, N> findAll() const;
Expected<void> configTransmitter(const char *name, uint64_t capacity, uint64_t policy, uint64_t min_size);
Expected<void> configReceiver(const char *name, uint64_t capacity, uint64_t policy, uint64_t min_size);
Handle<Codelet> get_codelet();
Expected<void> updatePort(const char *key, std::string value);
```

- `omit_term=true`：加 tx/rx 時**不**自動加對應的 scheduling term

## 五、Arg

```cpp
Arg(const std::string &key);
template<typename T> Arg(const std::string &key, const T &value);
template<typename T> Arg(const std::string &key, const Handle<T> &value);
Arg(const std::string &key, const ProxyComponent &value);
template<typename T> T as() const;
bool has_value() const;   std::any value() const;   const char *key() const;

Expected<void> applyArg(Handle<Component> component, const Arg &arg);
Expected<Arg>  findArg(const std::vector<Arg> &args, const std::string &key, const gxf_parameter_type_t type);
```

## 六、流程（官方未附範例，依簽章整理）

```cpp
class PingSegment : public Segment {
 public:
  void compose() override {
    auto tx = makeEntity<PingTx>("tx",
                makeTerm<CountSchedulingTerm>("count", Arg("count", 10)));
    auto rx = makeEntity<PingRx>("rx");
    connect(tx, rx);                                    // 自動配對 tx/rx port
    setScheduler<SchedulerType::kGreedy>();
  }
};

class PingApp : public Application {
 public:
  void compose() override {
    createSegment<PingSegment>("ping");
  }
};

int main(int argc, char **argv) {
  auto app = create_app<PingApp>();                     // 工廠函式名稱依 SDK 範例
  app->loadExtensionManifest("manifest.yaml");
  app->compose();
  app->run();
  return 0;
}
```

> 範例為依簽章重建，未經測試；`create_app` 等輔助函式名稱請對照 SDK 內範例。

## 相關筆記

- [[DS710-GC-14-App-Python-APIs]]
- [[DS710-GC-15-Core-Cpp-APIs]]
