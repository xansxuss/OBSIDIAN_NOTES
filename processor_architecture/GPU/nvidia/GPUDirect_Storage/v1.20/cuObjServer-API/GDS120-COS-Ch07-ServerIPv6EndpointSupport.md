---
title: GDS 1.20 cuObjServer API Specification Ch7 - Server IPv6 Endpoint Support
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjServer-api/server-ipv6-endpoint-support.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjServer API Specification」Ch7：Server IPv6 Endpoint Support。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjServer-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 7. Server IPv6 Endpoint Support

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjServer-api/server-ipv6-endpoint-support.html>（GDS v1.20）；章號與官方 PDF `cuobject-server-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

cuObjServer accepts IPv4 and IPv6 endpoint address strings in the ip constructor argument. The constructor takes address and port separately, so an IPv6 literal is passed without square brackets:

```cpp
cuObjServer server("fd00::10", 18515, CUOBJ_PROTO_RDMA_DC_V1);
```

IPv4 usage is unchanged:

```cpp
cuObjServer server("192.168.1.100", 18515, CUOBJ_PROTO_RDMA_DC_V1);
```

Invalid address strings cause the RDMA session start to fail. Check isConnected() after construction.

When the application control path represents an IPv6 endpoint as a combined address-and-port string, use square brackets in that control-path format, for example [fd00::10]:18515. Do not use square brackets for the cuObjServer constructor because ip and port are separate arguments.

---
上一篇：[[GDS120-COS-Ch06-ErrorHandling]]｜索引：[[GPUDirect_Storage/v1.20/cuObjServer-API/_index|索引]]｜下一篇：[[GDS120-COS-Ch08-UsagePatterns]]
