---
title: GDS 1.20 cuObjClient API Specification Ch11 - Client IPv6 Endpoint Support
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/client-ipv6-endpoint-support.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjClient API Specification」Ch11：Client IPv6 Endpoint Support。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjClient-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 11. Client IPv6 Endpoint Support

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/client-ipv6-endpoint-support.html>（GDS v1.20）；章號與官方 PDF `cuobject-client-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

Client applications may use IPv4 or IPv6 endpoint address strings for the application control path used by their GET and PUT callbacks.

Use plain IPv6 literals when the address and port are represented separately:

```text
fd00::10
```

When an endpoint is represented as an address-and-port string, wrap the IPv6 address in square brackets so the address colons are not confused with the port separator:

```text
[fd00::10]:18515
```

This endpoint notation is separate from rdma_dev_addr_list. IPv6 addresses in rdma_dev_addr_list are JSON string values and should not be wrapped in square brackets.

---
上一篇：[[GDS120-COC-Ch10-ErrorHandling]]｜索引：[[GPUDirect_Storage/v1.20/cuObjClient-API/_index|索引]]｜下一篇：[[GDS120-COC-Ch12-UsagePatterns]]
