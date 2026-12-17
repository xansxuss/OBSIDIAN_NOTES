---
title: GDS 1.20 GDS cuFile API Reference Ch3 - cuFile API Functional Specification
source: https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-functional-specification.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「GDS cuFile API Reference」Ch3：cuFile API Functional Specification。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuFileAPIReference
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 3. cuFile API Functional Specification

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-functional-specification.html>（GDS v1.20）；章號與官方 PDF `api-reference.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

相關筆記：[[cuFile詳細介紹]]、[[cuFile_GDS環境驗證與compat_mode]]

This section provides information about the cuFile API functional specification.

See the GPUDirect Storage Overview Guide for a high-level analysis of the set of functions and their relation to each other. We anticipate adding additional return codes for some of these functions.

All cuFile APIs are called from the host code.

## 3.1. cuFileDriver API Functional Specification

This section provides information about the cuFileDriver API functional specification.

### 3.1.1. cuFileDriverOpen

```cpp
CUfileError_t cuFileDriverOpen();
```

Opens the Driver session to support GDS IO operations.

Parameters

None

Returns

- CU_FILE_SUCCESS on a successful open, or if the driver is already open.
- CU_FILE_DRIVER_NOT_INITIALIZED on a failure to open the driver.
- CU_FILE_PERMISSION_DENIED on a failure to open. This can happen when the character device (/dev/nvidia_fs[0-15]) is restricted to certain users by an administrator, for example, admin, where /dev is not exposed with read permissions in the container.
- CU_FILE_DRIVER_VERSION_MISMATCH, when there is a mismatch between the cuFile library and its kernel driver.
- CU_FILE_CUDA_DRIVER_ERROR if the CUDA driver failed to initialize. CU_FILE_PLATFORM_NOT_SUPPORTED if the current platform is not supported by GDS.
- CU_FILE_NVFS_SETUP_ERROR for a cuFile-specific internal error.

Refer to the cufile.log file for more information.

Description

- This API opens the session with the NVFS kernel driver to communicate from userspace to kernel space and calls the GDS driver to set up the resources required to support GDS IO operations.
- The API checks whether the current platform supports GDS and initializes the cuFile library.
- This API loads the cuFile settings from a JSON configuration file in /etc/cufile.JSON. If the JSON configuration file does not exist, the API loads the default library settings. To modify this default config file, administrative privileges are needed. The administrator can modify it to grant cuFile access to the specified devices and mount paths and also tune IO parameters (in KB, 4K aligned) that are based on the type of workload. Refer to the default config file (/etc/cufile.json) for more information.

> Note If the shared runtime is already initialized by cuObject, cuFileDriverOpen() logs a warning and continues using the active cuObject configuration. It does not load /etc/cufile.json or the file specified by CUFILE_ENV_PATH_JSON. See Dynamic Interactions for the restrictions on direct application use of both cuFile and cuObject APIs in the same process.

### 3.1.2. cuFileDriverClose

```cpp
CUfileError_t cuFileDriverClose();
```

- Closes the driver session and frees any associated resources for GDS.
- This happens implicitly upon process exit.
- The driver can be reopened once it is closed.

Parameters

None

Returns

- CU_FILE_SUCCESS on a successful close.
- CU_FILE_DRIVER_NOT_INITIALIZED on failure.

Description

- Close the GDS session and any associated memory resources. If there are buffers registered by using cuFileBufRegister, which are not unregistered, a cuFileDriverClose implicitly unregisters those buffers. Any in-flight IO when cuFileDriverClose is in-progress will receive an error.

### 3.1.3. cuFileDriverGetProperties

The cuFileDrvProps_t structure can be queried with cuFileDriverGetProperties and selectively modified with cuFileDriverSetProperties. The structure is self-describing, and its fields are consistent with the major and minor API version parameters.

```cpp
CUfileError_t cuFileDriverGetProperties(cuFileDrvProps_t *props);
```

- Gets the Driver session properties for GDS functionality.

Parameters

props

Pointer to the cuFile Driver properties.

Returns

- CU_FILE_SUCCESS on a successful completion.
- CU_FILE_DRIVER_NOT_INITIALIZED on failure.
- CU_FILE_DRIVER_VERSION_MISMATCH on a driver version mismatch.
- CU_FILE_INVALID_VALUE if input is invalid.

Description

This API is used to get current GDS properties and nvidia-fs driver properties and functionality, such as support for SCSI, NVMe, and NVMe-OF.

This API is used to get the current nvidia-fs drivers-specific properties such as the following:

- major_version: the cuFile major version
- minor_version: the cuFile minor version
- props.nvfs.dstatusflags, which are bit flags that indicate support for the following driver features:
  - CU_FILE_EXASCALER_SUPPORTED, a bit to check whether the DDN EXAScaler parallel filesystem solutions (based on the Lustre filesystem) client supports GDS.
  - CU_FILE_WEKAFS_SUPPORTED, a bit to check whether WekaFS supports GDS.
- Props.nvfs.dcontrolflags, which are bit flags that indicate the current activation for driver features: Otherwise, the compatible mode is disabled.
  - CU_FILE_USE_POLL_MODE, when bit is set, IO uses polling mode.
  - CU_FILE_ALLOW_COMPAT_MODE, if the value is 1 compatible mode is set.
- Props.fflags, which are bit flags that indicate whether the following library features are supported:
  - CU_FILE_STREAMS_SUPPORTED, an attribute that checks whether CUDA-streams are supported.
  - CU_FILE_DYN_ROUTING_SUPPORTED, an attribute that checks whether dynamic routing feature is supported.
- Props.nvfs.poll_thresh_size, a maximum IO size, in KB and must be 4K-aligned, that is used for the POLLING mode.
- Props.nvfs.max_direct_io_size, a maximum GDS IO size, in KB and must be 4K-aligned, that is requested by the nvidia-fs driver to the underlying filesystem.
- Props.max_device_cache_size, a maximum GPU buffer space per device, in KB and must be 4K-aligned. Used internally, for example, to handle unaligned IO and optimal IO path routing. This value might be rounded down to the nearest GPU page size.
- Props.max_device_pinned_mem_size, a maximum buffer space, in KB and must be 4K-aligned, that is pinned and mapped to the GPU BAR space. This might be rounded down to the nearest GPU page size.
- Props.per_buffer_cache_size, a GPU bounce buffer size, in KB, used for internal pools.

Additional Information

See the following for more information:

- cuFileDriverSetPollMode(bool poll, size_t poll_threshold_size)
- cuFileDriverSetMaxDirectIOSize(size_t max_direct_io_size)
- (size_t max_cache_size)
- cuFileDriverSetMaxPinnedMemSize(size_t max_pinned_memory_size)

### 3.1.4. cuFileDriverSetPollMode(bool poll, size_t poll_threshold_size)

cuFileDriverSetPollMode(bool poll, size_t poll_threshold_size) API

```cpp
CUfileError_t cuFileDriverSetPollMode(bool poll,
                                      size_t poll_threshold_size);
```

- Sets whether the Read/Write APIs use polling to complete IO operations. If poll mode is enabled, an IO size less than or equal to the threshold value is used for polling.
- The poll_threshold_size must be 4K aligned.

Parameters

poll

Boolean to indicate whether to use the poll mode.

poll_threshold_size

IO size to use for POLLING mode in KB. The default value is 4KB.

Returns

- CU_FILE_SUCCESS on a successful completion.
- CU_FILE_DRIVER_NOT_INITIALIZED on failure to load the driver.
- CU_FILE_DRIVER_UNSUPPORTED_LIMIT on failure to set with valid threshold size.

Description

This API is used in conjunction with cuFileGetDriverProperties. This API is used to set whether the library should use polling and the maximum IO threshold size less than or equal to which it will poll.

This API overrides the default value that may be set through the JSON configuration file using the config keys properties.poll_mode and properties.poll_max_size_kb for the current process.

Refer to the following for more information:

cuFileDriverGetProperties

### 3.1.5. cuFileDriverSetMaxDirectIOSize(size_t max_direct_io_size)

```cpp
CUfileError_t cuFileDriverSetMaxDirectIOSize(size_t max_direct_io_size);
```

- Sets the max IO size, in KB. This parameter is used by the nvidia-fs driver as the maximum IO chunk size in which IO is issued to the underlying filesystem. In compatible mode, this is the maximum IO chunk size that the library uses to issue POSIX read/writes.
- The max direct IO size must be 4K aligned.

Parameters

max_direct_io_size

The maximum allowed direct IO size in KB. The default value is 16384KB. This is because typically parallel-file systems perform better with bulk read/writes.

Returns

- CU_FILE_SUCCESS on successful completion.
- CU_FILE_DRIVER_NOT_INITIALIZED on failure to load the driver.
- CU_FILE_DRIVER_UNSUPPORTED_LIMIT on failure to set with valid size.

Description

This API is used with cuFileGetDriverProperties and is used to set the maximum direct IO size used by the library to specify the nvidia-fs kernel driver the maximum chunk size in which the latter can issue IO to the underlying filesystem. In compatible mode, this is the maximum IO chunk size which the library uses for issuing POSIX read/writes. This parameter is dependent on the underlying GPU hardware and system memory.

This API overrides the default value that might be set through the JSON configuration file by using the properties.max_direct_io_size_kb config key for the current process.

Refer to the following for more information:

- cuFileDriverGetProperties

### 3.1.6. (size_t max_cache_size)

```cpp
CUfileError_t cuFileDriverSetMaxCacheSize(size_t max_cache_size);
```

- Sets the maximum GPU buffer space, in KB, per device and is used for internal use, for example, to handle unaligned IO and optimal IO path routing. This value might be rounded down to the nearest GPU page size.
- The max cache size must be 4K aligned.
- This API overrides the default value that might be set through the JSON configuration file using the properties.max_device_cache_size_kb config key for the current process.

Parameters

max_cache_size

The maximum GPU buffer space, in KB, per device used for internal use, for example, to handle unaligned IO and optimal IO path routing. This value might be rounded down to the nearest GPU page size.

The default value is 131072KB.

Returns

- CU_FILE_SUCCESS on successful completion.
- CU_FILE_DRIVER_NOT_INITIALIZED on failure to load the driver.
- CU_FILE_DRIVER_UNSUPPORTED_LIMIT on failure to set with valid IO size

Description

This API is used with cuFileGetDriverProperties and is used to set the upper limit on the cache size per device for internal use by the library.

Refer to cuFileDriverGetProperties for more information.

### 3.1.7. cuFileDriverSetMaxPinnedMemSize(size_t max_pinned_memory_size)

```cpp
CUfileError_t cuFileDriverSetMaxPinnedMemSize(size_t max_pinned_mem_size);
```

- Sets the maximum GPU buffer space, in KB, that is pinned and mapped. This value might be rounded down to the nearest GPU page size.
- The max pinned size must be 4K aligned.
- The default value corresponds to the maximum PinnedMemory or the physical memory size of the device.
- This API overrides the default value that may be set by the properties.max_device_pinned_mem_size_kb JSON config key for the current process.

Parameters

max_pinned_memory_size

The maximum buffer space, in KB, that is pinned and mapped to the GPU BAR space. This value might be rounded down to the nearest GPU page size. The maximum limit may be set to UINT64_MAX, which is equivalent to no enforced limit. It may be set to something smaller than the size of the GPU’s physical memory.

Returns

- CU_FILE_SUCCESS on successful completion.
- CU_FILE_DRIVER_NOT_INITIALIZED on failure to load driver.
- CU_FILE_DRIVER_UNSUPPORTED_LIMIT on failure to set with valid size.

Description

This API is used with cuFileGetDriverProperties and is used to set an upper limit on the maximum size of GPU memory that can be pinned and mapped and is dependent on the underlying GPU hardware and system memory. This API is related to cuFileBufRegister, which is used to register GPU device memory. See cuFileDriverGetProperties for more information.

### 3.1.8. cuFileGetVersion(int *version)

```cpp
CUfileError_t cuFileGetVersion(int *version);
```

- Retrieves the cuFile library version.
- The version is returned as (1000 * major + 10 * minor).
- For example, cuFile 1.7.0 would be represented by 1070.

Parameters

version

Output argument which would contain the version number in the above format upon successful completion.

Returns

- CU_FILE_SUCCESS on successful completion.
- CU_FILE_INVALID_VALUE if the version parameter is null.
- CU_FILE_DRIVER_VERSION_READ_ERROR if the version is not available.

Description

This API is used to obtain the current version of the cuFile library. It may be useful sometimes for an application to expect based on the version if any specific GDS feature is present or not.

### 3.1.9. cuFileSetParameter*

```cpp
CUfileError_t cuFileSetParameterSizeT(CUFileSizeTConfigParameter_t param, size_t value)
CUfileError_t cuFileSetParameterBool(CUFileBoolConfigParameter_t param, bool value)
CUfileError_t cuFileSetParameterString(CUFileStringConfigParameter_t param, const char* desc_str)
```

- Allows setting of cuFile configuration parameters in a program.
- Based on the parameter type, the corresponding API can be chosen.
- Should be called before the driver opens and the values take effect after the driver is opened.
- If the same parameter is set multiple times, only the last parameter is kept and used.
- Parameter precedence (highest to lowest) is: cuFileSetParameter*() (if set), then environment variable (if exists and set), then cufile.json.

Parameters

param

The parameter to set, based on parameter type.

value / desc_str

The source of the parameter value.

Returns

- CU_FILE_SUCCESS on success.
- CU_FILE_INVALID_VALUE if the input parameter is invalid.
- CU_FILE_DRIVER_ALREADY_OPEN if the driver is already open.

Description

These APIs are used to set configuration parameters in a programmatic way as opposed to relying on the JSON file or environment variables.

### 3.1.10. cuFileGetParameter*

```cpp
CUfileError_t cuFileGetParameterSizeT(CUFileSizeTConfigParameter_t param, size_t *value)
CUfileError_t cuFileGetParameterBool(CUFileBoolConfigParameter_t param, bool *value)
CUfileError_t cuFileGetParameterString(CUFileStringConfigParameter_t param, char *desc_str, int len)
```

- Fetch cuFile configuration parameters in a program.
- Based on the parameter type, the corresponding API can be chosen.
- If the driver is open, cuFileGetParameter*() returns the current runtime value for the given parameter.
- If the driver is not opened yet, cuFileGetParameter*() returns the currently staged value for that parameter. Staged parameter values are cleared when the driver is opened.

Parameters

param

The parameter to get.

value / desc_str

The location where the value will be stored.

Returns

- CU_FILE_SUCCESS on success.
- CU_FILE_INVALID_VALUE if the input parameter is invalid.

Description

These APIs are used to fetch configuration parameters in a programmatic way as opposed to reading the JSON file or environment variables.

### 3.1.11. cuFileGetParameterMinMaxValue

```cpp
CUfileError_t cuFileGetParameterMinMaxValue(CUFileSizeTConfigParameter_t param,
                                            size_t *min_value,
                                            size_t *max_value)
```

- Get both the minimum and maximum settable values for a given size_t parameter in a single call.

Parameters

param

CUFileSizeTConfigParameter_t configuration parameter.

min_value

Pointer to store the minimum value.

max_value

Pointer to store the maximum value.

Returns

- CU_FILE_SUCCESS on success.
- CU_FILE_INVALID_VALUE if min_value or max_value is NULL.

Description

This API is used to get the range a certain size_t parameter supports. This can help applications decide what values they can assign to certain parameters.

### 3.1.12. cuFileGetBARSizeInKB

```cpp
CUfileError_t cuFileGetBARSizeInKB(int gpuIndex, size_t *barSize)
```

- Get the BAR size for a specific GPU in KB.

Parameters

gpuIndex

GPU index to query.

barSize

Pointer to store the BAR size in KB.

Returns

- CU_FILE_SUCCESS on success.
- CU_FILE_DRIVER_NOT_INITIALIZED if the driver is not initialized.
- CU_FILE_INVALID_VALUE on invalid input.

Description

This API is used to get the BAR size of the GPU passed in as a parameter.

### 3.1.13. cuFileSetParameterPosixPoolSlabArray

```cpp
CUfileError_t cuFileSetParameterPosixPoolSlabArray(const size_t *size_values,
                                                   const size_t *count_values,
                                                   int len)
```

- Sets POSIX pool slabs for compat mode I/O.
- size_values and count_values parameters are treated as a pair.
- Should be set before cuFileDriverOpen() is called.

Parameters

size_values

Array of slab sizes in KB.

count_values

Array of slab counts.

len

Length of both arrays (must be the same).

Returns

- CU_FILE_SUCCESS on success.
- CU_FILE_INVALID_VALUE if inputs are invalid.
- CU_FILE_DRIVER_ALREADY_OPEN if the driver is already open.

Description

This API is used to set a POSIX pool array. The application can set it based on the I/O sizes it is going to be issuing and hence reduce memory fragmentation.

### 3.1.14. cuFileGetParameterPosixPoolSlabArray

```cpp
CUfileError_t cuFileGetParameterPosixPoolSlabArray(size_t *size_values,
                                                   size_t *count_values,
                                                   int len)
```

- Get POSIX pool slab array.
- size_values and count_values parameters are returned as a pair.

Parameters

size_values

Buffer to receive slab sizes in KB.

count_values

Buffer to receive slab counts.

len

Buffer size (must match the actual parameter length).

Returns

- CU_FILE_SUCCESS on success.
- CU_FILE_INVALID_VALUE if inputs are invalid.

Description

This API is used to query values of a POSIX pool array.

### 3.1.15. cuFileDriverSetP2PFlags

```cpp
CUfileError_t cuFileDriverSetP2PFlags(CUfileDriverStatusFlags_t status_flag,
                                      CUfileP2PFlags_t p2p_flags)
```

- Sets the P2P flags for a specific filesystem or block device.
- The p2p_flags parameter should be a bitmask of the desired P2P capabilities.
- On x86_64 platforms: only CU_FILE_P2P_FLAG_PCI_P2PDMA is allowed.
- On AARCH64 platforms: only CU_FILE_P2P_FLAG_C2C is allowed.
- CU_FILE_P2P_FLAG_NVFS and CU_FILE_P2P_FLAG_DMABUF are not allowed to be set via this API (they are managed internally by the driver).

Parameters

status_flag

The filesystem/device status flag (for example, CU_FILE_LUSTRE_SUPPORTED, CU_FILE_NVME_SUPPORTED, etc.).

p2p_flags

The P2P flags bitmask to set.

Returns

- CU_FILE_SUCCESS on success.
- CU_FILE_DRIVER_NOT_INITIALIZED if the cuFile driver is not initialized.
- CU_FILE_INVALID_VALUE if status_flag is invalid.
- CU_FILE_P2P_FLAG_NOT_SUPPORTED if p2p_flags contains flags not supported on the current platform.

Description

This API sets the P2P flags for a specific filesystem or block device. Currently, based on the platform, only CU_FILE_P2P_FLAG_PCI_P2PDMA or CU_FILE_P2P_FLAG_C2C is allowed. If these flags are set, then the I/O will be attempted via P2PDMA mode (if the system supports it) instead of traditional NVFS mode.

### 3.1.16. cuFileDriverGetP2PFlags

```cpp
CUfileError_t cuFileDriverGetP2PFlags(CUfileDriverStatusFlags_t status_flag,
                                      CUfileP2PFlags_t *p2p_flags)
```

- Gets the P2P flags for a specific filesystem or block device.

Parameters

status_flag

The filesystem/device status flag (for example, CU_FILE_LUSTRE_SUPPORTED).

p2p_flags

Pointer to store the P2P flags.

Returns

- CU_FILE_SUCCESS on success.
- CU_FILE_DRIVER_NOT_INITIALIZED if the cuFile driver is not initialized.
- CU_FILE_INVALID_VALUE if p2p_flags is NULL.

Description

This API is used to query what P2P modes are supported by cuFile for a certain filesystem or block device.

### 3.1.17. cuFileExportPCIeTopology

```cpp
CUfileError_t cuFileExportPCIeTopology(const char *filename)
```

- Exports the current detected topology from cuFile to a JSON file.
- Results vary across modes within GDS (that is, NVFS, PCIP2PDMA, and POSIX).

Parameters

filename

Path to the JSON file to which cuFile will write the exported PCIe topology.

Returns

- CU_FILE_SUCCESS on successful completion.
- CU_FILE_INVALID_VALUE if the filename is invalid.
- CU_FILE_INTERNAL_ERROR if the PCIe topology is not available.
- CU_FILE_DRIVER_* if there are errors opening or closing the driver.

Description

This API exports the PCIe topology currently detected by cuFile to a JSON file specified by filename. The exported topology reflects the active mode (for example, NVFS, PCIP2PDMA, or POSIX), so results may vary across modes. Applications can use this to supply user-specified routing configurations.

## 3.2. cuFile IO API Functional Specification

This section provides information about the cuFile IO API function specification.

The device pointer addresses referred to in these APIs pertain to the current context for the caller.

Unlike the non-async version of cuMemcpy, the cuFileHandleRegister, cuFileHandleDeregister, cuFileRead, and cuFileWrite APIs do not have the semantic of being ordered with respect to other work in the null stream.

### 3.2.1. cuFileHandleRegister

```cpp
CUfileError_t cuFileHandleRegister(CUFileHandle_t *fh, CUfileDescr_t *descr);
```

- Register an open file.
- cuFileHandleRegister is required and performs extra checking that is memoized to provide increased performance on later cuFile operations.
- This API is OS agnostic.

> Note CUDA toolkit 12.2 (GDS version 1.7.x) supports non O_DIRECT open flags as well as O_DIRECT. Application is allowed to open a file in non O_DIRECT mode in compat mode and also with nvidia-fs.ko installed. In the latter case, an O_DIRECT path between GPU and Storage will be used if such a path exists.

Parameters

fh

Valid pointer to the OS-neutral cuFile handle structure supplied by the user but populated and maintained by the cuFile runtime.

desc

Valid pointer to the OS-neutral file descriptor supplied by the user carrying details regarding the file to be opened such as fd for Linux-based files.

Returns

- CU_FILE_SUCCESS on successful completion.
- CU_FILE_DRIVER_NOT_INITIALIZED on failure to load the driver.
- CU_FILE_IO_NOT_SUPPORTED, if the filesystem is not supported.
- CU_FILE_INVALID_VALUE if there are null or bad API arguments.
- CU_FILE_INVALID_FILE_OPEN_FLAG, if the file is opened with unsupported modes such as no O_APPEND,O_NOCTTY, O_NONBLOCK, O_DIRECTORY, O_NOFOLLOW, O_NOATIME, and O_TMPFILE.
- CU_FILE_INVALID_FILE_TYPE, if the file path is not valid, not a regular file, not a symbolic link, or not a device file.
- CU_FILE_HANDLE_ALREADY_REGISTERED if the file is already registered using the same file-descriptor.

Description

- Given a file-descriptor will populate and return the CUfileHandle_t needed for issuing IO with cuFile APIs.
- A return value of anything other than CU_FILE_SUCCESS leaves fh in an undefined state but has no other side effects.
- By default this API accepts whether the file descriptor is opened with O_DIRECT mode or non O_DIRECT mode.

Refer to the following for more information:

- cuFileRead
- cuFileWrite
- cuFileReadAsync
- cuFileWriteAsync
- cuFileHandleDeregister

### 3.2.2. cuFileHandleDeregister

```cpp
CUfileError_t cuFileHandleDeregister(CUFileHandle_t *fh);
```

Parameters

fh

The file handle obtained from cuFileHandleRegister.

Returns

None

> Note This API only logs an ERROR level message in the cufile.log file for valid inputs.

Description

- The API is used to release resources that are claimed by cuFileHandleRegister. This API should be invoked only after the application ensures there are no outstanding IO operations with the handle. If cuFileHandleDeregister is called while IO on the file is in progress might result in undefined behavior.
- The user is still expected to close the file descriptor outside the cuFile subsystem after calling this API using close system call. Closing a file handle without calling cuFileHandleDeregister does not release the resources that are held in the cuFile library. If this API is not called, the cuFile subsystem releases the resources lazily or when the application exits.

Refer to the following for more information:

- cuFileRead
- cuFileWrite
- cuFileHandleRegister

### 3.2.3. cuFileRead

```cpp
ssize_t cuFileRead(CUfileHandle_tfh, void *bufPtr_base, size_t size, off_t file_offset, off_t bufPtr_offset);
```

- Reads specified bytes from the file descriptor into the device memory or the host memory.

Parameters

fh

File descriptor for the file.

bufPtr_base

Base address of buffer in device memory or host memory. For registered buffers, bufPtr_base must remain set to the base address used in the cuFileBufRegister call.

size

Size in bytes to read.

file_offset

Offset in the file to read from.

bufPtr_offset

Offset relative to the bufPtr_base pointer to read into. This parameter should be used only with registered buffers.

Returns

- Size of bytes that were successfully read.
- -1 on an error, so errno is set to indicate filesystem errors.
- All other errors return a negative integer value of the CUfileOpError enum value.

Description

This API reads the data from a specified file handle at a specified offset and size bytes into the GPU memory by using GDS functionality or into the host memory based on the type of memory pointer. The API works correctly for unaligned offsets and any data size, although the performance might not match the performance of aligned reads. This is a synchronous call and blocks until the IO is complete.

> Note For the bufPtr_offset, if data will be read starting exactly from the bufPtr_base that is registered with cuFileBufRegister, bufPtr_offset should be set to 0. To read starting from an offset in the registered buffer range, the relative offset should be specified in the bufPtr_offset, and the bufPtr_base must remain set to the base address that was used in the cuFileBufRegister call.

See the following for more information:

- cuFileWrite
- cuFileReadAsync
- cuFileWriteAsync

### 3.2.4. cuFileWrite

```cpp
ssize_t cuFileWrite(CUfileHandle_t fh, const void *bufPtr_base, size_t size, off_t file_offset, off_t bufPtr_offset);
```

- Writes specified bytes from the device memory into the file descriptor using GDS.

Parameters

fh

File descriptor for the file

bufPtr_base

Base address of buffer in device memory or host memory. For registered buffers, bufPtr_base must remain set to the base address used in the cuFileBufRegister call.

size

Size in bytes to which to write.

file_offset

Offset in the file to which to write.

bufPtr_offset

Offset relative to the bufPtr_base pointer from which to write. This parameter should be used only with registered buffers.

Returns

- Size of bytes that were successfully written.
- -1 on an error, so errno is set to indicate filesystem errors.
- All other errors return a negative integer value of the CUfileOpError enum value.

Description

This API writes the data from the GPU memory or the host memory to a file specified by the file handle at a specified offset and size bytes by using GDS functionality. The API works correctly for unaligned offset and data sizes, although the performance is not on-par with aligned writes.This is a synchronous call and will block until the IO is complete.

> Note GDS functionality modified the standard file system metadata in SysMem. However, GDS functionality does not take any special responsibility for writing that metadata back to permanent storage. The data is not guaranteed to be present after a system crash unless the application uses an explicit fsync(2) call. If the file is opened with an O_SYNC flag, the metadata will be written to the disk before the call is complete.

Refer to the note in cuFileRead for more information about bufPtr_offset:.

Refer to the following for more information:

- cuFileWrite
- cuFileReadAsync
- cuFileWriteAsync

## 3.3. cuFile Memory Management Functional Specification

The device pointer addresses that are mentioned in the APIs in this section pertain to the current context for the caller. cuFile relies on users to complete their own allocation before using the cuFileBufRegister API and free after using the cuFileBufDeregister API.

### 3.3.1. cuFileBufRegister

```cpp
CUfileError_t cuFileBufRegister(const void *bufPtr_base,
                                size_t size, int flags);
```

- Based on the memory type, this API registers existing cuMemAlloc’d (pinned) memory for GDS IO operations or host memory for IO operations.

Parameters

bufPtr_base

Address of device pointer. cuFileRead and cuFileWrite must use this bufPtr_base as the base address.

size

Size in bytes from the start of memory to map.

flags

Reserved for future use; must be 0.

Returns

- CU_FILE_SUCCESS on a successful registration.
- CU_FILE_NVFS_DRIVER_ERROR if the nvidia-fs driver cannot handle the request.
- CU_FILE_INVALID_VALUE on a failure.
- CU_FILE_CUDA_DRIVER_ERROR on CUDA-specific errors. CUresult code can be obtained using CU_FILE_CUDA_ERR (err).
- CU_FILE_MEMORY_ALREADY_REGISTERED, if memory is already registered.
- CU_FILE_INTERNAL_ERROR, an internal library-specific error.
- CU_FILE_CUDA_MEMORY_TYPE_INVALID, for device memory that is not allocated via cudaMalloc or cuMemAlloc.
- CU_FILE_CUDA_POINTER_RANGE_ERROR, if the size exceeds the bounds of the allocated memory.
- CU_FILE_INVALID_MAPPING_SIZE, if the size exceeds the GPU resource limits.
- CU_FILE_GPU_MEMORY_PINNING_FAILED, if not enough pinned memory is available.

Description

Based on the memory type, this API either registers the specified GPU address or host memory address and size for use with the cuFileRead and cuFileWrite operations. The user must call cuFileBufDeregister to release the pinned memory mappings for GPU memory if needed.

See the following for more information:

- cuFileBufDeregister

### 3.3.2. cuFileBufDeregister

```cpp
CUfileError_t cuFileBufDeregister(const void *bufPtr_base);
```

- Based on the memory type, this API either deregisters CUDA memory or the host memory registered using the cuFileBufRegister API.

Parameters

bufPtr_base

Address of device pointer to release the mappings that were provided to cuFileBufRegister

Returns

- CU_FILE_SUCCESS on a successful deregistration.
- CU_FILE_MEMORY_NOT_REGISTERED, if bufPtr_base was not registered.
- CU_FILE_ERROR_INVALID_VALUE on failure to find the registration for the specified memory.
- CU_FILE_INTERNAL_ERROR, an internal library-specific error.

Description

This API deregisters memory mappings that were registered by cuFileBufRegister. Refer to cuFileBufRegister for more information.

## 3.4. cuFile Stream API Functional Specification

This section provides information about the cuFile stream API functional specification.

The stream APIs are similar to Read and Write, but they take a stream parameter to support asynchronous operations and execute in the CUDA stream order.

### 3.4.1. cuFileStreamRegister

```cpp
CUfileError_t cuFileStreamRegister(CUStream_t stream, unsigned flags);
```

- Defines the input behavior for stream I/O APIs.

Parameters

stream

CUDA stream in which to enqueue the operation. If NULL, make this operation in the default CUDA stream.

flags

The following are valid values:

| Value | Description |
|---|---|
| 0x0 | All the I/O parameters are valid only at the time of execution. |
| 0x1 | Buffer offset value is valid at submission time. |
| 0x2 | File offset value is valid at submission time. |
| 0x4 | Size is valid at submission time. |
| 0x8 | All inputs i.e. buffer offset, file offset and size are 4K aligned. |
| 0xf | All inputs are aligned and known at submission time. |

> Note Using the flag 0XF will perform best as the workflow can be optimized during submission time.

Description

This optional API registers the stream with the cuFile subsystem.

This API will allocate resources to handle stream operations for cuFile.

The API will synchronize on the stream before allocating resources.

The stream pointer is expected to be a valid pointer.

Returns

- CU_FILE_SUCCESS on a successful submission.
- CU_FILE_ERROR_INVALID_VALUE on a invalid stream specification.
- CU_FILE_DRIVER_ERROR if the NVIDIA-fs driver cannot handle the request.
- CU_FILE_PLATFORM_NOT_SUPPORTED on unsupported platforms.

### 3.4.2. cuFileStreamDeregister

```cpp
CUfileError_t cuFileStreamDeregister(CUStream_t stream);
```

Parameters

stream

CUDA stream in which to enqueue the operation. If NULL, make this operation in the default CUDA stream.

flags

Reserved for future use.

Description

This optional API deregisters the stream with the cuFile subsystem.

This API will free allocated cuFile resources associated with the stream.

The API will synchronize on the stream before releasing resources.

The stream pointer is expected to be a valid pointer.

The stream will be automatically deregistered as part of cuFileDriverClose.

Returns

- CU_FILE_SUCCESS on a successful submission.
- CU_FILE_ERROR_INVALID_VALUE on a invalid stream specification.
- CU_FILE_PLATFORM_NOT_SUPPORTED on unsupported platforms.

### 3.4.3. cuFileReadAsync

```cpp
CUfileError_t cuFileReadAsync(CUFileHandle_t fh,
                        void *bufPtr_base,
                        size_t *size_p,
                        off_t *file_offset_p,
                        off_t *bufPtr_offset_p,
                        int *bytes_read_p,
                        CUstream stream);
```

- Enqueues a read operation for the specified bytes from the cuFile handle into the device memory by using GDS functionality or to the host memory based on the type of memory pointer.
- If non-NULL, the action is ordered in the stream.
- The current context of the caller is assumed.

Parameters

fh

The cuFile handle for the file.

bufPtr_base

- The base address of the buffer in the memory into which to read.
- The buffer can be allocated using either cudaMemory, cudaMallocHost, malloc, or mmap.
- For registered buffers, bufPtr_base must remain set to the base address used in cuFileBufRegister call.

size_p

Pointer to size in bytes to read. If the exact size is not known at the time of I/O submission, then yo must set it to the maximum possible I/O size for that stream I/O.

file_offset_p

Pointer to offset in the file from which to read. Unless otherwise set using cuFileStreamRegister API, this value will not be evaluated until execution time.

bufPtr_offset_p

Pointer to the offset relative to the bufPtr_base pointer from which to write. Unless otherwise set using cuFileStreamRegister API, this value will not be evaluated until execution time.

bytes_read_p

Pointer to the bytes read from the specified filehandle. This pointer should be a non NULL value and *bytes_read_p set to 0. After successful execution of the operation in the stream, the value *bytes_read_p will contain either:

- The number of bytes successfully read.
- -1 on IO errors.
- All other errors return a negative integer value of the CUfileOpError enum value.

stream

- CUDA stream in which to enqueue the operation.
- If NULL, make this operation synchronous.

Returns

- CU_FILE_SUCCESS on a successful submission.
- CU_FILE_DRIVER_ERROR, if the nvidia-fs driver cannot handle the request.
- CU_FILE_ERROR_INVALID_VALUE on an input failure.
- CU_FILE_CUDA_ERROR on CUDA-specific errors. CUresult code can be obtained by using CU_FILE_CUDA_ERR(err).

Description

- This API reads the data from the specified file handle at the specified offset and size bytes into the GPU memory using GDS functionality. This is an asynchronous call and enqueues the operation into the specified CUDA stream and will not block the host thread for IO completion. The operation can be waited upon using cuStreamSynchronize(stream).
- The bytes_read_p memory should be allocated with cuMemHostAlloc/malloc/mmap or registered with cuMemHostRegister. The pointer to access that memory from the device can be obtained by using cuMemHostGetDevicePointer.
- Operations that are enqueued with cuFile Stream APIs are FIFO ordered with respect to other work on the stream and must be completed before continuing to the next action in the stream.
- Unless otherwise specified through cuFileStreamRegister API, file offset, buffer offset or size parameter will not be evaluated until execution time. In these scenarios, size parameters should be set to the maximum possible I/O size at the time of submission and can be set to the actual size prior to the stream I/O execution.

Refer to the following for more information:

- cuFileRead
- cuFileWrite
- cuFileWriteAsync

### 3.4.4. cuFileWriteAsync

```cpp
CUfileError_t cuFileWriteAsync(CUFileHandle_t fh,
                        void *bufPtr_base,
                        size_t *size_p,
                        off_t file_offset_p,
                        off_t bufPtr_offset_p,
                        int *bytes_written_p,
                        CUstream_t stream);
```

- Queues Write operation for the specified bytes from the device memory into the cuFile handle by using GDS.

Parameters

fh

The cuFile handle for the file.

bufPtr_base

The base address of the buffer in the memory from which to write. The buffer can be allocated using either cudaMemory/cudaMallocHost/malloc/mmap. For registered buffers, bufPtr_base must remain set to the base address used in the cuFileBufRegister call.

size_p

Pointer to the size in bytes to write. If the exact size is not known at the time of I/O submission, then you must set it to the maximum possible I/O size for that stream I/O.

file_offset_p

Pointer to the offset in the file from which to write. Unless otherwise set using cuFileStreamRegister API, this value will not be evaluated until execution time.

bufPtr_offset_p

Pointer to the offset relative to the bufPtr_base pointer from which to write. Unless otherwise set using cuFileStreamRegister API, this value will not be evaluated until execution time.

bytes_written_p

Pointer to the bytes written to the specified filehandle.This pointer should be a non NULL value and *bytes_written_p set to 0. After successful execution of the operation in the stream, the value *bytes_written_p will contain either:

- The number of bytes successfully written.
- -1 on IO errors.
- All other errors will return a negative integer value of the CUfileOpError enum value.

stream

The CUDA stream to enqueue the operation.

Returns

- CU_FILE_SUCCESS on a successful submission.
- CU_FILE_DRIVER_ERROR, if the nvidia-fs driver cannot handle the request.
- CU_FILE_ERROR_INVALID_VALUE on an input failure.
- CU_FILE_CUDA_ERROR on CUDA-specific errors. The CUresult code can be obtained by using CU_FILE_CUDA_ERR(err).

Description

- This API writes the data from the GPU memory to a file specified by the file handle at a specified offset and size bytes by using GDS functionality. This is an asynchronous call and enqueues the operation into the specified CUDA stream and will not block the host thread for IO completion. The operation can be waited upon by using cuStreamSynchronize(stream).
- The bytes_written pointer should be allocated with cuMemHostAlloc or registered with cuMemHostRegister, and the pointer to access that memory from the device can be obtained by using cuMemHostGetDevicePointer.
- Operations that are enqueued with cuFile Stream APIs are FIFO ordered with respect to other work on the stream and must be completed before continuing to the next action in the stream.
- Unless otherwise specified through cuFileStreamRegister API, file offset, buffer offset or size parameter will not be evaluated until execution time. In these scenarios, size parameters should be set to the maximum possible I/O size at the time of submission and can be set to the actual size prior to the stream I/O execution.

See the following for more information:

- cuFileRead
- cuFileWrite
- cuFileReadAsync

## 3.5. cuFile Batch API Functional Specification

### 3.5.1. cuFileBatchIOSetUp

```cpp
CUfileError_t
cuFileBatchIOSetUp(CUfileBatchHandle_t *batch_idp, int max_nr);
```

Parameters

max_nr

(Input) The maximum number of events this batch will hold.

> Note The number should be between 1 - properties.io_batch_size

batch_idp

(Output) Will be used in subsequent batch IO calls.

Returns

- CU_FILE_SUCCESS on success.
- CU_FILE_INTERNAL_ERROR on on any failures.

Description

This interface should be the first call in the sequence of batch I/O operation. This takes the maximum number of batch entries the caller intends to use and returns a CUFileBatchHandle_t which should be used by the caller for subsequent batch I/O calls.

Refer to the following for more information:

- cuFileRead
- cuFileWrite
- cuFileReadAsync
- cuFileWriteAsync
- cuFileBatchIOGetStatus
- cuFileBatchIOCancel
- cuFileBatchIODestroy

### 3.5.2. cuFileBatchIOSubmit

```cpp
CUfileError_t cuFileBatchIOSubmit(CUfileBatchHandle_t batch_idp,
                                 unsigned nr,
                                 CUfileIOParams_t *iocbp,
                                 unsigned int flags)
```

Parameters

batch_idp

The address of the output parameter for the newly created batch ID, which was obtained from a cuFileBatchSetup call.

nr

- The number of requests for the batch request.
- The value must be greater than 0 and less than or equal to max_nr specified in cuFileBatchIOSetup.

iocbp

The pointer contains the CUfileIOParams_t array structures of the length nr array.

flags

Reserved for future use. Should be set to 0.

Returns

- CU_FILE_SUCCESS on success.
- CU_FILE_INTERNAL_ERROR on any failures.

Description

- This API will need to be used to submit a read/write operation on an array of GPU/CPU data pointers from their respective file handle, offset, and size bytes. Based on the type of memory pointer, the data is transferred to/from the GPU memory by using GDS or the data is transferred to/from the CPU memory.
  - This is an asynchronous call and will enqueue the operation on a batch_id provided by the cuFileIOSetup API. The operation can be monitored when using this batch_id through cuFileBatchIOGetStatus.
  - The operation can be canceled by calling cuFileBatchIOCancel or destroyed by cuFileBatchIODestroy.
- The entries in the CUfileIOParams_t array describe individual IOs. The bytes transacted field is valid only when the status indicates a completion.
- Operations that are enqueued with cuFile Batch APIs are FIFO ordered with respect to other work on the stream and must be completed before continuing to the next action in the stream. Operations in each batch might be reordered with respect to each other.
- The status field of individual IO operations via CUfileIOParams_t entries will have undefined values before the entire batch is complete. This definition is subject to change.

Refer to the following for more information:

- cuFileRead
- cuFileWrite
- cuFileReadAsync
- cuFileWriteAsync
- cuFileBatchIOGetStatus
- cuFileBatchIOCancel
- cuFileBatchIODestroy

### 3.5.3. cuFileBatchIOGetStatus

```cpp
CUfileError_t cuFileBatchIOGetStatus(CUfileBatchHandle_t batch_idp,
                                     unsigned min_nr,
                                     unsigned *nr,
                                     CUfileIOEvents_t *iocbp,
                                     struct timespec* timeout));
```

Parameters

batch_idp

Obtained during setup.

min_nr

The minimum number of IO entries for which status is requested. The min_nr should be greater than or equal to zero and less than or equal to *nr.

nr

This is a pointer to max requested IO entries to poll for completion and is used as an Input/Output parameter. As an input *nr must be set to pass the maximum number of IO requests to poll for. As an output, *nr returns the number of completed I/Os.

iocbp

CUFileIOEvents_t array containing the status of completed I/Os in that batch.

timeout

This parameter is used to specify the amount of time to wait for in this API, even if the minimum number of requests have not completed. If the timeout hits, it is possible that the number of returned IOs can be less than min_nr.

Returns

- CU_FILE_SUCCESS on success. The success here refers to the completion of the API. Individual IO status and error can be obtained by examining the returned status and error in the array iocbp.
- CU_FILE_ERROR_INVALID_VALUE for an invalid batch ID.

Description

- This is a batch API to monitor the status of batch IO operations by using the batch_id that was returned by cuFileBatchIOSubmit. The operation will be canceled automatically if cuFileBatchIOCancel is called and the status will reflect CU_FILE_CANCELED for all canceled IO operations.
- The status of each member of the batch is queried, which would not be possible with one CUEvent. The status field of individual IO operations via CUfileIOParams_t entries will have undefined values before the entire batch is completed. This definition is subject to change.

Refer to the following for more information:

- cuFileBatchIOSubmit
- cuFileBatchIODestroy

### 3.5.4. cuFileBatchIOCancel

```cpp
CUfileError_t cuFileBatchIOCancel(CUfileBatchHandle_t batch_idp)
```

Parameters

batch_idp

The batch ID to cancel.

Returns

- CU_FILE_SUCCESS on success.
- CU_FILE_ERROR_INVALID_VALUE on any failures.

Description

- This is a batch API to cancel an ongoing IO batch operation by using the batch_id that was returned by cuFileBatchIOSubmit. This API tries to cancel an individual IO operation in the batch if possible and provides no guarantee about canceling an ongoing operation.

Refer to the following for more information:

- cuFileBatchIOGetStatus
- cuFileBatchIOSubmit
- cuFileBatchIODestroy

### 3.5.5. cuFileBatchIODestroy

```cpp
void cuFileBatchIODestroy(CUfileBatchHandle_t batch_idp)
```

Parameters

batch_idp

The batch handle to be destroyed.

Returns

void

Description

This is a batch API that destroys a batch context and the resources that are allocated with cuFileBatchIOSetup.

Refer to the following for more information:

- cuFileBatchIOGetStatus
- cuFileBatchIOSubmit
- cuFileBatchIOCancel

## 3.6. cuFile Stats API Functional Specification

The cuFile Stats API provides comprehensive performance monitoring and statistics collection for GPUDirect Storage operations. These APIs enable applications to gather detailed metrics on I/O operations including throughput, latency, operation counts, and resource utilization.

Statistics can be collected at three different levels of detail:

- Level 1: Basic statistics including operation counts, bytes transferred, bandwidth, and average latency.
- Level 2: Level 1 plus I/O size distribution histograms for read and write operations.
- Level 3: Level 2 plus per-GPU breakdown showing which GPUs are used, operation types (P2P / NVFS / POSIX), and buffer registration metrics.

The API allows applications to dynamically control when statistics collection starts and stops, query current settings, retrieve accumulated statistics, and reset counters for measuring specific workloads. Higher statistics levels provide more detailed information but incur increasing performance overhead.

### 3.6.1. cuFileSetStatsLevel

```cpp
CUfileError_t cuFileSetStatsLevel(int level)
```

Parameters

level

Statistics level (0 = disabled, 1 = basic, 2 = detailed, 3 = verbose).

Returns

CU_FILE_SUCCESS

On success.

CU_FILE_ERROR_INVALID_VALUE

If level is invalid.

Description

Set the level of statistics collection for cuFile operations. This overrides the cufile.json settings for stats. Higher stats levels may impact performance. Level 0 disables statistics collection. Changes to stats level take effect for future operations. Must be called before cuFileStatsStart() to take effect.

### 3.6.2. cuFileGetStatsLevel

```cpp
CUfileError_t cuFileGetStatsLevel(int *level)
```

Parameters

level

Pointer to store the current statistics level.

Returns

CU_FILE_SUCCESS

On success.

CU_FILE_ERROR_INVALID_VALUE

If level pointer is NULL.

Description

Get the current level of statistics collection for cuFile operations. Returns the currently configured stats level (0–3) in the provided pointer.

### 3.6.3. cuFileStatsStart

```cpp
CUfileError_t cuFileStatsStart(void)
```

Parameters

None.

Returns

CU_FILE_SUCCESS

On success.

CU_FILE_DRIVER_NOT_INITIALIZED

If the driver is not initialized.

Description

Start collecting cuFile statistics. The statistics level must be set with a level greater than 0 before calling this function. Statistics counters begin accumulating from this point and can be stopped and restarted without resetting counters unless cuFileStatsReset() is called.

### 3.6.4. cuFileStatsStop

```cpp
CUfileError_t cuFileStatsStop(void)
```

Parameters

None.

Returns

CU_FILE_SUCCESS

On success.

CU_FILE_DRIVER_NOT_INITIALIZED

If the driver is not initialized.

Description

Stop collecting cuFile statistics. Accumulated statistics remain available for querying until reset or driver close. Statistics counters are preserved and can still be queried. Collection can be restarted with cuFileStatsStart() to continue accumulating. Use cuFileStatsReset() to clear all counters.

### 3.6.5. cuFileStatsReset

```cpp
CUfileError_t cuFileStatsReset(void)
```

Parameters

None.

Returns

CU_FILE_SUCCESS

On success.

CU_FILE_DRIVER_NOT_INITIALIZED

If the driver is not initialized.

Description

Reset all cuFile statistics counters to zero. This clears all accumulated statistics data across all levels. Can be called while statistics collection is active or stopped. Useful for measuring statistics over specific time periods or operation sets.

### 3.6.6. cuFileGetStatsL1

```cpp
CUfileError_t cuFileGetStatsL1(CUfileStatsLevel1_t *stats)
```

Parameters

stats

Pointer to CUfileStatsLevel1_t structure to be filled.

Returns

CU_FILE_SUCCESS

On success.

CU_FILE_ERROR_INVALID_VALUE

If stats is NULL or level 1 stats are not enabled.

CU_FILE_DRIVER_NOT_INITIALIZED

If the driver is not initialized.

Description

Get Level 1 cuFile statistics. Level 1 provides basic I/O and operation counters including read and write operations, bytes transferred, bandwidth, latency, and batch operation statistics.

### 3.6.7. cuFileGetStatsL2

```cpp
CUfileError_t cuFileGetStatsL2(CUfileStatsLevel2_t *stats)
```

Parameters

stats

Pointer to CUfileStatsLevel2_t structure to be filled.

Returns

CU_FILE_SUCCESS

On success.

CU_FILE_ERROR_INVALID_VALUE

If stats is NULL or level 2 stats are not enabled.

CU_FILE_DRIVER_NOT_INITIALIZED

If the driver is not initialized.

Description

Get Level 2 cuFile statistics. Level 2 includes all Level 1 statistics plus size histograms for read and write operations. The histograms track the distribution of I/O operation sizes, useful for analyzing I/O size patterns and optimization.

### 3.6.8. cuFileGetStatsL3

```cpp
CUfileError_t cuFileGetStatsL3(CUfileStatsLevel3_t *stats)
```

Parameters

stats

Pointer to CUfileStatsLevel3_t structure to be filled.

Returns

CU_FILE_SUCCESS

On success.

CU_FILE_ERROR_INVALID_VALUE

If stats is NULL or level 3 stats are not enabled.

CU_FILE_DRIVER_NOT_INITIALIZED

If the driver is not initialized.

Description

Get Level 3 cuFile statistics. Level 3 includes all Level 2 statistics plus per-GPU breakdown of operations, bandwidth, utilization, and buffer registration statistics. This level provides detailed analysis of which GPUs are being used, how operations are distributed across GPUs, and the type of I/O path used (P2P, NVFS, or POSIX). The per-GPU breakdown includes operation counts, bandwidth metrics, utilization percentages, and buffer registration statistics. This level has the highest performance overhead but provides the most detailed insights for performance analysis and debugging.

---
上一篇：[[GDS120-API-Ch02-CuFileAPISpecification]]｜索引：[[GPUDirect_Storage/v1.20/cuFileAPIReference/_index|索引]]｜下一篇：[[GDS120-API-Ch04-SampleProgramWithCuFileAPIs]]
