---
title: Video Codec SDK 12.0 NVENC Video Encoder API Programming Guide Ch4 - Encoding the Video Stream
source: https://web.archive.org/web/20250115022748/https://docs.nvidia.com/video-technologies/video-codec-sdk/12.0/nvenc-video-encoder-api-prog-guide/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: Video Codec SDK 12.0.16「NVENC Video Encoder API Programming Guide」Ch4：Encoding the Video Stream。
categorization: processor_architecture/GPU/nvidia/VideoCodecSDK/v12.0.16/NVENC-VideoEncoderAPI-ProgGuide
tags:
  - VideoCodecSDK
  - nvidia
  - GPU
  - NVENC
  - v12-0
---

# 4. Encoding the Video Stream

> 來源：Video Codec SDK 12.0 官方文件（Wayback 存檔，官方舊站已下線）；章號依官方 PDF `NVENC_VideoEncoder_API_ProgGuide.pdf` 的章號。內文保留官方英文。

相關筆記：[[VCSDK1200-NVENC-AN-Ch01-NVIDIAHardwareVideoEncoder]]、[[VCSDK1200-NVENC-PM-Ch01-Introduction]]、[[VCSDK1200-FFMPEG-Ch01-Introduction]]

Once the encode session is configured and input/output buffers are allocated, the client can start streaming the input data for encoding. The client is required to pass a handle to a valid input buffer and a valid bit stream (output) buffer to the NVIDIA Video Encoder Interface for encoding an input picture.

### Preparing Input Buffers for Encoding

There are two methods to allocate and pass input buffers to the video encoder.

### Input buffers allocated through NVIDIA Video Encoder Interface

If the client has allocated input buffers through NvEncCreateInputBuffer, the client needs to fill valid input data before using the buffer as input for encoding. For this, the client should call NvEncLockInputBuffer to get a CPU pointer to the input buffer. Once the client has filled input data, it should call NvEncUnlockInputBuffer. The input buffer should be passed to the encoder only after unlocking it. Any input buffers should be unlocked by calling NvEncUnlockInputBuffer before destroying/reallocating them.

### Input buffers allocated externally

To pass externally allocated buffers to the encoder, follow these steps:

- Populate NV_ENC_REGISTER_RESOURCE with attributes of the externally allocated buffer.
- Call NvEncRegisterResource with the NV_ENC_REGISTER_RESOURCE populated in the above step.
- NvEncRegisterResource returns an opaque handle in NV_ENC_REGISTER_RESOURCE::registeredResource which should be saved.
- Call NvEncMapInputResource with the handle returned above.
- The mapped handle will then be available in NV_ENC_MAP_INPUT_RESOURCE::mappedResource.
- The client should use this mapped handle (NV_ENC_MAP_INPUT_RESOURCE::mappedResource) as the input buffer handle in NV_ENC_PIC_PARAMS.
- After the client has finished using the resource NvEncUnmapInputResource must be called.
- The client must also call NvEncUnregisterResource with the handle returned by NvEncRegisterResource before destroying the registered resource.

The mapped resource handle (NV_ENC_MAP_INPUT_RESOURCE::mappedResource) should not be used for any other purpose outside the NVIDIA Video Encoder Interface while it is in mapped state. Such usage is not supported and may lead to undefined behavior.

### Input output buffer allocation for DirectX 12

Allocation of input and output buffers should be done in following manner:

- Input buffer should be created using DirectX 12 ID3D12Device::CreateCommittedResource() API, by specifying D3D12_HEAP_PROPERTIES::Type = D3D12_HEAP_TYPE_DEFAULT and D3D12_RESOURCE_DESC::Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D.
- Output buffer should be created using DirectX 12 ID3D12Device::CreateCommittedResource() API, by specifying D3D12_HEAP_PROPERTIES::Type = D3D12_HEAP_TYPE_READBACK and D3D12_RESOURCE_DESC::Dimension = D3D12_RESOURCE_DIMENSION_BUFFER.
- For HEVC, H.264 or AV1 encoding, the recommended size for output buffer is:
 Output buffer size = 2 * Input YUV buffer size in bytes.

Output buffer size = 2 * Input YUV buffer size

in bytes.

To pass these externally allocated input and output buffers to the encoder, follow these steps:

- Populate NV_ENC_REGISTER_RESOURCE with attributes of the externally allocated buffer.
- To enable explicit synchronization in DirectX 12, the API NvEncRegisterResource accepts two NV_ENC_FENCE_POINT_D3D12 pointer type objects (A fence point is a pair of ID3D12Fence pointer and a value), NV_ENC_REGISTER_RESOURCE_PARAMS_D3D12::pInputFencePoint and NV_ENC_REGISTER_RESOURCE_PARAMS_D3D12::pOutputFencePoint, for registering input buffer. NVENC engine waits until pInputFencePoint is reached before processing the NV_ENC_REGISTER_RESOURCE::resourceToRegister. NVENC engine signals the pOutputFencePoint when processing of the resource is completed so that other engines which need to use this resource can start processing.
- Call NvEncRegisterResource with the NV_ENC_REGISTER_RESOURCE populated in the above step.
- NvEncRegisterResource returns an opaque handle in NV_ENC_REGISTER_RESOURCE::registeredResource which should be saved.
- The client should use this registered handle (NV_ENC_REGISTER_RESOURCE::registeredResource) as the input and output buffer handle in NV_ENC_INPUT_RESOURCE_D3D12::pInputBuffer and NV_ENC_INPUT_RESOURCE_D3D12::pOutputBuffer respectively.
- The client must also call NvEncUnregisterResource with the handle returned by NvEncRegisterResource before destroying the registered resource.

The registered resource handle (NV_ENC_REGISTER_RESOURCE::registeredResource) should not be used for any other purpose outside the NVIDIA Video Encoder Interface while it is in registered state. Such usage is not supported and may lead to undefined behavior.

### Configuring Per-Frame Encode Parameters

The client should populate NV_ENC_PIC_PARAMS with the parameters to be applied to the current input picture. The client can do the following on a per-frame basis.

### Forcing current frame to be encoded as intra frame

To force the current frame as intra (I) frame, set

NV_ENC_PIC_PARAMS::encodePicFlags = NV_ENC_PIC_FLAG_FORCEINTRA

### Forcing current frame to be used as a reference frame

To force the current frame to be used as a reference frame, set

NV_ENC_PIC_PARAMS_H264/NV_ENC_PIC_PARAMS_HEVC/NV_ENC_PIC_PARAMS_AV1::refPicFlag = 1

### Forcing current frame to be used as an IDR frame

To force the current frame to be encoded as IDR frame, set

NV_ENC_PIC_PARAMS::encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR

### Requesting generation of sequence parameters

To include SPS/PPS (H.264 and HEVC) or Sequence Header OBU (AV1) along with the currently encoded frame, set NV_ENC_PIC_PARAMS::encodePicFlags = NV_ENC_PIC_FLAG_OUTPUT_SPSPPS

### Submitting Input Frame for Encoding

The client should call NvEncEncodePicture to perform encoding.

The input picture data will be taken from the specified input buffer, and the encoded bit stream will be available in the specified bit stream (output) buffer once the encoding process completes.

Codec-agnostic parameters such as timestamp, duration, input buffer pointer, etc. are passed via the structure NV_ENC_PIC_PARAMS while codec-specific parameters are passed via the structure NV_ENC_PIC_PARAMS_H264/NV_ENC_PIC_PARAMS_HEVC/NV_ENC_PIC_PARAMS_AV1 depending upon the codec in use.

The client should specify the codec-specific structure in NV_ENC_PIC_PARAMS using the NV_ENC_PIC_PARAMS::codecPicParams member.

If the client has used a DirectX 12 device to initialize encoder session, client must pass pointer to NV_ENC_INPUT_RESOURCE_D3D12 in NV_ENC_PIC_PARAMS:: inputBuffer containing the registered resource handle and the corresponding input NV_ENC_FENCE_POINT_D3D12 for NVENC to wait before starting encode. Client must pass pointer to NV_ENC_OUTPUT_RESOURCE_D3D12 in NV_ENC_PIC_PARAMS::outputBuffer containing the registered resource handle and the corresponding output NV_ENC_FENCE_POINT_D3D12. NVENC engine waits until the NV_ENC_INPUT_RESOURCE_D3D12::inputFencePoint is reached before starting processing of input buffer. NVENC engine signal the NV_ENC_OUTPUT_RESOURCE_D3D12::outputFencePoint when processing of the resource is completed so that other engines which need to use these input and output resources can start processing.

### Retrieving Encoded Output

Upon completion of the encoding process for an input picture, the client is required to call NvEncLockBitstream to get a CPU pointer to the encoded bit stream. The client can make a local copy of the encoded data or pass the CPU pointer for further processing (e.g. to a media file writer).

The CPU pointer will remain valid until the client calls NvEncUnlockBitstream. The client should call NvEncUnlockBitstream after it completes processing the output data.

If the client has used a DirectX 12 device to initialize encoder session, client must pass the same NV_ENC_OUTPUT_RESOURCE_D3D12 pointer in NV_ENC_LOCK_BITSTREAM::outputBitstream for retrieving the output, which it had sent in NV_ENC_PIC_PARAMS::outputBuffer during encode.

The client must ensure that all bit stream buffers are unlocked before destroying/de-allocating them (e.g. while closing an encode session) or even before reusing them as output buffers for subsequent frames.

---
上一篇：[[VCSDK1200-NVENC-PG-Ch03-SettingUpHardwareForEncoding]]｜索引：[[VideoCodecSDK/v12.0.16/NVENC-VideoEncoderAPI-ProgGuide/_index|索引]]｜下一篇：[[VCSDK1200-NVENC-PG-Ch05-EndOfEncoding]]
