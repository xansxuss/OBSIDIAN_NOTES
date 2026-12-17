---
title: Video Codec SDK 12.0 NVENC Video Encoder API Programming Guide Ch5 - End of Encoding
source: https://web.archive.org/web/20250115022748/https://docs.nvidia.com/video-technologies/video-codec-sdk/12.0/nvenc-video-encoder-api-prog-guide/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: Video Codec SDK 12.0.16「NVENC Video Encoder API Programming Guide」Ch5：End of Encoding。
categorization: processor_architecture/GPU/nvidia/VideoCodecSDK/v12.0.16/NVENC-VideoEncoderAPI-ProgGuide
tags:
  - VideoCodecSDK
  - nvidia
  - GPU
  - NVENC
  - v12-0
---

# 5. End of Encoding

> 來源：Video Codec SDK 12.0 官方文件（Wayback 存檔，官方舊站已下線）；章號依官方 PDF `NVENC_VideoEncoder_API_ProgGuide.pdf` 的章號。內文保留官方英文。

相關筆記：[[VCSDK1200-NVENC-AN-Ch01-NVIDIAHardwareVideoEncoder]]、[[VCSDK1200-NVENC-PM-Ch01-Introduction]]、[[VCSDK1200-FFMPEG-Ch01-Introduction]]

### Notifying the End of Input Stream

To notify the end of input stream, the client must call NvEncEncodePicture with the flag NV_ENC_PIC_PARAMS:: encodePicFlags set to NV_ENC_FLAGS_EOS and all other members of NV_ENC_PIC_PARAMS set to 0. No input buffer is required while calling NvEncEncodePicture for EOS notification.

EOS notification effectively flushes the encoder. This can be called multiple times in a single encode session. This operation however must be done before closing the encode session.

### Releasing Resources

Once encoding completes, the client should destroy all allocated resources.

The client should call NvEncDestroyInputBuffer if it had allocated input buffers through the NVIDIA Video Encoder Interface. The client must ensure that input buffer is first unlocked by calling NvEncUnlockInputBuffer before destroying it.

The client should call NvEncDestroyBitstreamBuffer to destroy each bitstream buffer it had allocated. The client must ensure that the bitstream buffer is first unlocked by calling NvEncUnlockBitstream before destroying it.

### Closing Encode Session

The client should call NvEncDestroyEncoder to close the encoding session. The client should ensure that all resources tied to the encode session being closed have been destroyed before calling NvEncDestroyEncoder. These include input buffers, bit stream buffers, SPS/PPS buffer, etc.

It must also ensure that all registered events are unregistered, and all mapped input buffer handles are unmapped.

---
上一篇：[[VCSDK1200-NVENC-PG-Ch04-EncodingTheVideoStream]]｜索引：[[VideoCodecSDK/v12.0.16/NVENC-VideoEncoderAPI-ProgGuide/_index|索引]]｜下一篇：[[VCSDK1200-NVENC-PG-Ch06-ModesOfOperation]]
