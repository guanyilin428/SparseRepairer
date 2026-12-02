"""Reusable, packed metadata uploads on the runner's current CUDA stream.

Two pinned host slots protect asynchronous DMA. A copy-completion event is
checked before a slot is overwritten. Device consumers are ordered on the
same stream; returned views are only valid until that slot is reused.
"""
import numpy as np
import torch


class MetadataArena:
    def __init__(self, device, dtype=torch.int64):
        self.device, self.dtype = torch.device(device), dtype
        self.slots = [None, None]
        self.cursor = 0
        self.uploads = self.bytes = self.allocations = 0

    def upload(self, **fields):
        dtype = np.int64 if self.dtype == torch.int64 else np.int32
        arrays = {k: np.asarray(v, dtype=dtype) for k, v in fields.items()}
        total = sum(v.size for v in arrays.values())
        index = self.cursor % 2
        self.cursor += 1
        slot = self.slots[index]
        if slot is not None and slot[2] is not None:
            slot[2].synchronize()  # host DMA ownership, not model completion
        if slot is None or slot[0].numel() < total:
            capacity = 1 << (max(1, total)-1).bit_length()
            host = torch.empty(capacity, dtype=self.dtype,
                               pin_memory=self.device.type == 'cuda')
            device = torch.empty(capacity, dtype=self.dtype, device=self.device)
            event = torch.cuda.Event() if self.device.type == 'cuda' else None
            slot = self.slots[index] = (host, device, event)
            self.allocations += 1
        host, device, event = slot
        result, offset = {}, 0
        for name, arr in arrays.items():
            host.numpy()[offset:offset+arr.size] = arr.reshape(-1)
            result[name] = device[offset:offset+arr.size].view(arr.shape)
            offset += arr.size
        device[:total].copy_(host[:total], non_blocking=self.device.type == 'cuda')
        if event is not None:
            event.record(torch.cuda.current_stream(self.device))
        self.uploads += 1
        self.bytes += total * host.element_size()
        return result


class ScratchBuffers:
    def __init__(self, device):
        self.device, self.buffers = device, {}

    def empty(self, name, shape, dtype):
        key = (name, tuple(shape), dtype)
        if key not in self.buffers:
            self.buffers[key] = torch.empty(shape, device=self.device, dtype=dtype)
        return self.buffers[key]
