"""Plan reuse for the pinned FlashInfer CUDA-core fa2 decode implementation.

Its scheduling function consumes page indptr, but not physical page IDs or
last-page lengths. Those runtime tensors must still be updated every forward.
Never apply this shortcut to tensor-core decode or prefill planning.
"""
import hashlib
from pathlib import Path
import torch

DECODE_SHA256 = 'd82d107a644596a9349780b839b34e690c50169ea4cea3d0ee02b78e9dc88c1a'


def plan_with_host_lease(wrapper, *args, **kwargs):
    """Protect FlashInfer's internal pinned schedule buffer until DMA finishes.

    The C++ planner writes the same page-locked workspace then cudaMemcpyAsyncs
    it. A later CPU plan must not overwrite it while that copy is still queued
    behind earlier GPU work. Device buffers remain ordered on the current stream.
    """
    device = getattr(wrapper, 'device', torch.device('cpu'))
    if device.type != 'cuda':
        return wrapper.plan(*args, **kwargs)
    event = getattr(wrapper, '_plan_copy_done', None)
    if event is None:
        event = wrapper._plan_copy_done = torch.cuda.Event()
    else:
        event.synchronize()
    result = wrapper.plan(*args, **kwargs)
    event.record(torch.cuda.current_stream(device))
    return result


class DecodePlanner:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.previous = {}
        self.calls = self.hits = 0
        if enabled:
            import flashinfer.decode
            source = Path(flashinfer.decode.__file__)
            if hashlib.sha256(source.read_bytes()).hexdigest() != DECODE_SHA256:
                raise RuntimeError('FlashInfer decode source changed; revalidate plan reuse first')

    def plan(self, wrapper, indptr, indices, last_cpu, heads, kv_heads, dim, page,
             *, dtype, last_device=None):
        key = (tuple(indptr.tolist()), heads, kv_heads, dim, page, dtype)
        old = self.previous.get(wrapper)
        if self.enabled and wrapper._use_tensor_cores:
            raise ValueError('plan reuse is only validated for CUDA-core decode')
        if self.enabled and old == key:
            if last_device is None:
                raise ValueError('reused plan requires fresh device last-page lengths')
            if wrapper.is_cuda_graph_enabled:
                wrapper._paged_kv_last_page_len_buf.copy_(last_device)
                # The caller already refreshed the fixed graph indices buffer.
                if indices.data_ptr() != wrapper._paged_kv_indices_buf.data_ptr():
                    raise ValueError('graph page-index buffer must retain its address')
            else:
                wrapper._paged_kv_indices_buf = indices
                wrapper._paged_kv_last_page_len_buf = last_device
            self.hits += 1
            return
        plan_with_host_lease(wrapper, indptr, indices, last_cpu, heads, kv_heads, dim, page,
                     q_data_type=dtype, kv_data_type=dtype)
        self.calls += 1
        if self.enabled:
            self.previous[wrapper] = key
