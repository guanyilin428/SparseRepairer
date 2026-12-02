"""One physical KV pool; dense and sparse attention use views of the same bytes."""
from dataclasses import dataclass
import math
import torch


@dataclass
class Segment:
    request: str
    start: int
    tokens: list[int]
    sparse: bool = False

    @property
    def end(self):
        return self.start + len(self.tokens)


class PagedPool:
    def __init__(self, layers, blocks, kv_heads, page_size, head_dim, *, device, dtype,
                 metadata_reuse=False):
        self.layers, self.blocks, self.kv_heads = layers, blocks, kv_heads
        self.page_size, self.head_dim = page_size, head_dim
        self.device, self.dtype = torch.device(device), dtype
        shape = (layers, blocks, kv_heads, page_size, head_dim)
        self.k = torch.empty(shape, device=device, dtype=dtype)
        self.v = torch.empty_like(self.k)
        self.kmin = torch.empty((layers, blocks, kv_heads, head_dim), device=device, dtype=dtype)
        self.kmax = torch.empty_like(self.kmin)
        self.free = list(reversed(range(blocks)))
        self.tables, self.lengths = {}, {}
        from .metadata import MetadataArena
        self.metadata = MetadataArena(self.device) if metadata_reuse else None

    def ensure(self, request, length):
        pages = self.tables.setdefault(request, [])
        needed = math.ceil(length / self.page_size) - len(pages)
        if needed > len(self.free):
            raise MemoryError(f'KV pool exhausted: need {needed}, free {len(self.free)} blocks')
        pages.extend(self.free.pop() for _ in range(max(0, needed)))
        self.lengths.setdefault(request, 0)
        return pages

    def truncate(self, request, length):
        if not 0 <= length <= self.lengths[request]:
            raise ValueError('invalid repair boundary')
        # Keep allocation while replacing a suffix; only the visible prefix changes.
        self.lengths[request] = length

    def release(self, request):
        self.free.extend(self.tables.pop(request))
        del self.lengths[request]

    def dense_view(self, layer):
        return self.k[layer], self.v[layer]  # HND: [physical block, Hkv, P, D]

    def sparse_view(self, layer):
        shape = (self.blocks * self.kv_heads, self.page_size, 1, self.head_dim)
        return self.k[layer].view(shape), self.v[layer].view(shape)

    def gather(self, layer, request):
        """Reference/debug only. Production kernels directly address the pool."""
        n = self.lengths[request]
        ids = self.tables[request][:math.ceil(n / self.page_size)]
        return tuple(x[layer, ids].transpose(1, 2).reshape(-1, self.kv_heads, self.head_dim)[:n]
                     for x in (self.k, self.v))

    def prepare(self, segments, restore=None):
        if not segments or len({s.request for s in segments}) != len(segments):
            raise ValueError('a batch needs unique nonempty request segments')
        for s in segments:
            if not s.tokens or s.start != self.lengths.get(s.request, 0):
                raise ValueError('append at visible length; truncate explicitly before repair')
        # Preflight the whole allocation before any mutation.
        required = sum(max(0, math.ceil(s.end/self.page_size)-len(self.tables.get(s.request, []))) for s in segments)
        if required > len(self.free):
            raise MemoryError('batch exceeds KV pool capacity')
        pages, positions, offsets, token_ids, ends, touched = [], [], [0], [], [], []
        for s in segments:
            table = self.ensure(s.request, s.end)
            off = len(token_ids)
            token_ids.extend(s.tokens)
            positions.extend(range(s.start, s.end))
            pages.extend(table[p//self.page_size] for p in range(s.start, s.end))
            for p in range(s.start//self.page_size, math.ceil(s.end/self.page_size)):
                touched.append((table[p], p*self.page_size, s.start, s.end, off))
            offsets.append(len(token_ids)); ends.append(s.end)
        last = [offsets[i+1]-1 for i in restore] if restore is not None else [x-1 for x in offsets[1:]]
        fields = dict(ids=token_ids, positions=positions, token_pages=pages,
                      touched=touched, last_indices=last)
        tensors = self.metadata.upload(**fields) if self.metadata else {
            k: torch.tensor(v, device=self.device, dtype=torch.int64) for k,v in fields.items()}
        return dict(segments=segments, offsets=offsets, ends=ends, **tensors)

    def commit(self, batch):
        for s in batch['segments']:
            self.lengths[s.request] = s.end

    def write_reference(self, layer, k, v, batch, statistics=True):
        off = batch['positions'] % self.page_size
        self.k[layer, batch['token_pages'], :, off, :] = k
        self.v[layer, batch['token_pages'], :, off, :] = v
        if statistics:
            for physical, begin, start, end, token_offset in batch['touched'].tolist():
                valid = min(self.page_size, end-begin)
                self.kmin[layer, physical] = self.k[layer, physical, :, :valid].amin(1)
                self.kmax[layer, physical] = self.k[layer, physical, :, :valid].amax(1)
