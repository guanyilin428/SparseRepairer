"""One CPU-known plan per packed forward, reused by all Transformer layers."""
import math
import torch


def select_reference(q, pool, layer, tables, lengths, budget, policy):
    group = q.shape[1]//pool.kv_heads
    if policy == 'group_mean':
        query = q.float().view(q.shape[0], pool.kv_heads, group, pool.head_dim).mean(2)
        mapping = torch.arange(pool.kv_heads, device=q.device)
    else:
        query = q.float()
        mapping = torch.arange(q.shape[1], device=q.device)//group
    lo = pool.kmin[layer, tables][:, :, mapping].transpose(1, 2).float()
    hi = pool.kmax[layer, tables][:, :, mapping].transpose(1, 2).float()
    scores = torch.maximum(query[:, :, None]*lo, query[:, :, None]*hi).sum(-1)
    page = torch.arange(tables.shape[1], device=q.device)
    counts = (lengths+pool.page_size-1)//pool.page_size
    scores = scores.masked_fill(page[None, None] >= counts[:, None, None], -torch.inf)
    scores = scores.masked_fill(page[None, None] == counts[:, None, None]-1, torch.inf)
    selected = scores.argsort(dim=-1, descending=True, stable=True)[..., :budget].sort(-1).values
    physical = tables[:, None, :].expand(-1, query.shape[1], -1).gather(2, selected)
    return selected, physical*pool.kv_heads+mapping[None, :, None]


class Attention:
    def __init__(self, pool, query_heads, *, policy='group_mean', budget=7,
                 backend='flashinfer', tensor_cores=False, direct_output=False,
                 metadata_reuse=False, plan_reuse=False):
        if policy not in ('dense', 'per_head', 'group_mean'):
            raise ValueError('unknown selection policy')
        self.pool, self.hq, self.policy, self.budget = pool, query_heads, policy, budget
        self.backend, self.tensor_cores = backend, tensor_cores
        self.direct_output = direct_output
        self.plan_calls = 0
        from .metadata import MetadataArena, ScratchBuffers
        from .plan_reuse import DecodePlanner
        self.metadata_reuse = metadata_reuse
        self.meta64 = MetadataArena(pool.device)
        self.meta32 = MetadataArena(pool.device, torch.int32)
        self.scratch = ScratchBuffers(pool.device)
        self.planner = DecodePlanner(plan_reuse)
        if backend == 'flashinfer':
            import flashinfer
            self.workspace = torch.zeros(128*1024*1024, device=pool.device, dtype=torch.uint8)
            self.decode = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self.workspace, kv_layout='HND', use_tensor_cores=tensor_cores, backend='fa2')
            self.prefill = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self.workspace, kv_layout='HND', backend='fa2')
            self.sparse = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self.workspace, kv_layout='NHD', use_tensor_cores=tensor_cores, backend='fa2')

    def prepare(self, batch):
        if self.metadata_reuse:
            return self._prepare_metadata(batch)
        p = self.pool
        self.batch = batch
        self.sparse_segments, self.dense_segments = [], []
        for i, s in enumerate(batch['segments']):
            sparse = s.sparse and self.policy != 'dense' and len(s.tokens) == 1 and s.end > self.budget*p.page_size
            (self.sparse_segments if sparse else self.dense_segments).append(i)
        self.sparse_positions = torch.tensor([batch['offsets'][i] for i in self.sparse_segments], device=p.device)
        self.dense_positions = torch.tensor([j for i in self.dense_segments
            for j in range(batch['offsets'][i], batch['offsets'][i+1])], device=p.device)
        def contiguous_slice(indices):
            if not indices or indices[-1]-indices[0]+1 != len(indices): return None
            return slice(batch['offsets'][indices[0]], batch['offsets'][indices[-1]+1])
        self.dense_slice = contiguous_slice(self.dense_segments)
        self.sparse_slice = contiguous_slice(self.sparse_segments)
        if self.sparse_segments:
            selected = [batch['segments'][i] for i in self.sparse_segments]
            counts = [math.ceil(s.end/p.page_size) for s in selected]
            n = 1 << (max(counts)-1).bit_length()
            self.tables = torch.tensor([p.tables[s.request][:c]+[0]*(n-c)
                for s,c in zip(selected, counts)], device=p.device, dtype=torch.int64)
            self.lengths = torch.tensor([s.end for s in selected], device=p.device, dtype=torch.int32)
            rows = p.kv_heads if self.policy == 'group_mean' else self.hq
            shape = (len(selected), rows, self.budget)
            self.indices = torch.empty(shape, device=p.device, dtype=torch.int32)
            self.logical = torch.empty_like(self.indices)
            self.scores = torch.empty((len(selected)*rows, n), device=p.device)
            if self.backend == 'flashinfer':
                indptr = torch.arange(len(selected)*rows+1, dtype=torch.int32)*self.budget
                last = torch.tensor([(s.end-1)%p.page_size+1 for s in selected for _ in range(rows)], dtype=torch.int32)
                self.sparse.plan(indptr, self.indices.view(-1), last,
                    self.hq//p.kv_heads if self.policy == 'group_mean' else 1, 1,
                    p.head_dim, p.page_size, q_data_type=p.dtype, kv_data_type=p.dtype)
                self.plan_calls += 1
        if self.dense_segments and self.backend == 'flashinfer':
            selected = [batch['segments'][i] for i in self.dense_segments]
            counts = [math.ceil(s.end/p.page_size) for s in selected]
            indptr = torch.tensor([0]+list(__import__('itertools').accumulate(counts)), dtype=torch.int32)
            indices = torch.tensor([j for s,c in zip(selected,counts) for j in p.tables[s.request][:c]],
                                   device=p.device, dtype=torch.int32)
            last = torch.tensor([(s.end-1)%p.page_size+1 for s in selected], dtype=torch.int32)
            self.dense_is_decode = all(len(s.tokens) == 1 for s in selected)
            if self.dense_is_decode:
                self.decode.plan(indptr, indices, last, self.hq, p.kv_heads, p.head_dim, p.page_size,
                                 q_data_type=p.dtype, kv_data_type=p.dtype)
            else:
                qo = torch.tensor([0]+list(__import__('itertools').accumulate(len(s.tokens) for s in selected)), dtype=torch.int32)
                self.prefill.plan(qo, indptr, indices, last, self.hq, p.kv_heads,
                                  p.head_dim, p.page_size, causal=True,
                                  q_data_type=p.dtype, kv_data_type=p.dtype)
            self.plan_calls += 1

    def _prepare_metadata(self, batch):
        from itertools import accumulate
        from .plan_reuse import plan_with_host_lease
        p = self.pool
        self.batch = batch
        self.sparse_segments, self.dense_segments = [], []
        for i, s in enumerate(batch['segments']):
            sparse = s.sparse and self.policy != 'dense' and len(s.tokens) == 1 and s.end > self.budget*p.page_size
            (self.sparse_segments if sparse else self.dense_segments).append(i)
        def contiguous_slice(indices):
            if not indices or indices[-1]-indices[0]+1 != len(indices): return None
            return slice(batch['offsets'][indices[0]], batch['offsets'][indices[-1]+1])
        self.dense_slice = contiguous_slice(self.dense_segments)
        self.sparse_slice = contiguous_slice(self.sparse_segments)
        fields64 = dict(
            sparse_positions=[batch['offsets'][i] for i in self.sparse_segments],
            dense_positions=[j for i in self.dense_segments for j in range(batch['offsets'][i],batch['offsets'][i+1])])
        fields32 = {}
        if self.sparse_segments:
            selected = [batch['segments'][i] for i in self.sparse_segments]
            counts = [math.ceil(s.end/p.page_size) for s in selected]
            n = 1 << (max(counts)-1).bit_length()
            rows = p.kv_heads if self.policy == 'group_mean' else self.hq
            fields64['tables'] = [p.tables[s.request][:c]+[0]*(n-c) for s,c in zip(selected,counts)]
            fields32['lengths'] = [s.end for s in selected]
            fields32['sparse_last'] = [(s.end-1)%p.page_size+1 for s in selected for _ in range(rows)]
            shape = (len(selected), rows, self.budget)
            self.indices = self.scratch.empty('indices',shape,torch.int32)
            self.logical = self.scratch.empty('logical',shape,torch.int32)
            self.scores = self.scratch.empty('scores',(len(selected)*rows,n),torch.float32)
            sparse_indptr = torch.arange(len(selected)*rows+1,dtype=torch.int32)*self.budget
        if self.dense_segments and self.backend == 'flashinfer':
            dense = [batch['segments'][i] for i in self.dense_segments]
            counts = [math.ceil(s.end/p.page_size) for s in dense]
            dense_indptr = torch.tensor([0]+list(accumulate(counts)),dtype=torch.int32)
            fields32['dense_indices'] = [j for s,c in zip(dense,counts) for j in p.tables[s.request][:c]]
            fields32['dense_last'] = [(s.end-1)%p.page_size+1 for s in dense]
            self.dense_is_decode = all(len(s.tokens)==1 for s in dense)
        meta64 = self.meta64.upload(**fields64)
        meta32 = self.meta32.upload(**fields32) if fields32 else {}
        self.sparse_positions = meta64['sparse_positions']
        self.dense_positions = meta64['dense_positions']
        if self.sparse_segments:
            self.tables, self.lengths = meta64['tables'], meta32['lengths']
            if self.backend == 'flashinfer':
                before = self.planner.calls
                self.planner.plan(self.sparse,sparse_indptr,self.indices.view(-1),
                    torch.tensor(fields32['sparse_last'],dtype=torch.int32),
                    self.hq//p.kv_heads if self.policy=='group_mean' else 1,1,p.head_dim,p.page_size,
                    dtype=p.dtype,last_device=meta32['sparse_last'])
                self.plan_calls += self.planner.calls-before
        if self.dense_segments and self.backend == 'flashinfer':
            last = torch.tensor(fields32['dense_last'],dtype=torch.int32)
            if self.dense_is_decode:
                before = self.planner.calls
                self.planner.plan(self.decode,dense_indptr,meta32['dense_indices'],last,
                    self.hq,p.kv_heads,p.head_dim,p.page_size,dtype=p.dtype,last_device=meta32['dense_last'])
                self.plan_calls += self.planner.calls-before
            else:
                qo = torch.tensor([0]+list(accumulate(len(s.tokens) for s in dense)),dtype=torch.int32)
                plan_with_host_lease(self.prefill,qo,dense_indptr,meta32['dense_indices'],last,self.hq,p.kv_heads,
                    p.head_dim,p.page_size,causal=True,q_data_type=p.dtype,kv_data_type=p.dtype)
                self.plan_calls += 1

    def run(self, layer, q):
        p = self.pool
        if self.backend == 'torch':
            return self.reference(layer, q)
        from .kernels import select
        out = torch.empty_like(q)
        if self.dense_segments:
            wrapper = self.decode if self.dense_is_decode else self.prefill
            if self.direct_output and self.dense_slice is not None:
                wrapper.run(q[self.dense_slice], p.dense_view(layer), out=out[self.dense_slice])
            else:
                dq = q[self.dense_positions].contiguous()
                out[self.dense_positions] = wrapper.run(dq, p.dense_view(layer))
        if self.sparse_segments:
            direct = self.direct_output and self.sparse_slice is not None
            sq = q[self.sparse_slice] if direct else q[self.sparse_positions].contiguous()
            select(sq, p, layer, self.tables, self.lengths, self.budget, self.policy,
                   self.indices, self.logical, self.scores)
            group = self.hq//p.kv_heads if self.policy == 'group_mean' else 1
            if direct:
                self.sparse.run(sq.reshape(-1, group, p.head_dim), p.sparse_view(layer),
                    out=out[self.sparse_slice].view(-1, group, p.head_dim))
            else:
                values = self.sparse.run(sq.reshape(-1, group, p.head_dim), p.sparse_view(layer))
                out[self.sparse_positions] = values.view_as(sq)
        return out

    def reference(self, layer, q):
        p = self.pool
        out = torch.empty_like(q)
        selections = {}
        if self.sparse_segments:
            selected, physical = select_reference(q[self.sparse_positions], p, layer,
                self.tables, self.lengths, self.budget, self.policy)
            selections = dict(zip(self.sparse_segments, selected))
            self.logical.copy_(selected); self.indices.copy_(physical)
        mapping = torch.arange(self.hq, device=q.device)//(self.hq//p.kv_heads)
        for i, s in enumerate(self.batch['segments']):
            pages = p.tables[s.request][:math.ceil(s.end/p.page_size)]
            k,v = (x[layer, pages].transpose(1,2).reshape(-1,p.kv_heads,p.head_dim)[:s.end]
                   for x in (p.k,p.v))
            qq = q[self.batch['offsets'][i]:self.batch['offsets'][i+1]]
            positions = torch.arange(s.start,s.end,device=q.device)
            keys = torch.arange(s.end,device=q.device)
            mask = (keys[None,:] <= positions[:,None])[None].expand(self.hq,-1,-1)
            if i in selections:
                chosen = selections[i]
                if self.policy == 'group_mean': chosen = chosen.repeat_interleave(self.hq//p.kv_heads,0)
                allowed = (keys[None,:,None]//p.page_size == chosen[:,None,:]).any(-1)
                mask = mask & allowed[:,None,:]
            logits = torch.einsum('thd,shd->hts',qq.float(),k[:,mapping].float())/math.sqrt(p.head_dim)
            probs = logits.masked_fill(~mask,-torch.inf).softmax(-1)
            out[self.batch['offsets'][i]:self.batch['offsets'][i+1]] = torch.einsum('hts,shd->thd',probs,v[:,mapping].float()).to(q.dtype)
        return out
