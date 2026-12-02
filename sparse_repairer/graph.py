"""Pure decode graph with stable buffers and explicit FlashInfer plan signatures.

New scalar scheduling plans get new graphs. Device metadata and physical page
IDs update before replay, so requests may change slots and cross page boundaries.
Mixed prefill/repair stays in the packed eager runner.
"""
from itertools import accumulate
import torch
from .attention import Attention


class GraphDecode:
    def __init__(self,runner,batch,bucket,sparse):
        import flashinfer
        self.runner,self.pool=runner,runner.pool
        self.b,self.bucket,self.is_sparse=len(batch['segments']),bucket,sparse
        self.batch={k:(v.clone() if isinstance(v,torch.Tensor) else v) for k,v in batch.items()}
        p=self.pool
        self.attn=Attention(p,runner.hq,policy=runner.policy,budget=runner.attention.budget,backend='torch')
        self.attn.backend='flashinfer'
        self.attn.batch=self.batch
        positions=torch.arange(self.b,device=p.device)
        self.attn.sparse_segments=list(range(self.b)) if sparse else []
        self.attn.dense_segments=[] if sparse else list(range(self.b))
        self.attn.sparse_positions=positions
        self.attn.dense_positions=positions
        self.attn.dense_is_decode=True
        rows=p.kv_heads if runner.policy=='group_mean' else runner.hq
        virtual=self.b*rows if sparse else self.b
        indices_count=virtual*self.attn.budget if sparse else self.b*bucket
        self.indptr=torch.empty(virtual+1,device=p.device,dtype=torch.int32)
        self.indices=torch.zeros(indices_count,device=p.device,dtype=torch.int32)
        self.last=torch.empty(virtual,device=p.device,dtype=torch.int32)
        self.wrapper=flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            runner.attention.workspace,kv_layout='NHD' if sparse else 'HND',
            use_cuda_graph=True,use_tensor_cores=runner.attention.tensor_cores,backend='fa2',
            paged_kv_indptr_buffer=self.indptr,paged_kv_indices_buffer=self.indices,
            paged_kv_last_page_len_buffer=self.last)
        if sparse:
            self.attn.sparse=self.wrapper
            self.attn.indices=self.indices.view(self.b,rows,self.attn.budget)
            self.attn.logical=torch.empty_like(self.attn.indices)
            self.attn.tables=torch.zeros((self.b,bucket),device=p.device,dtype=torch.int64)
            self.attn.lengths=torch.empty(self.b,device=p.device,dtype=torch.int32)
            self.attn.scores=torch.empty((virtual,bucket),device=p.device)
        else:self.attn.decode=self.wrapper
        self.captured={}
        from .metadata import MetadataArena
        self.meta64 = MetadataArena(p.device)
        self.meta32 = MetadataArena(p.device,torch.int32)

    def prepare(self,batch):
        if self.runner.metadata_reuse:
            return self._prepare_metadata(batch)
        p=self.pool
        for key in ('ids','positions','token_pages','touched','last_indices'):
            self.batch[key].copy_(batch[key])
        segments=batch['segments']
        counts=[(s.end+p.page_size-1)//p.page_size for s in segments]
        if self.is_sparse:
            rows=p.kv_heads if self.runner.policy=='group_mean' else self.runner.hq
            tables=[p.tables[s.request][:c]+[0]*(self.bucket-c) for s,c in zip(segments,counts)]
            self.attn.tables.copy_(torch.tensor(tables,device=p.device,dtype=torch.int64))
            self.attn.lengths.copy_(torch.tensor(batch['ends'],device=p.device,dtype=torch.int32))
            indptr=torch.arange(self.b*rows+1,dtype=torch.int32)*self.attn.budget
            last=torch.tensor([(s.end-1)%p.page_size+1 for s in segments for _ in range(rows)],dtype=torch.int32)
            heads=self.runner.hq//p.kv_heads if self.runner.policy=='group_mean' else 1
            self.wrapper.plan(indptr,self.indices,last,heads,1,p.head_dim,p.page_size,
                q_data_type=p.dtype,kv_data_type=p.dtype)
        else:
            values=[j for s,c in zip(segments,counts) for j in p.tables[s.request][:c]]
            self.indices[:len(values)].copy_(torch.tensor(values,device=p.device,dtype=torch.int32))
            indptr=torch.tensor([0]+list(accumulate(counts)),dtype=torch.int32)
            last=torch.tensor([(s.end-1)%p.page_size+1 for s in segments],dtype=torch.int32)
            self.wrapper.plan(indptr,self.indices[:len(values)],last,self.runner.hq,p.kv_heads,
                p.head_dim,p.page_size,q_data_type=p.dtype,kv_data_type=p.dtype)
        self.runner.attention.plan_calls+=1
        # These are CPU scalar kernel arguments, not GPU tensor reads. CUDA graph
        # buffer pointers stay fixed; any changed plan scalar causes recapture.
        return tuple(self.wrapper._plan_info)

    def _prepare_metadata(self,batch):
        p=self.pool
        for key in ('ids','positions','token_pages','touched','last_indices'):
            self.batch[key].copy_(batch[key])
        segments=batch['segments']
        counts=[(s.end+p.page_size-1)//p.page_size for s in segments]
        if self.is_sparse:
            rows=p.kv_heads if self.runner.policy=='group_mean' else self.runner.hq
            tables=[p.tables[s.request][:c]+[0]*(self.bucket-c) for s,c in zip(segments,counts)]
            self.attn.tables.copy_(self.meta64.upload(tables=tables)['tables'])
            lasts=[(s.end-1)%p.page_size+1 for s in segments for _ in range(rows)]
            meta=self.meta32.upload(lengths=batch['ends'],last=lasts)
            self.attn.lengths.copy_(meta['lengths'])
            indptr=torch.arange(self.b*rows+1,dtype=torch.int32)*self.attn.budget
            heads=self.runner.hq//p.kv_heads if self.runner.policy=='group_mean' else 1
            kvheads=1
            indices=self.indices
        else:
            values=[j for s,c in zip(segments,counts) for j in p.tables[s.request][:c]]
            lasts=[(s.end-1)%p.page_size+1 for s in segments]
            meta=self.meta32.upload(indices=values,last=lasts)
            self.indices[:len(values)].copy_(meta['indices'])
            indices=self.indices[:len(values)]
            indptr=torch.tensor([0]+list(accumulate(counts)),dtype=torch.int32)
            heads,kvheads=self.runner.hq,p.kv_heads
        planner=self.runner.attention.planner
        before=planner.calls
        planner.plan(self.wrapper,indptr,indices,torch.tensor(lasts,dtype=torch.int32),
                     heads,kvheads,p.head_dim,p.page_size,dtype=p.dtype,last_device=meta['last'])
        self.runner.attention.plan_calls+=planner.calls-before
        return tuple(self.wrapper._plan_info)

    def run(self,batch):
        signature=self.prepare(batch)
        if signature not in self.captured:
            stream=torch.cuda.Stream(device=self.pool.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):self.runner.execute(self.batch,self.attn)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                logits=self.runner.execute(self.batch,self.attn)
            self.captured[signature]=(graph,logits)
            self.runner.graph_captures+=1
        graph,logits=self.captured[signature]
        graph.replay()
        self.runner.graph_replays+=1
        return logits
