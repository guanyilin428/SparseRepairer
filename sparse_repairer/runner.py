"""Packed Qwen3 forward, reusing HF weights but owning KV without DynamicCache."""
import torch
from .cache import PagedPool
from .attention import Attention
from .mixed_buckets import mixed_capacity


class Runner:
    def __init__(self, model, *, blocks=1024, page_size=64, budget=7,
                 policy='group_mean', backend='flashinfer', tensor_cores=False, cuda_graph=False,
                 mixed_graph=False, mixed_graph_max_tokens=512, attention_routing='reference',
                 metadata_reuse=False, plan_reuse=False, mixed_graph_intermediate=False):
        if attention_routing not in ('reference','views','packed'):
            raise ValueError('unknown attention routing mode')
        self.attention_routing = attention_routing
        if plan_reuse and (not metadata_reuse or tensor_cores or backend != 'flashinfer'):
            raise ValueError('plan reuse requires metadata reuse and FlashInfer CUDA-core decode')
        self.metadata_reuse, self.plan_reuse = metadata_reuse, plan_reuse
        cfg = model.config
        if cfg.model_type != 'qwen3' or getattr(model.model, 'has_sliding_layers', False):
            raise ValueError('runner supports full-attention Qwen3')
        # Default RoPE and static YaRN are the supported position encodings.
        if cfg.rope_parameters['rope_type'] not in ('default', 'yarn'):
            raise ValueError('only default RoPE or static YaRN is supported')
        self.model = model
        self.pool = PagedPool(cfg.num_hidden_layers, blocks, cfg.num_key_value_heads,
            page_size, cfg.head_dim, device=next(model.parameters()).device,
            dtype=next(model.parameters()).dtype, metadata_reuse=metadata_reuse)
        self.attention = Attention(self.pool, cfg.num_attention_heads, policy=policy,
            budget=budget, backend=backend, tensor_cores=tensor_cores,
            direct_output=attention_routing != 'reference', metadata_reuse=metadata_reuse,
            plan_reuse=plan_reuse)
        self.hq, self.hkv, self.dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.policy, self.backend = policy, backend
        self.cuda_graph = cuda_graph and backend=='flashinfer'
        self.graphs = {}
        self.graph_captures = self.graph_replays = 0
        self.mixed_graph = bool(mixed_graph and self.cuda_graph)
        self.mixed_graph_max_tokens = mixed_graph_max_tokens
        self.mixed_graph_intermediate = bool(mixed_graph_intermediate)
        self.mixed_graphs = {}
        self.mixed_graph_captures = self.mixed_graph_replays = 0
        self.mixed_real_rows = self.mixed_padded_rows = 0

    @torch.inference_mode()
    def warm_decode(self,max_length,max_batch):
        """Compile/capture buckets on synthetic zero KV, outside request timing.

        No real request shares these histories; all slots are released afterwards.
        New requests overwrite every visible prompt/suffix entry before reading it.
        """
        from .cache import Segment
        if self.pool.tables:raise ValueError('warmup requires an idle runner')
        for x in (self.pool.k,self.pool.v,self.pool.kmin,self.pool.kmax):x.zero_()
        for i in range(max_batch):self.pool.ensure(f'__warm{i}',max_length)
        contexts=[];end=self.pool.page_size
        while end<max_length:contexts.append(end);end*=2
        contexts.append(max_length)
        for b in range(1,max_batch+1):
            for end in contexts:
                for i in range(b):self.pool.lengths[f'__warm{i}']=end-1
                self.forward([Segment(f'__warm{i}',end-1,[0],self.policy!='dense') for i in range(b)])
        for i in range(max_batch):self.pool.release(f'__warm{i}')
        if self.pool.device.type=='cuda':torch.cuda.synchronize()

    @torch.inference_mode()
    def forward(self, segments, *, all_logits=False):
        restore = None
        if self.attention_routing == 'packed' and not all_logits:
            # Stable partition creates contiguous dense and sparse query spans.
            # Request ownership, causal lengths, selected pages, repair timing
            # and output order are unchanged. Full-logit debug calls retain the
            # caller's token-row order and use the ordinary path.
            def sparse(s):
                return (s.sparse and self.policy != 'dense' and len(s.tokens)==1
                        and s.end > self.attention.budget*self.pool.page_size)
            order = sorted(range(len(segments)), key=lambda i:sparse(segments[i]))
            if order != list(range(len(segments))):
                restore = [order.index(i) for i in range(len(segments))]
                segments = [segments[i] for i in order]
        batch = self.pool.prepare(segments, restore=restore)
        if self.cuda_graph and not all_logits and all(len(s.tokens)==1 for s in segments):
            sparse=[s.sparse and self.policy!='dense' and s.end>self.attention.budget*self.pool.page_size for s in segments]
            if all(sparse) or not any(sparse):
                from .graph import GraphDecode
                n=max((s.end+self.pool.page_size-1)//self.pool.page_size for s in segments)
                bucket=1 << (n-1).bit_length()
                key=(len(segments),bucket,all(sparse))
                if key not in self.graphs:self.graphs[key]=GraphDecode(self,batch,bucket,all(sparse))
                result=self.graphs[key].run(batch)
                self.pool.commit(batch)
                return result
        self.attention.prepare(batch)
        rows = len(batch['ids'])
        if self.mixed_graph and not all_logits and rows <= self.mixed_graph_max_tokens:
            from .mixed_graph import MixedGraph
            bucket = 1 << (rows-1).bit_length()
            if self.mixed_graph_intermediate:
                bucket = mixed_capacity(rows)
            key = (bucket, len(segments))
            if key not in self.mixed_graphs:
                self.mixed_graphs[key] = MixedGraph(self, bucket, len(segments))
            result = self.mixed_graphs[key].run(batch, self.attention)
        else:
            result=self.execute(batch,self.attention,all_logits=all_logits)
        self.pool.commit(batch)
        return result

    def execute(self,batch,attention,*,all_logits=False):
        h = self.model.model.embed_tokens(batch['ids'])
        cos, sin = self.model.model.rotary_emb(h[None], batch['positions'][None])
        cos, sin = cos[0, :, None], sin[0, :, None]
        from transformers.models.qwen3.modeling_qwen3 import rotate_half
        for index, layer in enumerate(self.model.model.layers):
            residual = h
            x = layer.input_layernorm(h)
            a = layer.self_attn
            q = a.q_norm(a.q_proj(x).view(-1, self.hq, self.dim))
            k = a.k_norm(a.k_proj(x).view(-1, self.hkv, self.dim))
            v = a.v_proj(x).view(-1, self.hkv, self.dim)
            q = q*cos + rotate_half(q)*sin
            k = k*cos + rotate_half(k)*sin
            if self.backend == 'flashinfer':
                from .kernels import write
                write(self.pool,index,k,v,batch,statistics=self.policy != 'dense')
            else:
                self.pool.write_reference(index,k,v,batch,statistics=self.policy != 'dense')
            value = attention.run(index,q)
            h = residual + a.o_proj(value.reshape(-1,self.hq*self.dim))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        if not all_logits:
            h = h[batch['last_indices']]
        return self.model.lm_head(self.model.model.norm(h)).float()
