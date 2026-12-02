"""Bucketed CUDA Graph pieces around dynamic paged attention.

The graph key depends on total query capacity and number of requests, not each
request's repair length, request order, page IDs, or repair/decode assignment.
Only row-independent model operations see padding. Attention, cache writes and
page statistics use exactly the real rows and original causal lengths.

Pieces share a private CUDA graph memory pool and must replay in capture order.
External buffers carry live values between pieces; no internal graph allocation
is consumed after a later piece has reused that pool. One runner is single-flight.
"""
import torch


class MixedGraph:
    def __init__(self, runner, capacity, requests):
        self.runner = runner
        self.capacity = capacity
        self.requests = requests
        p = runner.pool
        cfg = runner.model.config
        def zeros(*shape, dtype=p.dtype):
            return torch.zeros(shape, device=p.device, dtype=dtype)
        self.ids = zeros(capacity, dtype=torch.int64)
        self.positions = zeros(capacity, dtype=torch.int64)
        self.last_indices = zeros(requests, dtype=torch.int64)
        self.h = zeros(capacity, cfg.hidden_size)
        self.q = zeros(capacity, runner.hq, runner.dim)
        self.k = zeros(capacity, runner.hkv, runner.dim)
        self.v = zeros(capacity, runner.hkv, runner.dim)
        self.value = zeros(capacity, runner.hq, runner.dim)
        self.cos = zeros(capacity, 1, runner.dim)
        self.sin = zeros(capacity, 1, runner.dim)
        self.logits = zeros(requests, cfg.vocab_size, dtype=torch.float32)
        self.pieces = []
        self._capture()

    def _qkv(self, layer):
        from transformers.models.qwen3.modeling_qwen3 import rotate_half
        r = self.runner
        x = layer.input_layernorm(self.h)
        a = layer.self_attn
        q = a.q_norm(a.q_proj(x).view(-1, r.hq, r.dim))
        k = a.k_norm(a.k_proj(x).view(-1, r.hkv, r.dim))
        self.q.copy_(q*self.cos + rotate_half(q)*self.sin)
        self.k.copy_(k*self.cos + rotate_half(k)*self.sin)
        self.v.copy_(a.v_proj(x).view(-1, r.hkv, r.dim))

    def _first(self):
        model = self.runner.model.model
        self.h.copy_(model.embed_tokens(self.ids))
        cos, sin = model.rotary_emb(self.h[None], self.positions[None])
        self.cos.copy_(cos[0, :, None])
        self.sin.copy_(sin[0, :, None])
        self._qkv(model.layers[0])

    def _after_attention(self, index):
        r = self.runner
        layers = r.model.model.layers
        layer = layers[index]
        h = self.h + layer.self_attn.o_proj(self.value.reshape(self.capacity, -1))
        self.h.copy_(h + layer.mlp(layer.post_attention_layernorm(h)))
        if index+1 < len(layers):
            self._qkv(layers[index+1])
        else:
            last = self.h[self.last_indices]
            self.logits.copy_(r.model.lm_head(r.model.model.norm(last)).float())

    def _capture(self):
        # No attention/cache writes occur while warming or capturing these pieces.
        # Thus graph creation cannot change a live request's KV or RNG stream.
        stream = torch.cuda.Stream(device=self.runner.pool.device)
        stream.wait_stream(torch.cuda.current_stream())
        functions = [self._first] + [
            lambda i=i: self._after_attention(i)
            for i in range(len(self.runner.model.model.layers))]
        with torch.cuda.stream(stream):
            for _ in range(2):
                for fn in functions:
                    fn()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        pool = torch.cuda.graph_pool_handle()
        for fn in functions:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                fn()
            self.pieces.append(graph)
        self.runner.mixed_graph_captures += 1
        self.runner.graph_captures += len(self.pieces)

    def run(self, batch, attention):
        from .kernels import write
        n = len(batch['ids'])
        if n > self.capacity or len(batch['segments']) != self.requests:
            raise ValueError('mixed graph capacity mismatch')
        self.ids[:n].copy_(batch['ids'])
        self.positions[:n].copy_(batch['positions'])
        self.last_indices.copy_(batch['last_indices'])
        # Unused rows stay row-local throughout the graph; they never reach
        # attention, cache mutation, sampling, or entropy gating.
        self.pieces[0].replay()
        r = self.runner
        for i, piece in enumerate(self.pieces[1:]):
            write(r.pool, i, self.k[:n], self.v[:n], batch,
                  statistics=r.policy != 'dense')
            value = attention.run(i, self.q[:n])
            self.value[:n].copy_(value)
            piece.replay()
        r.mixed_graph_replays += 1
        r.mixed_real_rows += n
        r.mixed_padded_rows += self.capacity-n
        r.graph_replays += len(self.pieces)
        return self.logits
