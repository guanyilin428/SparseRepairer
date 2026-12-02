# SparseRepairer: entropy-triggered KV repair for sparse decode attention

SparseRepairer is a decode-time technique for long reasoning generations. The model
decodes with block-sparse attention over a paged KV cache. Tokens produced this
way leave approximate KV entries behind, and the error compounds over thousands
of reasoning tokens. When the next-token entropy rises above a threshold, SparseRepairer
re-runs the unrepaired suffix through one dense forward, overwrites those KV
entries in place, and samples the next token from the repaired logits.
Generated tokens never change; only their cached states do.

This repository is the serving engine: a small single-GPU runtime with
continuous batching, Triton kernels for page statistics and selection,
FlashInfer attention, and CUDA-graph decode.

## What is in the engine

| Piece | Where | Notes |
|---|---|---|
| Paged KV pool | `sparse_repairer/cache.py` | One allocation per layer. Dense (HND) and sparse views address the same bytes, so sparse decode never gathers or copies history. |
| KV write + page statistics kernel | `sparse_repairer/kernels.py` `_write` | Fused Triton kernel: writes new K/V and updates per-page key min/max in the same pass. Partial pages use only valid keys. |
| Page scoring + top-k kernels | `sparse_repairer/kernels.py` `_score`, `_topk` | Quest upper-bound score per page, deterministic top-k (ties pick the earlier page), latest page always kept. Per-head or one shared selection per GQA group. |
| Sparse attention | `sparse_repairer/attention.py` | Calls FlashInfer paged decode with one virtual request per (request, KV head), so the page table carries the selection. |
| Repair scheduling | `sparse_repairer/scheduler.py` | Each request is in prefill, decode or repair. All three share one packed forward; a request cannot sample until its repair finishes. Triggers: entropy threshold with minimum/maximum gap, or periodic every N tokens. |
| CUDA graphs | `sparse_repairer/graph.py`, `mixed_graph.py` | Decode and mixed prefill/repair graphs with fixed metadata buffers; FlashInfer plans are reused across layers and steps. |
| Checkpointing | `sparse_repairer/checkpoint.py` | Exact save/restore of in-flight requests, including mid-repair. |
| HTTP service | `server.py` | Minimal queued JSON API on the same scheduler. |

## Install

Tested with Python 3.11, PyTorch 2.11 (CUDA 13), Transformers 5.12, Triton 3.6
and FlashInfer 0.6.18.

```bash
pip install -e .
```

The CPU reference path (`backend='torch'`) needs only PyTorch and Transformers.

## Quick start

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sparse_repairer.runner import Runner
from sparse_repairer.scheduler import Scheduler, Request

name = 'Qwen/Qwen3-8B'
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
tok = AutoTokenizer.from_pretrained(name)

# 4096 pages of 64 tokens; each query head attends to its 7 best pages (448 tokens).
runner = Runner(model, blocks=4096, page_size=64, budget=7, policy='per_head',
                cuda_graph=True, mixed_graph=True, attention_routing='packed',
                metadata_reuse=True, plan_reuse=True)
sched = Scheduler(runner, concurrency=8, token_budget=512, prefill_chunk=256,
                  repair_chunk=64, threshold=0.5, minimum=8,
                  eos_ids={tok.eos_token_id})

ids = tok.apply_chat_template([{'role': 'user', 'content': 'Compute 17 * 23.'}],
                              tokenize=True, return_dict=False,
                              add_generation_prompt=True)
sched.submit(Request('r0', ids, max_new=4096, seed=20260830, method='sparse_repairer'))
out = sched.run()
print(tok.decode(out['requests'][0]['tokens']))
print(len(out['requests'][0]['repairs']), 'repairs')
```

`method` is `sparse_repairer` (entropy-triggered repair), `sparse` (no repair),
`periodicN` (repair every N tokens) or `dense`. Dense requests need a runner
built with `policy='dense'`.

## Serving

```bash
python server.py --model Qwen/Qwen3-8B --method sparse_repairer

curl http://127.0.0.1:8099/v1/generate -H 'Content-Type: application/json' \
  -d '{"prompt": "Compute 17 + 25.", "max_new_tokens": 512, "seed": 20260830}'
```

`POST /v1/generate` returns a request id; poll `GET /v1/requests/<id>` for the
tokens, text, timings and repair count. This is a research interface, not an
OpenAI-compatible streaming API.

## Tests

```bash
cd tests && python -m unittest discover -v .               # CPU
python scripts/validate_kernels.py                         # GPU, no checkpoint
python scripts/validate_real_model.py --model Qwen/Qwen3-8B   # full GPU
```

The CPU tests compare the packed forward with unmodified Hugging Face Qwen3,
check that repair restores dense KV and leaves the prefix untouched, and check
that tokens and repair positions do not depend on batch size or chunking.
`validate_real_model.py` repeats this on a real checkpoint with FlashInfer,
Triton and CUDA graphs enabled, and compares the scheduler with an independent
serial replay loop (tokens, RNG state and KV must match exactly).

## Limits

- Only full-attention Qwen3 checkpoints are supported (default RoPE or static
  YaRN). The runner reuses the Hugging Face weights and
  implements the forward itself.
- Sparse attention keeps the whole history in memory. SparseRepairer reduces attention
  compute, not KV memory.
- Admission reserves each request's worst-case KV footprint.
- Plan reuse is tied to the FlashInfer 0.6.18 decode implementation and checks
  its source hash before enabling itself.
- No tensor parallelism, quantization, or streaming.

## Design notes

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how one forward packs prefill,
  decode and repair, and how the kernels address the pool.

## Acknowledgements

Page selection follows [Quest](https://arxiv.org/abs/2406.10774). Group-level
selection and periodic rectification follow
[ReSA](https://github.com/microsoft/unilm/tree/master/ReSA).
Attention kernels are from [FlashInfer](https://github.com/flashinfer-ai/flashinfer).
