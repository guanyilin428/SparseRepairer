# Architecture

## One forward, three kinds of work

A request is always in one of three states.

| State | Tokens per step | Attention | Writes KV |
|---|---|---|---|
| prefill | a chunk of the prompt | dense, causal | yes |
| decode | the last sampled token | sparse over selected pages | yes (approximate) |
| repair | a chunk of the generated suffix | dense, causal | yes, overwriting the approximate entries |

`Scheduler._work` builds one `Segment` per active request and the runner packs
all segments into a single token batch. Projections, MLPs and normalisation run
once over the packed rows. Only the attention call splits rows into a dense
group and a sparse group. A repairing request therefore does not stall the
others: its replay chunk rides in the same forward as their decode tokens.

```
segments   [A: prefill 256] [B: decode 1] [C: repair 64] [D: decode 1]
packed rows ───────────────────────────────────────────────────────────
embed, norm, q/k/v projection, RoPE          (all rows together)
KV write + page statistics                   (Triton, all rows)
attention   dense rows  A, C  -> FlashInfer paged prefill
            sparse rows B, D  -> page scoring, top-k, FlashInfer paged decode
o_proj, MLP                                  (all rows together)
logits for the last row of each segment
```

## The pool

`PagedPool` holds one tensor per layer of shape
`[blocks, kv_heads, page_size, head_dim]` for K and for V, plus per-page key
minimum and maximum of shape `[blocks, kv_heads, head_dim]`. Each request owns
a list of physical page ids and a visible length.

The same bytes are read through two views:

- dense: `[block, Hkv, P, D]`, FlashInfer layout `HND`, one page table entry
  per page.
- sparse: `[block * Hkv, P, 1, D]`, FlashInfer layout `NHD` with one KV head.
  Entry `block * Hkv + h` is head `h` of that page.

The sparse view is what lets every (request, KV head) pair attend to a
different set of pages without gathering keys. Each pair becomes a virtual
request whose page table is the list of selected entries. With `group_mean`
the virtual request has `Hq / Hkv` query heads and one KV head; with `per_head`
every query head is its own virtual request.

## Kernels

`_write` runs once per (touched page, KV head). It copies the new keys and
values into the pool and, in the same pass, recomputes that page's min and max
from the old valid keys plus the new ones. Keys past the visible length are
excluded, which matters after a repair truncates a partial page.

`_score` computes the Quest upper bound
`sum_d max(q_d * min_d, q_d * max_d)` for every page of a request, in FP32. The
latest page gets `+inf` so it is always selected. `_topk` then picks the
`budget` best pages by repeated arg-max with a fixed tie rule (smaller page
index wins), sorts them chronologically, and writes physical entry ids straight
into the buffer FlashInfer reads as its page table.

Nothing in these kernels reads back to the host, so they can sit inside a CUDA
graph.

## Repair

The scheduler tracks, per request, the boundary of the last repair. After a
sparse decode step it computes the entropy of the temperature-scaled
full-vocabulary distribution for requests that are at least `minimum` tokens
past their boundary. When the trigger fires:

1. `pool.truncate(request, boundary)` moves the visible length back. No memory
   is freed and the prefix is untouched.
2. The request enters `repair`. Following steps feed the generated suffix back
   as dense causal chunks of at most `repair_chunk` tokens. `_write` overwrites
   the suffix KV and rebuilds page statistics.
3. The logits of the final replayed position are the dense logits for the next
   token. The request samples from them and returns to `decode`.

Repair draws no random numbers and its tokens do not count as output.
`periodicN` uses the same path with a fixed interval; with
`periodic_reuse_repair_logits=False` it keeps the pre-repair sparse logits for
sampling, which matches ReSA.

Results do not depend on batch composition or chunk sizes: each request has
its own RNG stream, and the tests check that changing concurrency or chunking
gives the same tokens and repair positions.

## CUDA graphs

`GraphDecode` captures a whole decode forward for a given
`(batch size, page-count bucket, sparse or dense)`. Page tables, lengths,
positions and slot assignments live in fixed device buffers that are refreshed
before each replay, so requests can cross page boundaries and change slots
without recapture. FlashInfer's scheduling plan depends only on scalar shape
information, so a plan signature decides whether a graph can be reused.

`MixedGraph` does the same for forwards that include prefill or repair rows,
bucketed by padded row count. `DecodePlanner` skips FlashInfer `plan()` when
the page-table shape is unchanged; this relies on the 0.6.18 decode
implementation and is disabled if that source file differs.
