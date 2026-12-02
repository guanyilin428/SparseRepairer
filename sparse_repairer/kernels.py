"""GPU cache overwrite/statistics and Quest scoring. No host reads in kernels."""
import torch
import triton
import triton.language as tl


@triton.jit
def _write(K, V, CK, CV, MN, MX, TOUCHED, H: tl.constexpr, P: tl.constexpr,
           D: tl.constexpr, BD: tl.constexpr, STATS: tl.constexpr):
    task, h = tl.program_id(0), tl.program_id(1)
    physical = tl.load(TOUCHED + task*5)
    begin = tl.load(TOUCHED + task*5+1)
    start = tl.load(TOUCHED + task*5+2)
    end = tl.load(TOUCHED + task*5+3)
    packed = tl.load(TOUCHED + task*5+4)
    p = tl.arange(0, P)
    d = tl.arange(0, BD)
    pos = begin+p
    new = (pos >= start) & (pos < end)
    src = ((packed+pos-start)[:, None]*H+h)*D+d[None, :]
    dst = ((physical*H+h)*P+p[:, None])*D+d[None, :]
    k = tl.load(K+src, mask=new[:, None] & (d[None, :] < D), other=0)
    v = tl.load(V+src, mask=new[:, None] & (d[None, :] < D), other=0)
    if STATS:
        old = tl.load(CK+dst, mask=(pos[:, None] < start) & (d[None, :] < D), other=0)
        page = tl.where(new[:, None], k, old).to(tl.float32)
        mn = tl.min(tl.where(pos[:, None] < end, page, float('inf')), axis=0)
        mx = tl.max(tl.where(pos[:, None] < end, page, -float('inf')), axis=0)
        stats = (physical*H+h)*D+d
        tl.store(MN+stats, mn, mask=d < D)
        tl.store(MX+stats, mx, mask=d < D)
    tl.store(CK+dst, k, mask=new[:, None] & (d[None, :] < D))
    tl.store(CV+dst, v, mask=new[:, None] & (d[None, :] < D))


def write(pool, layer, k, v, batch, statistics=True):
    k, v = k.contiguous(), v.contiguous()
    _write[(batch['touched'].shape[0], pool.kv_heads)](
        k, v, pool.k[layer], pool.v[layer], pool.kmin[layer], pool.kmax[layer],
        batch['touched'], pool.kv_heads, pool.page_size, pool.head_dim,
        triton.next_power_of_2(pool.head_dim), statistics, num_warps=4)


@triton.jit
def _score(Q, MN, MX, TABLE, LENGTHS, SCORE, H: tl.constexpr, HQ: tl.constexpr,
           GROUP: tl.constexpr, ROWS: tl.constexpr, N: tl.constexpr,
           P: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
           BG: tl.constexpr, TILE: tl.constexpr, SHARED: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    b, r = row//ROWS, row % ROWS
    h = r if SHARED else r//GROUP
    d = tl.arange(0, BD)
    if SHARED:
        g = tl.arange(0, BG)
        qs = tl.load(Q+(b*HQ+h*GROUP+g[:, None])*D+d[None, :],
                     mask=(g[:, None] < GROUP) & (d[None, :] < D), other=0).to(tl.float32)
        q = tl.sum(qs, axis=0)/GROUP
    else:
        q = tl.load(Q+(b*HQ+r)*D+d, mask=d < D, other=0).to(tl.float32)
    length = tl.load(LENGTHS+b)
    count = tl.cdiv(length, P)
    page = tile*TILE+tl.arange(0, TILE)
    physical = tl.load(TABLE+b*N+page, mask=page < count, other=0)
    at = (physical[:, None]*H+h)*D+d[None, :]
    lo = tl.load(MN+at, mask=(page[:, None] < count) & (d[None, :] < D), other=0).to(tl.float32)
    hi = tl.load(MX+at, mask=(page[:, None] < count) & (d[None, :] < D), other=0).to(tl.float32)
    score = tl.sum(tl.maximum(lo*q[None, :], hi*q[None, :]), axis=1)
    score = tl.where(page == count-1, float('inf'), score)
    score = tl.where(page < count, score, -float('inf'))
    tl.store(SCORE+row*N+page, score, mask=page < N)


@triton.jit
def _topk(SCORE, TABLE, OUT, LOGICAL, ROWS: tl.constexpr, H: tl.constexpr,
          GROUP: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          BN: tl.constexpr, BK: tl.constexpr, SHARED: tl.constexpr):
    row = tl.program_id(0)
    b, r = row//ROWS, row % ROWS
    h = r if SHARED else r//GROUP
    n = tl.arange(0, BN)
    score = tl.load(SCORE+row*N+n, mask=n < N, other=-float('inf'))
    slots = tl.arange(0, BK)
    selected = tl.full((BK,), 2147483647, tl.int32)
    for i in range(K):
        maximum = tl.max(score, axis=0)
        # Deterministic tie rule: smallest logical page first.
        chosen = tl.min(tl.where((score == maximum) & (n < N), n, 2147483647), axis=0)
        selected = tl.where(slots == i, chosen, selected)
        score = tl.where(n == chosen, -float('inf'), score)
    selected = tl.sort(selected, descending=False)
    physical = tl.load(TABLE+b*N+selected, mask=slots < K, other=0)
    tl.store(OUT+row*K+slots, physical*H+h, mask=slots < K)
    tl.store(LOGICAL+row*K+slots, selected, mask=slots < K)


def select(q, pool, layer, tables, lengths, budget, policy, indices, logical, scores):
    shared = policy == 'group_mean'
    rows = pool.kv_heads if shared else q.shape[1]
    group = q.shape[1]//pool.kv_heads
    n = tables.shape[1]
    _score[(q.shape[0]*rows, triton.cdiv(n, 16))](
        q.contiguous(), pool.kmin[layer], pool.kmax[layer], tables, lengths, scores,
        pool.kv_heads, q.shape[1], group, rows, n, pool.page_size, pool.head_dim,
        triton.next_power_of_2(pool.head_dim), triton.next_power_of_2(group), 16,
        shared, num_warps=4)
    _topk[(q.shape[0]*rows,)](scores, tables, indices, logical, rows, pool.kv_heads,
        group, n, budget, triton.next_power_of_2(n), triton.next_power_of_2(budget),
        shared, num_warps=4)
