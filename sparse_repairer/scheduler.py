"""Continuous admission, mixed packed forwards, and request-local suffix replay."""
from dataclasses import dataclass, field
import math
import time
import torch
from .cache import Segment


@dataclass
class Request:
    id: str
    prompt: list[int]
    max_new: int
    seed: int
    method: str
    arrival: float = 0.0
    generated: list[int] = field(default_factory=list)
    token_times: list[float] = field(default_factory=list)
    repairs: list[dict] = field(default_factory=list)
    state: str = 'waiting'
    prefill_cursor: int = 0
    boundary: int = 0
    repair_cursor: int = 0
    repair_target: int = 0
    admitted: float | None = None
    completed: float | None = None
    generator: object = None
    pending_sparse_logits: object = None


def sample_batch(logits, requests, temperature=0.6, top_p=0.95):
    """Vectorized filtering with independent persistent RNG streams per request."""
    scaled = logits.float()/temperature
    values,indices = scaled.sort(-1,descending=True)
    probs = values.softmax(-1)
    values = values.masked_fill(probs.cumsum(-1)-probs > top_p,-torch.inf)
    filtered = torch.full_like(scaled,-torch.inf).scatter(1,indices,values).softmax(-1)
    samples = [torch.multinomial(row,1,generator=r.generator) for row,r in zip(filtered,requests)]
    return torch.cat(samples).tolist()


class Scheduler:
    def __init__(self, runner, *, concurrency=8, token_budget=512, prefill_chunk=256,
                 repair_chunk=64, threshold=0.5, minimum=8, maximum=None, eos_ids=(),
                 sampler=None, periodic_reuse_repair_logits=True, strict_threshold=False,
                 temperature=0.6, top_p=0.95):
        if min(concurrency,token_budget,prefill_chunk,repair_chunk,minimum) < 1:
            raise ValueError('scheduler budgets must be positive')
        if type(periodic_reuse_repair_logits) is not bool:
            raise TypeError("periodic_reuse_repair_logits must be boolean")
        self.periodic_reuse_repair_logits = periodic_reuse_repair_logits
        self.runner = runner
        self.concurrency,self.token_budget = concurrency,token_budget
        self.prefill_chunk,self.repair_chunk = prefill_chunk,repair_chunk
        self.threshold,self.minimum = threshold,minimum
        if maximum is not None and (type(maximum) is not int or maximum < minimum):
            raise ValueError('maximum repair gap must be an integer at least minimum')
        self.maximum = maximum
        # The entropy gate reads the temperature-scaled full-vocabulary
        # distribution, before top-p truncation.
        self.temperature, self.top_p = temperature, top_p
        self.sampler = sampler if sampler is not None else (
            lambda logits, requests: sample_batch(logits, requests, temperature, top_p))
        # Repair fires at entropy >= threshold, or > threshold when strict.
        self.strict_threshold = bool(strict_threshold)
        self.eos_ids = set(eos_ids)
        self.requests = []
        self.start = None
        self.trace = []
        self.rotation = 0

    def submit(self, request):
        if not request.prompt or request.max_new < 1:
            raise ValueError('request needs a prompt and positive generation limit')
        if request.id in {r.id for r in self.requests}:
            raise ValueError('duplicate request id')
        if request.method not in ('dense','sparse','sparse_repairer') and not (
                request.method.startswith('periodic') and request.method[8:].isdigit()
                and int(request.method[8:]) > 0):
            raise ValueError('unsupported repair method')
        if (request.method == 'dense') != (self.runner.policy == 'dense'):
            raise ValueError('dense requests require the dense runner; sparse requests a sparse runner')
        self.requests.append(request)

    def now(self):
        return time.perf_counter()-self.start

    def _admit(self):
        active = sum(r.state not in ('waiting','done') for r in self.requests)
        for r in self.requests:
            if active >= self.concurrency: break
            if r.state != 'waiting' or r.arrival > self.now(): continue
            # Reserve each admitted request's worst-case KV footprint. This
            # bounds memory without eviction/recomputation changing the workload.
            length = len(r.prompt)+r.max_new
            needed = (length+self.runner.pool.page_size-1)//self.runner.pool.page_size
            if needed > self.runner.pool.blocks:
                raise MemoryError('individual request exceeds KV pool')
            if needed > len(self.runner.pool.free): continue
            self.runner.pool.ensure(r.id,length)
            r.generator = torch.Generator(device=self.runner.pool.device).manual_seed(r.seed)
            r.state = 'prefill'; r.admitted = self.now(); active += 1

    def _work(self):
        active = [r for r in self.requests if r.state not in ('waiting','done')]
        if not active: return [],[]
        # Rotate request priority, including repairs, so long repair queues
        # cannot starve and no request waits for a global rectification barrier.
        shift = self.rotation % len(active); self.rotation += 1
        active = active[shift:]+active[:shift]
        budget = max(self.token_budget,len(active))
        segments,owners = [],[]
        # Reserve one token per request before assigning larger chunks.
        for index,r in enumerate(active):
            available = budget-(len(active)-index-1)
            if r.state == 'decode':
                s = Segment(r.id,self.runner.pool.lengths[r.id],[r.generated[-1]],sparse=r.method!='dense')
            elif r.state == 'prefill':
                count = min(available,self.prefill_chunk,len(r.prompt)-r.prefill_cursor)
                s = Segment(r.id,r.prefill_cursor,r.prompt[r.prefill_cursor:r.prefill_cursor+count])
            else:
                count = min(available,self.repair_chunk,r.repair_target-r.repair_cursor)
                begin = r.repair_cursor-len(r.prompt)
                s = Segment(r.id,r.repair_cursor,r.generated[begin:begin+count])
            budget -= len(s.tokens); segments.append(s); owners.append(r)
        return segments,owners

    @torch.inference_mode()
    def step(self):
        if self.start is None: self.start = time.perf_counter()
        self._admit()
        segments,owners = self._work()
        if not segments: return False
        before = self.now()
        states = [r.state for r in owners]
        logits = self.runner.forward(segments)
        gate_indices = [i for i,r in enumerate(owners) if states[i]=='decode' and
                        r.method=='sparse_repairer' and len(r.generated)-r.boundary >= self.minimum]
        entropies = {}
        if gate_indices:
            lp = torch.log_softmax(logits[gate_indices]/self.temperature,-1)
            entropy = -(lp.exp()*lp).sum(-1)
            for i,e in zip(gate_indices,entropy.tolist()):
                if not math.isfinite(e): raise RuntimeError('non-finite entropy')
                entropies[i] = e
        ready,ready_indices = [],[]
        for i,(r,s,state) in enumerate(zip(owners,segments,states)):
            if state == 'prefill':
                r.prefill_cursor = s.end
                if r.prefill_cursor < len(r.prompt): continue
            elif state == 'repair':
                r.repair_cursor = s.end
                if r.repair_cursor < r.repair_target: continue
                r.boundary = r.repair_target-len(r.prompt)
            else:
                age = len(r.generated)-r.boundary
                entropy = entropies.get(i,-float('inf'))
                high = entropy > self.threshold if self.strict_threshold else entropy >= self.threshold
                trigger = (r.method.startswith('periodic') and age >= int(r.method[8:])) or (
                    r.method == 'sparse_repairer' and (high or
                    (self.maximum is not None and age >= self.maximum)))
                if trigger:
                    if r.method.startswith("periodic") and not self.periodic_reuse_repair_logits:
                        # Graph output buffers are overwritten by subsequent forwards.
                        # Preserve the pre-repair distribution until KV replay finishes.
                        assert r.pending_sparse_logits is None
                        r.pending_sparse_logits = logits[i].clone()
                    r.repair_cursor = len(r.prompt)+r.boundary
                    r.repair_target = s.end
                    r.repairs.append(dict(position=len(r.generated),span=age,entropy=entropies.get(i)))
                    self.runner.pool.truncate(r.id,r.repair_cursor)
                    r.state = 'repair'
                    continue
            ready.append(r); ready_indices.append(i)
        if ready:
            ready_logits = logits[ready_indices]
            for j, r in enumerate(ready):
                if r.pending_sparse_logits is not None:
                    assert r.method.startswith("periodic") and not self.periodic_reuse_repair_logits
                    ready_logits[j].copy_(r.pending_sparse_logits)
                    r.pending_sparse_logits = None
            tokens = self.sampler(ready_logits,ready)
            now = self.now()
            for r,t in zip(ready,tokens):
                r.generated.append(t); r.token_times.append(now-r.arrival)
                if t in self.eos_ids or len(r.generated) >= r.max_new:
                    r.state = 'done'; r.completed = now; self.runner.pool.release(r.id)
                else: r.state = 'decode'
        self.trace.append(dict(start_sec=before,end_host_sec=self.now(),requests=len(owners),
            decode=sum(s=='decode' for s in states),repair_tokens=sum(len(s.tokens) for s,st in zip(segments,states) if st=='repair'),
            prefill_tokens=sum(len(s.tokens) for s,st in zip(segments,states) if st=='prefill')))
        return True

    def run(self):
        if self.runner.pool.device.type == 'cuda': torch.cuda.synchronize()
        self.start = time.perf_counter()
        while any(r.state!='done' for r in self.requests):
            if not self.step():
                time.sleep(0.001)
        if self.runner.pool.device.type == 'cuda': torch.cuda.synchronize()
        elapsed = self.now()
        return dict(elapsed_sec=elapsed,generated_tokens=sum(len(r.generated) for r in self.requests),
            output_tokens_per_sec=sum(len(r.generated) for r in self.requests)/elapsed,
            requests_per_sec=len(self.requests)/elapsed,
            requests=[dict(id=r.id,tokens=r.generated,generated_tokens=len(r.generated),
                repairs=r.repairs,replayed_tokens=sum(x['span'] for x in r.repairs),
                arrival_sec=r.arrival,admitted_sec=r.admitted,e2e_sec=r.completed-r.arrival,
                active_sec=r.completed-r.admitted,ttft_sec=r.token_times[0],
                token_times_sec=r.token_times,capped=r.generated[-1] not in self.eos_ids and len(r.generated)==r.max_new)
                for r in self.requests],trace=self.trace)
