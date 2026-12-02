"""Compare scheduler to an independent serial KV-replay/sampling loop on GPU."""
from types import SimpleNamespace
import torch
from sparse_repairer.runner import Runner
from sparse_repairer.cache import Segment
from sparse_repairer.scheduler import Scheduler, Request, sample_batch


def runner_for(model):
    return Runner(model, blocks=32, page_size=64, budget=7, policy='per_head',
                  cuda_graph=True, mixed_graph=True, attention_routing='packed',
                  tensor_cores=False, metadata_reuse=True, plan_reuse=True)


def snapshot(runner, rid):
    return [tuple(t.clone() for t in runner.pool.gather(layer, rid))
            for layer in range(runner.model.config.num_hidden_layers)]


@torch.inference_mode()
def validate(model, tokens):
    prompt = tokens[:768]
    assert len(prompt) == 768  # Longer than the 448-token sparse budget.
    cases = []
    for reuse in (False, True):
        runner = runner_for(model)
        saved = {}
        release = runner.pool.release
        def save_then_release(rid):
            saved[rid] = snapshot(runner, rid)
            release(rid)
        runner.pool.release = save_then_release
        scheduler = Scheduler(runner, concurrency=1, prefill_chunk=256,
                              repair_chunk=3, periodic_reuse_repair_logits=reuse)
        request = Request('r', prompt, 36, 0, 'periodic16')
        scheduler.submit(request)
        actual = scheduler.run()['requests'][0]
        actual_rng = request.generator.get_state()
        actual_cache = saved['r']
        del scheduler, request, runner

        reference = runner_for(model)
        reference.pool.ensure('r', len(prompt)+36)
        sampling = SimpleNamespace(generator=torch.Generator(device='cuda').manual_seed(0))
        for start in range(0, len(prompt), 256):
            logits = reference.forward([Segment('r', start, prompt[start:start+256])])
        generated = sample_batch(logits, [sampling])
        boundary = 0
        repairs = []
        while len(generated) < 36:
            logits = reference.forward([Segment('r', len(prompt)+len(generated)-1,
                                                  [generated[-1]], True)])
            position = len(generated)
            if position-boundary >= 16:
                before_repair = logits.clone()
                reference.pool.truncate('r', len(prompt)+boundary)
                for start in range(boundary, position, 3):
                    logits = reference.forward([Segment('r', len(prompt)+start,
                                                       generated[start:min(start+3,position)])])
                if not reuse:
                    logits = before_repair
                repairs.append((position, position-boundary))
                boundary = position
            generated.extend(sample_batch(logits, [sampling]))
        expected_cache = snapshot(reference, 'r')
        assert actual['tokens'] == generated, 'Original ReSA sampling differs from independent loop'
        assert [(r['position'], r['span']) for r in actual['repairs']] == repairs == [(16,16),(32,16)]
        assert torch.equal(actual_rng, sampling.generator.get_state()), 'RNG mismatch'
        assert all(torch.equal(a,b) for old,new in zip(actual_cache,expected_cache) for a,b in zip(old,new)), 'KV mismatch'
        cases.append(dict(periodic_reuse_repair_logits=reuse, budget=448, tokens=36,
                          repair_chunk=3, repairs=repairs, exact_tokens=True,
                          exact_rng=True, exact_kv=True))
        reference.pool.release('r')
        del reference, actual_cache, expected_cache, saved
        torch.cuda.empty_cache()
    return dict(passed=True, cases=cases)
