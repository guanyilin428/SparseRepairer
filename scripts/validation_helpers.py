"""Separate algebra correctness, BF16 repair restoration, and output agreement.

Whole-history BF16 KV differs across attention backends even in unmodified
Hugging Face, so the strict gates are an independent FP32 algebra check and a
same-backend restoration check; BF16 logit and TV limits are kept as well.
"""
import copy
import gc
import math
import torch
from sparse_repairer.runner import Runner
from sparse_repairer.cache import Segment


def snapshot(logits, cache):
    return dict(logits=logits.float().cpu().clone(),
        cache=[tuple(x.float().cpu().clone() for x in pair) for pair in cache])


def metrics(actual, expected):
    err = norm = 0.
    for a, b in zip(actual['cache'], expected['cache']):
        for x, y in zip(a, b):
            err += float((x-y).square().sum()); norm += float(y.square().sum())
    a, b = actual['logits'], expected['logits']
    return dict(kv_nrmse=math.sqrt(err/max(norm, 1e-20)),
        logit_nrmse=float((a-b).square().mean().sqrt()/b.square().mean().sqrt().clamp_min(1e-8)),
        tv=float((torch.softmax(a/.6, -1)-torch.softmax(b/.6, -1)).abs().sum()/2))


@torch.inference_mode()
def hf_snapshot(model, tokens):
    r = model(input_ids=torch.tensor([tokens[:1098]], device='cuda'), use_cache=True, logits_to_keep=1)
    return snapshot(r.logits[0, -1], [(l.keys[0].transpose(0, 1), l.values[0].transpose(0, 1))
                                    for l in r.past_key_values.layers])


@torch.inference_mode()
def run_case(model, tokens, policy, tc, *, repair, backend='flashinfer'):
    boundary, end = 1037, 1098
    r = Runner(model, blocks=64, budget=16, policy=policy, tensor_cores=tc,
        cuda_graph=backend=='flashinfer', mixed_graph=backend=='flashinfer',
        backend=backend, attention_routing='packed')
    r.forward([Segment('a', 0, tokens[:boundary]), Segment('b', 0, tokens[20:20+boundary])])
    prefix = [tuple(t.clone() for t in r.pool.gather(i, 'a')) for i in range(model.config.num_hidden_layers)]
    if repair:
        for p in range(boundary, end):
            r.forward([Segment('a', p, [tokens[p]], True)])
        r.pool.truncate('a', boundary)
    for p in range(boundary, end, 23):
        logits = r.forward([Segment('b', r.pool.lengths['b'], [tokens[p]], True),
                            Segment('a', p, tokens[p:min(p+23, end)])])
    for i, old in enumerate(prefix):
        for current, before in zip(r.pool.gather(i, 'a'), old):
            torch.testing.assert_close(current[:boundary], before, atol=0, rtol=0)
    result = snapshot(logits[1], [r.pool.gather(i, 'a') for i in range(model.config.num_hidden_layers)])
    del r, prefix
    gc.collect(); torch.cuda.empty_cache()
    return result


@torch.inference_mode()
def validate(model, tokens):
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        precise_model = copy.deepcopy(model).float()
        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel(SDPBackend.MATH):
            precise_ref = hf_snapshot(precise_model, tokens)
        precise = run_case(precise_model, tokens, 'dense', False, repair=False, backend='torch')
        algebra = metrics(precise, precise_ref)
        if max(algebra['kv_nrmse'], algebra['logit_nrmse']) > .0001 or algebra['tv'] > .0001:
            raise AssertionError(dict(stage='FP32 model algebra', **algebra))
        del precise, precise_ref, precise_model
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
        gc.collect(); torch.cuda.empty_cache()
    independent_bf16 = hf_snapshot(model, tokens)
    cases = []
    for policy in ('dense', 'per_head', 'group_mean'):
        for tc in (False, True):
            dense_suffix = run_case(model, tokens, policy, tc, repair=False)
            repaired = run_case(model, tokens, policy, tc, repair=True)
            restoration = metrics(repaired, dense_suffix)
            independent = metrics(repaired, independent_bf16)
            row = dict(policy=policy, tensor_cores=tc, prefix_unchanged=True,
                       restoration=restoration, independent_hf_bf16=independent)
            if max(restoration['kv_nrmse'], restoration['logit_nrmse']) > .0001 or restoration['tv'] > .0001:
                raise AssertionError(dict(stage='BF16 suffix restoration', **row))
            if independent['logit_nrmse'] > .02 or independent['tv'] > .1:
                raise AssertionError(dict(stage='BF16 independent logits', **row))
            cases.append(row)
    return dict(passed=True, fp32_algebra=algebra, cases=cases, boundary=1037, end=1098,
        acceptance=dict(fp32_algebra_nrmse_max=.0001, fp32_algebra_tv_max=.0001,
                        bf16_restoration_nrmse_max=.0001, bf16_restoration_tv_max=.0001,
                        independent_bf16_logit_nrmse_max=.02, independent_bf16_tv_max=.1),
        cross_backend_kv_interpretation='BF16 whole-history KV differences are diagnostic only; independent FP32 algebra and same-backend BF16 restoration are strict gates.',
        reference='unmodified HF FP32 math + unmodified HF BF16 SDPA + independently rebuilt BF16 dense suffix')
