"""Independent algebra, GPU kernels, BF16 restoration and precision controls.

Raw-logit error alone is not a probability error, so FP32 algebra is checked
strictly and BF16 is compared with an independent FP32 reference, using
unmodified Hugging Face BF16 backends as controls for the acceptance limits.
"""
import copy
import gc
import torch
from validation_helpers import hf_snapshot, run_case, metrics


@torch.inference_mode()
def validate(model, tokens):
    from torch.nn.attention import sdpa_kernel, SDPBackend
    original_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        precise_model = copy.deepcopy(model).float()
        with sdpa_kernel(SDPBackend.MATH):
            reference32 = hf_snapshot(precise_model, tokens)
        actual32 = run_case(precise_model, tokens, 'dense', False, repair=False, backend='torch')
        algebra = metrics(actual32, reference32)
        if max(algebra.values()) > 1e-4:
            raise AssertionError(dict(stage='independent_fp32_algebra', metrics=algebra))
        del precise_model, actual32
        gc.collect(); torch.cuda.empty_cache()
        with sdpa_kernel(SDPBackend.MATH):
            hf_math = hf_snapshot(model, tokens)
        hf_sdpa = hf_snapshot(model, tokens)
        controls = dict(hf_bf16_math_vs_fp32=metrics(hf_math, reference32),
                        hf_bf16_sdpa_vs_fp32=metrics(hf_sdpa, reference32),
                        hf_bf16_math_vs_sdpa=metrics(hf_math, hf_sdpa))
        limits = {k: max(.02, 1.25*max(controls[c][k] for c in
                  ['hf_bf16_math_vs_fp32', 'hf_bf16_sdpa_vs_fp32']))
                  for k in ['kv_nrmse', 'logit_nrmse']}
        limits['tv'] = .1
        cases = []
        for policy in ['dense', 'per_head', 'group_mean']:
            for tensor_cores in (False, True):
                dense_suffix = run_case(model, tokens, policy, tensor_cores, repair=False)
                repaired = run_case(model, tokens, policy, tensor_cores, repair=True)
                restored = metrics(repaired, dense_suffix)
                if max(restored.values()) > 1e-4:
                    raise AssertionError(dict(stage='suffix_restoration', policy=policy, metrics=restored))
                independent = metrics(repaired, reference32)
                row = dict(policy=policy, tensor_cores=tensor_cores, restoration=restored, independent_fp32=independent,
                           independent_bf16=metrics(repaired, hf_sdpa), prefix_unchanged=True)
                cases.append(row)
                if any(independent[k] > limits[k] for k in limits):
                    raise AssertionError(dict(stage='bf16_precision_control', cases=cases,
                                              controls=controls, limits=limits))
        return dict(passed=True, fp32_algebra=algebra, bf16_controls=controls,
                    bf16_limits=limits, cases=cases,
                    acceptance='FP32 algebra and BF16 restoration <=1e-4; BF16 TV <=0.1; KV/logit NRMSE <= max(0.02,1.25*HF BF16-to-FP32 control error).')
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original_tf32
        gc.collect(); torch.cuda.empty_cache()
