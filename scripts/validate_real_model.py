"""Numerical validation on a real Qwen3 checkpoint. Needs a full GPU.

Runs, in order:
  1. Triton kernels and budget handling against Torch references (no model).
  2. Packed forward vs unmodified Hugging Face (FP32 algebra, BF16 precision
     controls) and exact restoration of dense KV after repair.
  3. The scheduler vs an independent serial replay loop: tokens, RNG state
     and KV must match exactly, with CUDA graphs and plan reuse enabled.

The FP32 control keeps a second copy of the model, so allow about three times
the BF16 checkpoint size in GPU memory.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def validation_tokens(tokenizer, count=1200):
    """A non-repeating reasoning-style passage, long enough to cross many pages."""
    lines = [f'Step {i}: since {i} * {i + 3} = {i * (i + 3)}, the remainder modulo '
             f'{i % 7 + 2} is {(i * (i + 3)) % (i % 7 + 2)}.' for i in range(1, 400)]
    ids = tokenizer(' '.join(lines), add_special_tokens=False)['input_ids']
    if len(ids) < count:
        raise ValueError('validation passage is too short for this tokenizer')
    return ids[:count]


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import validate_kernels, validate_budgets, validate_model, validate_original_resa
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='Qwen3 checkpoint path or Hub id')
    parser.add_argument('--out', default='validation.json')
    args = parser.parse_args()
    report = dict(gpu=torch.cuda.get_device_name())
    report['kernels'] = validate_kernels.validate()
    report['budgets'] = validate_budgets.validate()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
    tokens = validation_tokens(AutoTokenizer.from_pretrained(args.model))
    report['model'] = validate_model.validate(model, tokens)
    report['scheduler'] = validate_original_resa.validate(model, tokens)
    report['passed'] = all(report[k]['passed'] for k in ('kernels', 'budgets', 'model', 'scheduler'))
    Path(args.out).write_text(json.dumps(report, indent=2) + '\n')
    print('VALIDATION PASSED' if report['passed'] else 'VALIDATION FAILED', flush=True)


if __name__ == '__main__':
    main()
