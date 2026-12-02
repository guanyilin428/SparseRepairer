"""GPU checks of Quest page selection and sparse attention at several page budgets."""
import math
import torch
from sparse_repairer.attention import Attention
from sparse_repairer.cache import PagedPool, Segment
from sparse_repairer.kernels import write


@torch.inference_mode()
def validate():
    assert torch.cuda.is_available(), 'GPU validation requires an allocation'
    torch.manual_seed(0)
    rows = []
    for dtype in (torch.float16, torch.bfloat16):
        for budget in (7, 16, 24):
            for tails in ((64, 128), (1, 70)):
                lengths = [budget * 64 + tail for tail in tails]
                pool = PagedPool(1, sum(math.ceil(n / 64) for n in lengths),
                    8, 64, 128, device='cuda', dtype=dtype, metadata_reuse=True)
                prefix = pool.prepare([Segment(str(i), 0, [1] * (n - 1))
                    for i, n in enumerate(lengths)])
                k = torch.randn(len(prefix['ids']), 8, 128, device='cuda', dtype=dtype)
                write(pool, 0, k, torch.randn_like(k), prefix)
                pool.commit(prefix)
                batch = pool.prepare([Segment(str(i), n - 1, [1], True)
                    for i, n in enumerate(lengths)])
                k = torch.randn(2, 8, 128, device='cuda', dtype=dtype)
                write(pool, 0, k, torch.randn_like(k), batch)
                pool.commit(batch)
                # Independent visible-page reductions check the larger cache.
                for i, n in enumerate(lengths):
                    for j, physical in enumerate(pool.tables[str(i)]):
                        count = min(64, n - j * 64)
                        keys = pool.k[0, physical, :, :count]
                        torch.testing.assert_close(pool.kmin[0, physical], keys.amin(1), atol=0, rtol=0)
                        torch.testing.assert_close(pool.kmax[0, physical], keys.amax(1), atol=0, rtol=0)
                attention = Attention(pool, 32, policy='per_head', budget=budget,
                    tensor_cores=False, metadata_reuse=True, plan_reuse=True,
                    direct_output=True)
                attention.prepare(batch)
                assert len(attention.sparse_segments) == 2
                for tied in (False, True):
                    q = (torch.zeros if tied else torch.randn)(2, 32, 128, device='cuda', dtype=dtype)
                    actual = attention.run(0, q)
                    selected = attention.logical.clone()
                    expected = attention.reference(0, q)
                    torch.testing.assert_close(selected, attention.logical, atol=0, rtol=0)
                    torch.testing.assert_close(actual, expected,
                        atol=.02 if dtype == torch.bfloat16 else .003, rtol=.03)
                    rows.append(dict(dtype=str(dtype), budget=budget, lengths=lengths,
                        tied_scores=tied, selected_pages_exact=True,
                        max_abs=float((actual - expected).abs().max())))
                del attention, pool, prefix, batch, k, q, actual, expected, selected
    return dict(passed=True, gpu=torch.cuda.get_device_name(), cases=rows,
        scope='Per-query-head K7/K16/K24, Qwen3-8B head geometry, full/partial final pages, stable ties, independent page statistics and attention reference. Real-model validation runs separately.')


if __name__ == '__main__':
    import json
    print(json.dumps(validate(), indent=2), flush=True)
