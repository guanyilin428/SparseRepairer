import unittest
from types import SimpleNamespace
import torch
from sparse_repairer.scheduler import Scheduler, Request


class Pool:
    page_size = 64
    blocks = 32
    device = torch.device('cpu')

    def __init__(self):
        self.free = list(range(self.blocks))
        self.lengths = {}

    def ensure(self, rid, length):
        self.free.pop()
        self.lengths[rid] = 0

    def truncate(self, rid, length):
        self.lengths[rid] = length

    def release(self, rid):
        del self.lengths[rid]
        self.free.append(0)


class Runner:
    policy = 'per_head'

    def __init__(self, eos_case=False):
        self.pool = Pool()
        self.output = torch.empty(8, 8)
        self.eos_case = eos_case

    def forward(self, segments):
        # Reuse/overwrite output storage just like a captured CUDA graph.
        self.output.fill_(-100)
        for i, s in enumerate(segments):
            token = 3 if s.sparse else 4
            if self.eos_case and s.sparse:
                token = 7 if s.end == 3 else 2
            self.output[i, token] = 0
            self.pool.lengths[s.request] = s.end
        return self.output[:len(segments)]


class OriginalReSATests(unittest.TestCase):
    def run_case(self, reuse, method='periodic2', requests=1, eos_case=False):
        runner = Runner(eos_case)
        scheduler = Scheduler(runner, concurrency=2, repair_chunk=1,
                              minimum=1, threshold=0, eos_ids={7},
                              periodic_reuse_repair_logits=reuse)
        for i in range(requests):
            scheduler.submit(Request(str(i), [1], 9, 100+i, method))
        result = scheduler.run()
        self.assertFalse(runner.pool.lengths)
        self.assertTrue(all(r.pending_sparse_logits is None for r in scheduler.requests))
        for request in scheduler.requests:
            reference = torch.Generator().manual_seed(request.seed)
            for token in request.generated:
                probability = torch.zeros(8); probability[token] = 1
                torch.multinomial(probability, 1, generator=reference)
            self.assertTrue(torch.equal(request.generator.get_state(), reference.get_state()))
        return result

    def test_original_preserves_sparse_logits_across_chunked_repair(self):
        result = self.run_case(False)
        self.assertEqual(result['requests'][0]['tokens'], [4]+[3]*8)
        self.assertEqual([x['position'] for x in result['requests'][0]['repairs']], [2,4,6,8])

    def test_reuse_variant_remains_distinct(self):
        result = self.run_case(True)
        self.assertEqual(result['requests'][0]['tokens'], [4,3,4,3,4,3,4,3,4])

    def test_mixed_requests_and_continuous_refill(self):
        result = self.run_case(False, requests=3)
        self.assertEqual([r['tokens'] for r in result['requests']], [[4]+[3]*8]*3)

    def test_pending_sparse_eos_finishes_after_repair(self):
        result = self.run_case(False, eos_case=True)
        self.assertEqual(result['requests'][0]['tokens'], [4,2,7])
        self.assertEqual(len(result['requests'][0]['repairs']), 1)
        self.assertFalse(result['requests'][0]['capped'])

    def test_periodic_option_does_not_change_sparse_repairer(self):
        a = self.run_case(False, method='sparse_repairer')
        b = self.run_case(True, method='sparse_repairer')
        self.assertEqual(a['requests'][0]['tokens'], b['requests'][0]['tokens'])
        self.assertEqual(a['requests'][0]['repairs'], b['requests'][0]['repairs'])

    def test_periodic_option_does_not_change_quest(self):
        a = self.run_case(False, method='sparse')
        b = self.run_case(True, method='sparse')
        self.assertEqual(a['requests'][0]['tokens'], b['requests'][0]['tokens'])
        self.assertFalse(a['requests'][0]['repairs'])


if __name__ == '__main__':
    unittest.main()
