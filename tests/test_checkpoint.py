import tempfile
import unittest
from pathlib import Path

import torch

from sparse_repairer.cache import PagedPool
from sparse_repairer.checkpoint import save_cohort, restore_cohort
from sparse_repairer.runner import Runner
from sparse_repairer.scheduler import Scheduler, Request
from test_quest_engine import tiny


class ControlledRunner:
    policy = 'per_head'

    def __init__(self, spike_at=None):
        self.spike_at = spike_at
        self.pool = PagedPool(1, 100, 1, 4, 4, device='cpu', dtype=torch.float32)

    def forward(self, segments):
        batch = self.pool.prepare(segments)
        self.pool.commit(batch)
        logits = torch.tensor([[20., -20.]]).repeat(len(segments), 1)
        for i, segment in enumerate(segments):
            if segment.sparse and segment.end - 2 == self.spike_at:
                logits[i] = 0
        return logits


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_maximum_gap_and_reset_after_early_trigger(self):
        for spike, maximum, expected in [
            (None, None, []), (None, 32, [32, 64]),
            (20, 32, [20, 52, 84]), (8, 32, [32, 64]),
        ]:
            with self.subTest(spike=spike, maximum=maximum):
                scheduler = Scheduler(ControlledRunner(spike), concurrency=1,
                    minimum=16, maximum=maximum, threshold=.2, repair_chunk=3,
                    strict_threshold=True,
                    sampler=lambda logits, requests: logits.argmax(-1).tolist())
                scheduler.submit(Request('q', [1, 1], 90, 42, 'sparse_repairer'))
                row = scheduler.run()['requests'][0]
                self.assertEqual([e['position'] for e in row['repairs']], expected)
                if maximum:
                    self.assertTrue(all(16 <= e['span'] <= 32 for e in row['repairs']))

    def test_invalid_bounds_rejected(self):
        for maximum in [0, 15, 32.0, True]:
            with self.subTest(maximum=maximum), self.assertRaises(ValueError):
                Scheduler(ControlledRunner(), minimum=16, maximum=maximum)

    def test_checkpoint_mid_repair_is_exact_with_waiting_requests(self):
        model = tiny()

        def create():
            runner = Runner(model, blocks=200, page_size=4, budget=2,
                            policy='group_mean', backend='torch')
            return Scheduler(runner, concurrency=2, token_budget=16,
                prefill_chunk=7, repair_chunk=3, minimum=16, maximum=32, threshold=1000.)

        original = create()
        for i in range(4):
            original.submit(Request(str(i), list(range(2, 15)), 70, 10+i, 'sparse_repairer'))
        while not any(r.state == 'repair' and r.repair_cursor > len(r.prompt)
                      for r in original.requests):
            original.step()
        self.assertTrue(any(r.state == 'waiting' for r in original.requests))
        with tempfile.TemporaryDirectory() as temporary:
            identity = {'test': 'mid-repair', 'minimum': 16, 'maximum': 32}
            save_cohort(Path(temporary), original, identity, {'resumes': 0})
            resumed = create()
            restore_cohort(Path(temporary), resumed, identity)
            for scheduler in [original, resumed]:
                while any(r.state != 'done' for r in scheduler.requests):
                    scheduler.step()
            for before, after in zip(original.requests, resumed.requests):
                self.assertEqual(before.generated, after.generated)
                self.assertEqual(before.repairs, after.repairs)
                self.assertEqual([e['position'] for e in after.repairs], [32, 64])
            self.assertEqual(len(resumed.runner.pool.free), resumed.runner.pool.blocks)


if __name__ == '__main__':
    unittest.main()
