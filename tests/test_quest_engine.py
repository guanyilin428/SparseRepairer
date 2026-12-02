import unittest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from sparse_repairer.cache import PagedPool,Segment
from sparse_repairer.runner import Runner
from sparse_repairer.scheduler import Scheduler,Request


def tiny(device='cpu',dtype=torch.float32):
    torch.manual_seed(314)
    cfg = Qwen3Config(vocab_size=64,hidden_size=64,intermediate_size=96,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
        head_dim=16,max_position_embeddings=256,attention_dropout=0.0)
    cfg._attn_implementation='sdpa'
    return Qwen3ForCausalLM(cfg).to(device=device,dtype=dtype).eval()


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_pool_views_and_recycling(self):
        pool=PagedPool(2,8,2,4,16,device='cpu',dtype=torch.float32)
        self.assertEqual(pool.dense_view(0)[0].data_ptr(),pool.sparse_view(0)[0].data_ptr())
        a=pool.ensure('a',9).copy(); b=pool.ensure('b',7).copy()
        self.assertFalse(set(a)&set(b)); pool.release('a')
        c=pool.ensure('c',9)
        self.assertEqual(set(a),set(c)); self.assertFalse(set(c)&set(b))

    @torch.inference_mode()
    def test_packed_dense_matches_hf_and_chunked_prefill(self):
        model=tiny(); runner=Runner(model,blocks=40,page_size=4,policy='dense',backend='torch')
        a=list(range(3,22)); b=list(range(8,19))
        refa=model(input_ids=torch.tensor([a]),use_cache=True)
        refb=model(input_ids=torch.tensor([b]),use_cache=True)
        first=runner.forward([Segment('a',0,a[:13]),Segment('b',0,b)])
        torch.testing.assert_close(first[1],refb.logits[0,-1],atol=1e-6,rtol=1e-5)
        second=runner.forward([Segment('a',13,a[13:]),Segment('b',len(b),[23])])
        torch.testing.assert_close(second[0],refa.logits[0,-1],atol=1e-6,rtol=1e-5)
        for layer in range(2):
            k,v=runner.pool.gather(layer,'a')
            torch.testing.assert_close(k,refa.past_key_values.layers[layer].keys[0].transpose(0,1),atol=1e-6,rtol=1e-5)
            torch.testing.assert_close(v,refa.past_key_values.layers[layer].values[0].transpose(0,1),atol=1e-6,rtol=1e-5)

    @torch.inference_mode()
    def test_mixed_repair_preserves_prefix_and_restores_dense(self):
        model=tiny(); tokens=list(range(4,35)); boundary=17
        dense=model(input_ids=torch.tensor([tokens]),use_cache=True)
        for policy in ('per_head','group_mean'):
            runner=Runner(model,blocks=60,page_size=4,budget=2,policy=policy,backend='torch')
            runner.forward([Segment('a',0,tokens[:boundary]),Segment('b',0,[1,2,3,4,5])])
            prefix=[tuple(x.clone() for x in runner.pool.gather(i,'a')) for i in range(2)]
            for pos in range(boundary,len(tokens)):
                runner.forward([Segment('a',pos,[tokens[pos]],True)])
            runner.pool.truncate('a',boundary)
            # Partial boundary page + ragged repair combined with another request's decode.
            for start in range(boundary,len(tokens),3):
                end=min(start+3,len(tokens))
                logits=runner.forward([Segment('a',start,tokens[start:end]),
                    Segment('b',runner.pool.lengths['b'],[17],True)])
            torch.testing.assert_close(logits[0],dense.logits[0,-1],atol=1e-6,rtol=1e-5)
            for layer in range(2):
                k,v=runner.pool.gather(layer,'a')
                torch.testing.assert_close(k[:boundary],prefix[layer][0],atol=0,rtol=0)
                torch.testing.assert_close(v[:boundary],prefix[layer][1],atol=0,rtol=0)
                torch.testing.assert_close(k,dense.past_key_values.layers[layer].keys[0].transpose(0,1),atol=1e-6,rtol=1e-5)
                torch.testing.assert_close(v,dense.past_key_values.layers[layer].values[0].transpose(0,1),atol=1e-6,rtol=1e-5)

    def test_scheduler_batch_and_repair_chunk_invariance(self):
        model=tiny()
        for method,policy in [('dense','dense'),('periodic4','group_mean'),('sparse_repairer','per_head')]:
            results=[]
            for concurrency,chunk in [(1,2),(3,7)]:
                runner=Runner(model,blocks=100,page_size=4,budget=2,policy=policy,backend='torch')
                sched=Scheduler(runner,concurrency=concurrency,token_budget=16,
                    prefill_chunk=7,repair_chunk=chunk,threshold=0.0,minimum=3)
                for i in range(3):sched.submit(Request(str(i),list(range(2,15+i)),18,100+i,method))
                result=sched.run(); results.append(result)
                self.assertEqual(len(runner.pool.free),runner.pool.blocks)
                if method=='periodic4':
                    self.assertTrue(all([x['span'] for x in r['repairs']]==[4,4,4,4] for r in result['requests']))
                if method=='sparse_repairer':
                    self.assertTrue(all([x['span'] for x in r['repairs']]==[3,3,3,3,3] for r in result['requests']))
            self.assertEqual([r['tokens'] for r in results[0]['requests']],
                             [r['tokens'] for r in results[1]['requests']])

    def test_invalid_append_rejected_before_mutation(self):
        pool=PagedPool(1,4,2,4,16,device='cpu',dtype=torch.float32)
        with self.assertRaises(ValueError):pool.prepare([Segment('a',2,[1])])
        self.assertEqual(pool.tables,{})
        with self.assertRaises(MemoryError):pool.prepare([Segment('a',0,list(range(17)))])
        self.assertEqual(pool.tables,{})


if __name__=='__main__':unittest.main()
