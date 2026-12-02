"""Numerical checks of the Triton kernels against Torch references. Requires a GPU."""
import json
from pathlib import Path
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from sparse_repairer.cache import PagedPool,Segment
from sparse_repairer.attention import Attention,select_reference
from sparse_repairer.kernels import write,select
from sparse_repairer.runner import Runner


@torch.inference_mode()
def validate():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA allocation required')
    torch.manual_seed(700)
    rows=[]
    for dtype in (torch.float16,torch.bfloat16):
        p=PagedPool(1,40,2,64,128,device='cuda',dtype=dtype)
        ref=PagedPool(1,40,2,64,128,device='cuda',dtype=dtype)
        for pool in (p,ref):
            pool.ensure('a',600); pool.ensure('b',600)
        for start,end in [(0,259),(259,260),(260,277)]:
            segments=[Segment('a',start,[1]*(end-start)),Segment('b',start,[1]*(end-start))]
            b=p.prepare(segments); br=ref.prepare(segments)
            k=torch.randn(len(b['ids']),2,128,device='cuda',dtype=dtype); v=torch.randn_like(k)
            write(p,0,k,v,b); ref.write_reference(0,k,v,br)
            p.commit(b);ref.commit(br)
            for req in ('a','b'):
                for actual,expected in zip(p.gather(0,req),ref.gather(0,req)):
                    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
                ids=p.tables[req][:5]
                torch.testing.assert_close(p.kmin[0,ids],ref.kmin[0,ids],atol=0,rtol=0)
                torch.testing.assert_close(p.kmax[0,ids],ref.kmax[0,ids],atol=0,rtol=0)
        # Overwrite a suffix beginning inside a physical page and verify statistics.
        for pool in (p,ref):pool.truncate('a',253)
        b=p.prepare([Segment('a',253,[1]*24)]);br=ref.prepare([Segment('a',253,[1]*24)])
        k=torch.randn(24,2,128,device='cuda',dtype=dtype);v=torch.randn_like(k)
        write(p,0,k,v,b);ref.write_reference(0,k,v,br);p.commit(b);ref.commit(br)
        torch.testing.assert_close(p.kmin[0,p.tables['a'][:5]],ref.kmin[0,ref.tables['a'][:5]],atol=0,rtol=0)
        torch.testing.assert_close(p.kmax[0,p.tables['a'][:5]],ref.kmax[0,ref.tables['a'][:5]],atol=0,rtol=0)
        for policy in ('per_head','group_mean'):
            for tc in (False,True):
                attn=Attention(p,8,policy=policy,budget=3,tensor_cores=tc)
                batch=p.prepare([Segment('a',277,[1],True),Segment('b',277,[1],True)])
                k=torch.randn(2,2,128,device='cuda',dtype=dtype);v=torch.randn_like(k)
                write(p,0,k,v,batch);p.commit(batch)
                attn.prepare(batch)
                q=torch.randn(2,8,128,device='cuda',dtype=dtype)
                actual=attn.run(0,q)
                chosen=attn.logical.clone()
                expected=attn.reference(0,q)
                torch.testing.assert_close(chosen,attn.logical,atol=0,rtol=0)
                torch.testing.assert_close(actual,expected,atol=0.02 if dtype==torch.bfloat16 else 0.003,rtol=0.03)
                rows.append(dict(dtype=str(dtype),policy=policy,tensor_cores=tc,max_abs=float((actual-expected).abs().max())))
                print('KERNEL PASSED',json.dumps(rows[-1]),flush=True)
                p.truncate('a',277);p.truncate('b',277)
    cfg=Qwen3Config(vocab_size=128,hidden_size=256,intermediate_size=384,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=64,max_position_embeddings=1024)
    cfg._attn_implementation='sdpa'
    model=Qwen3ForCausalLM(cfg).to(device='cuda',dtype=torch.bfloat16).eval()
    ids=torch.randint(0,128,(2,193),device='cuda')
    dense=[model(input_ids=x[None],use_cache=True) for x in ids]
    models=[]
    for policy in ('dense','per_head','group_mean'):
        runner=Runner(model,blocks=24,page_size=64,budget=2,policy=policy)
        runner.forward([Segment(str(i),0,x[:173].tolist()) for i,x in enumerate(ids)])
        prefix=[runner.pool.gather(layer,'0')[0].clone() for layer in range(2)]
        for pos in range(173,193):
            runner.forward([Segment(str(i),pos,[int(x[pos])],True) for i,x in enumerate(ids)])
        for i in range(2):runner.pool.truncate(str(i),173)
        for pos in range(173,193,7):
            logits=runner.forward([Segment(str(i),pos,x[pos:min(pos+7,193)].tolist()) for i,x in enumerate(ids)])
        for i in range(2):
            torch.testing.assert_close(logits[i],dense[i].logits[0,-1].float(),atol=0.05,rtol=0.05)
            for layer in range(2):
                k,v=runner.pool.gather(layer,str(i))
                if i==0:torch.testing.assert_close(k[:173],prefix[layer],atol=0,rtol=0)
                torch.testing.assert_close(k,dense[i].past_key_values.layers[layer].keys[0].transpose(0,1),atol=0.05,rtol=0.05)
                torch.testing.assert_close(v,dense[i].past_key_values.layers[layer].values[0].transpose(0,1),atol=0.05,rtol=0.05)
        models.append(dict(policy=policy,repair_max_logit_abs=float((logits-torch.stack([x.logits[0,-1] for x in dense])).abs().max()),plan_calls=runner.attention.plan_calls))
    return dict(passed=True,gpu=torch.cuda.get_device_name(),kernel_cases=rows,model_cases=models)


if __name__=='__main__':
    print(json.dumps(validate(),indent=2),flush=True)
