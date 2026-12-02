"""Loopback JSON service using the same continuous-batching execution core."""
import argparse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from queue import Queue,Empty
import threading
import time
import uuid

from sparse_repairer.scheduler import Scheduler,Request


class Service:
    def __init__(self,runner,tokenizer,*,concurrency=8,method='sparse_repairer',entropy_threshold=.5):
        if not __import__('math').isfinite(entropy_threshold) or entropy_threshold<0:
            raise ValueError('entropy threshold must be finite and nonnegative')
        self.tokenizer,self.method=tokenizer,method
        self.scheduler=Scheduler(runner,concurrency=concurrency,prefill_chunk=256,
            repair_chunk=256,threshold=entropy_threshold,minimum=8,eos_ids={tokenizer.eos_token_id})
        self.scheduler.start=time.perf_counter()
        self.incoming=Queue(maxsize=1024)
        self.results=OrderedDict();self.lock=threading.Lock()
        self.failed=None
        self.stop=threading.Event()

    def submit(self,data):
        if self.failed:raise RuntimeError(self.failed)
        if not isinstance(data,dict):raise ValueError('request must be a JSON object')
        ids=data.get('input_ids')
        if ids is None:
            if not isinstance(data.get('prompt'),str):raise ValueError('provide prompt or input_ids')
            ids=self.tokenizer.apply_chat_template([{'role':'user','content':data['prompt']}],
                tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=True)
        if not isinstance(ids,list) or not ids or any(type(x)!=int or not 0<=x<len(self.tokenizer) for x in ids):
            raise ValueError('input_ids must be a nonempty list of vocabulary IDs')
        maximum=int(data.get('max_new_tokens',1024))
        if not 1<=maximum<=32768:raise ValueError('max_new_tokens must be in [1,32768]')
        if (len(ids)+maximum+self.scheduler.runner.pool.page_size-1)//self.scheduler.runner.pool.page_size > self.scheduler.runner.pool.blocks:
            raise ValueError('request exceeds configured KV capacity')
        rid=uuid.uuid4().hex
        method=data.get('method',self.method)
        if method!=self.method:
            raise ValueError('the server runs one method per process')
        req=Request(rid,ids,maximum,int(data.get('seed',20260830)),method,
                    arrival=time.perf_counter()-self.scheduler.start)
        with self.lock:
            self.results[rid]={'id':rid,'status':'queued'}
            try:self.incoming.put_nowait(req)
            except Exception:
                del self.results[rid]
                raise
        return rid

    def work(self):
        try:
            while not self.stop.is_set():
                while True:
                    try:r=self.incoming.get_nowait()
                    except Empty:break
                    self.scheduler.submit(r)
                if not self.scheduler.step():time.sleep(.001)
                for r in list(self.scheduler.requests):
                    if r.state!='done':
                        with self.lock:
                            self.results[r.id].update(status='queued' if r.state=='waiting' else 'running',
                                phase=r.state,generated_tokens=len(r.generated),repairs=len(r.repairs))
                        continue
                    result=dict(id=r.id,status='completed',tokens=r.generated,
                        text=self.tokenizer.decode(r.generated,skip_special_tokens=True),
                        generated_tokens=len(r.generated),method=r.method,e2e_sec=r.completed-r.arrival,
                        ttft_sec=r.token_times[0],repairs=len(r.repairs),
                        replayed_tokens=sum(x['span'] for x in r.repairs))
                    with self.lock:
                        self.results[r.id]=result;self.results.move_to_end(r.id)
                        completed=[k for k,v in self.results.items() if v['status']=='completed']
                        for k in completed[:-1024]:del self.results[k]
                    self.scheduler.requests.remove(r)
                self.scheduler.trace.clear()
        except Exception as exc:
            self.failed=f'{type(exc).__name__}: {exc}'
            with self.lock:
                for result in self.results.values():
                    if result['status']!='completed':result.update(status='failed',error=self.failed)
            raise


def handler(service):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self,status,value):
            raw=json.dumps(value,ensure_ascii=False).encode()
            self.send_response(status);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)

        def do_POST(self):
            if self.path!='/v1/generate':return self.send_json(404,{'error':'unknown endpoint'})
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=4*1024*1024:raise ValueError('invalid JSON request size')
                data=json.loads(self.rfile.read(size))
                rid=service.submit(data)
                self.send_json(202,{'id':rid,'status':'queued','result_url':f'/v1/requests/{rid}'})
            except Exception as exc:self.send_json(400,{'error':str(exc)})

        def do_GET(self):
            if self.path=='/health':return self.send_json(503 if service.failed else 200,{'ready':not bool(service.failed),'error':service.failed})
            if not self.path.startswith('/v1/requests/'):return self.send_json(404,{'error':'unknown endpoint'})
            rid=self.path.rsplit('/',1)[-1]
            with service.lock:result=service.results.get(rid)
            self.send_json(200 if result else 404,result or {'error':'unknown or expired request'})
    return Handler


def main():
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,help='Qwen3 checkpoint path or Hub id')
    p.add_argument('--policy',choices=['dense','per_head','group_mean'],default='per_head',
                   help='Quest page selection')
    p.add_argument('--method',choices=['dense','sparse','periodic16','sparse_repairer'],default='sparse_repairer')
    p.add_argument('--entropy-threshold',type=float,default=.5)
    p.add_argument('--page-budget',type=int,default=7,help='selected 64-token pages')
    p.add_argument('--blocks',type=int,default=4096,help='KV pool size in 64-token pages')
    p.add_argument('--concurrency',type=int,default=8)
    p.add_argument('--disable-cuda-graph',action='store_true')
    p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8099)
    args=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    model=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,
        attn_implementation='sdpa').cuda().eval()
    tokenizer=AutoTokenizer.from_pretrained(args.model)
    graph=not args.disable_cuda_graph
    from sparse_repairer.runner import Runner
    if (args.policy=='dense')!=(args.method=='dense'):
        p.error('dense policy and dense method must be selected together')
    # CUDA graphs, metadata reuse and plan reuse are enabled together.
    runner=Runner(model,blocks=args.blocks,budget=args.page_budget,policy=args.policy,
        cuda_graph=graph,mixed_graph=graph,attention_routing='packed',
        metadata_reuse=graph,plan_reuse=graph)
    service=Service(runner,tokenizer,concurrency=args.concurrency,method=args.method,
                    entropy_threshold=args.entropy_threshold)
    worker=threading.Thread(target=service.work,daemon=True);worker.start()
    http=ThreadingHTTPServer((args.host,args.port),handler(service))
    print(f'READY http://{args.host}:{args.port} method={args.method}',flush=True)
    try:http.serve_forever()
    finally:service.stop.set();http.server_close()


if __name__=='__main__':main()
