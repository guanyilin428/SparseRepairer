import json
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from server import Service,handler
from sparse_repairer.runner import Runner
from test_quest_engine import tiny


class Tokenizer:
    eos_token_id=-1
    def __len__(self):return 64
    def decode(self,tokens,**kwargs):return ' '.join(map(str,tokens))


class ServiceTests(unittest.TestCase):
    def test_http_requests_complete_on_shared_worker(self):
        runner=Runner(tiny(),blocks=50,page_size=4,budget=2,policy='group_mean',backend='torch')
        service=Service(runner,Tokenizer(),concurrency=2,method='periodic4')
        http=ThreadingHTTPServer(('127.0.0.1',0),handler(service))
        http_thread=threading.Thread(target=http.serve_forever,daemon=True);http_thread.start()
        worker=threading.Thread(target=service.work,daemon=True);worker.start()
        base=f'http://127.0.0.1:{http.server_port}'
        try:
            ids=[]
            for i in range(3):
                req=urllib.request.Request(base+'/v1/generate',data=json.dumps(dict(input_ids=list(range(2,15+i)),max_new_tokens=9,seed=10+i)).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=10) as res:
                    self.assertEqual(res.status,202);ids.append(json.load(res)['id'])
            deadline=time.monotonic()+20
            while time.monotonic()<deadline:
                with service.lock:done=[service.results[x].copy() for x in ids]
                if all(x['status']=='completed' for x in done):break
                if service.failed:self.fail(service.failed)
                time.sleep(.01)
            self.assertTrue(all(x['status']=='completed' for x in done))
            for rid in ids:
                with urllib.request.urlopen(base+'/v1/requests/'+rid,timeout=10) as res:result=json.load(res)
                self.assertEqual(result['generated_tokens'],9)
                self.assertEqual(result['replayed_tokens'],8)
                self.assertEqual(result['repairs'],2)
        finally:
            service.stop.set();worker.join(timeout=10)
            http.shutdown();http.server_close();http_thread.join(timeout=10)


if __name__=='__main__':unittest.main()
