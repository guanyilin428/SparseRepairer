"""Exact checkpoint/restore of in-flight requests.

A request checkpoint holds its tokens, RNG state, repair cursor and every
per-page cache the pool owns (KV and Quest page statistics). A cohort checkpoint stages one request at a time and swaps atomically.
"""
import dataclasses
import json
import math
import os
import shutil
import time
import uuid
from pathlib import Path
import torch
from .scheduler import Request

PAGE_ARRAYS = ('k','v','kmin','kmax')


@torch.inference_mode()
def save(path, scheduler, request, identity, stats):
    started=time.perf_counter()
    p=scheduler.runner.pool
    length=p.lengths[request.id]
    pages=p.tables[request.id][:math.ceil(length/p.page_size)]
    arrays={}
    for name in PAGE_ARRAYS:
        source=getattr(p,name,None)
        if source is None:continue
        dest=torch.empty((p.layers,len(pages),*source.shape[2:]),dtype=p.dtype,device='cpu')
        for layer in range(p.layers):dest[layer].copy_(source[layer,pages].cpu())
        arrays[name]=dest
    state={f.name:getattr(request,f.name) for f in dataclasses.fields(request) if f.name!='generator'}
    if state.get('pending_sparse_logits') is not None:
        state['pending_sparse_logits']=state['pending_sparse_logits'].detach().cpu()
    elapsed=started-scheduler.start
    obj=dict(version=1,identity=identity,request=state,rng=request.generator.get_state(),
             length=length,arrays=arrays,
             elapsed=elapsed,rotation=scheduler.rotation,stats=stats)
    path=Path(path);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    torch.save(obj,tmp);os.replace(tmp,path)
    duration=time.perf_counter()-started
    scheduler.start+=duration
    return duration


@torch.inference_mode()
def restore(path,scheduler,identity):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    if obj['version']!=1 or obj['identity']!=identity:raise ValueError('checkpoint identity mismatch')
    request=Request(**obj['request'])
    p=scheduler.runner.pool
    if request.pending_sparse_logits is not None:
        request.pending_sparse_logits=request.pending_sparse_logits.to(p.device)
    p.ensure(request.id,len(request.prompt)+request.max_new)
    pages=p.tables[request.id][:math.ceil(obj['length']/p.page_size)]
    for name,value in obj['arrays'].items():
        dest=getattr(p,name)
        for layer in range(p.layers):dest[layer,pages]=value[layer].to(p.device)
    p.lengths[request.id]=obj['length']
    request.generator=torch.Generator(device=p.device)
    request.generator.set_state(obj['rng'])
    scheduler.requests.append(request)
    scheduler.rotation=obj['rotation']
    scheduler.start=time.perf_counter()-obj['elapsed']
    return request,obj['stats']


def state(request):
    return {f.name:getattr(request,f.name) for f in dataclasses.fields(request) if f.name!='generator'}


def save_cohort(path,scheduler,identity,stats):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    current=path/'current.json'
    old=json.loads(current.read_text()) if current.exists() else None
    generation=uuid.uuid4().hex;dest=path/generation;dest.mkdir()
    began=time.perf_counter();start_before=scheduler.start
    logical_elapsed=began-start_before
    entries=[]
    for i,request in enumerate(scheduler.requests):
        if request.state in ('waiting','done'):
            entries.append(dict(state=state(request)))
        else:
            file=f'{i}.pt'
            save(dest/file,scheduler,request,{**identity,'request':request.id},{})
            entries.append(dict(file=file,request=request.id))
    value=dict(version=1,identity=identity,generation=generation,entries=entries,
               rotation=scheduler.rotation,elapsed=logical_elapsed,stats=stats)
    tmp=current.with_suffix('.tmp');tmp.write_text(json.dumps(value)+'\n');os.replace(tmp,current)
    if old:shutil.rmtree(path/old['generation'])
    duration=time.perf_counter()-began
    scheduler.start=start_before+duration
    return duration


def restore_cohort(path,scheduler,identity):
    path=Path(path);value=json.loads((path/'current.json').read_text())
    if value['version']!=1 or value['identity']!=identity:raise ValueError('cohort checkpoint identity mismatch')
    for entry in value['entries']:
        if 'state' in entry:scheduler.requests.append(Request(**entry['state']))
        else:restore(path/value['generation']/entry['file'],scheduler,{**identity,'request':entry['request']})
    scheduler.rotation=value['rotation']
    scheduler.start=time.perf_counter()-value['elapsed']
    return value['stats']
