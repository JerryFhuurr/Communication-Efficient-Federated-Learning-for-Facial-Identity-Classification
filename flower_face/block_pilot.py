"""Local deterministic Flower Message simulation, three five-round arms."""
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.serverapp.strategy.strategy_utils import aggregate_arrayrecords

from compression import block_qsgd as codec
from federated_compression.updates import decode_block_update
from flower_face import client_app, cifar10_task
from flower_face.block_feedback import save
from flower_face.communication import measure_message
from flower_face.reproducibility import model_hash
from flower_face.task import seed_everything

ROOT = Path.cwd()
WORK = ROOT / 'outputs/block1024-dec14'
BASE = ROOT / 'outputs/cifar60-ef-dec10'
# Set FL_MIRROR_ROOT to the Windows outputs directory to mirror runs from WSL.
MIRROR = Path(os.environ.get('FL_MIRROR_ROOT', ROOT / 'outputs' / 'mirror')) / WORK.name
SAMPLES = (1, 3, 5)
STEPS = 5


def publish(name, data):
    save(WORK / name, data)
    MIRROR.mkdir(parents=True, exist_ok=True)
    save(MIRROR / name, data)


def log(*msg):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), *msg, flush=True)


def client(cfg, step, idx, phase, state_path):
    started = time.monotonic()
    work = Path(cfg['output-dir'])
    state = torch.load(state_path, weights_only=True)['state']
    request = Message(content=RecordDict({'arrays':ArrayRecord(state),
        'config':ConfigRecord({'server-round':step, 'lr':cfg['learning-rate']})}),
        dst_node_id=idx+1, message_type=phase)
    down = measure_message(request)['serialized_object_bytes']
    ctx = SimpleNamespace(run_config=cfg, node_config={'partition-id':idx,'num-partitions':4})
    if phase == 'train':
        batches = 0

        def progress(model, args):
            nonlocal batches
            if isinstance(model, cifar10_task.Net):
                batches += 1
                if batches in (1, 11, 51, 101, 176):
                    log(work.name,step,idx,'batch',batches,'of 176',round(time.monotonic()-started,1),'s')

        handle = torch.nn.modules.module.register_module_forward_pre_hook(progress)
        try:
            reply = client_app.train(request, ctx)
        finally:
            handle.remove()
    else:
        reply = client_app.evaluate(request, ctx)
    measured = measure_message(reply)
    row = dict(down=down, up=measured['serialized_object_bytes'],
               payload=measured['codec_payload_bytes'], **dict(reply.content['metrics']))
    if phase == 'train':
        row.update(json.loads((work / f'{step:02}-{idx}.json').read_text()))
        p = row['selected']
        assert row['up'] == row['trial_bytes'][str(p)]
        assert row['payload'] >= row['norm_bytes'] > 0
        if work.name == 'adaptive':
            assert row['D_add'] <= cfg['llz-budget']
        if work.name == 'qsgd' and step in SAMPLES:
            save(work / f'sample-{step}-{idx}.pt',dict(reply.content['qsgd']))
        # Server-side decode uses only the transmitted packet and round reference.
        t0 = time.monotonic()
        delta = decode_block_update(reply.content['qsgd'],state,block=cfg['block-size'],
                                    levels=cfg['qsgd-levels'],p=reply.content['update']['p'],
                                    window=cfg['llz-window'])
        row['server_decode_s'] = time.monotonic()-t0
        save(work / f'delta-{idx}.pt',delta)
        log(work.name,step,idx,'training reply',row['up'],'bytes, D_total',round(row['D_total'],6))
    row['elapsed_s'] = time.monotonic()-started
    return row


def calibration_error(pair):
    step,idx = pair
    folder = WORK/'qsgd'
    packets = torch.load(folder/f'sample-{step}-{idx}.pt',weights_only=True)
    stats = json.loads((folder/f'{step:02}-{idx}.json').read_text())
    error = 0.
    for packet in packets.values():
        size = len(packet) - codec.HEADER.size
        blocks = (size + 1031)//1032
        n = size - blocks*8
        codes, norms = codec.unpack(packet,n,1024,127,-1,128)
        llz = codec.pack(codes,norms,1024,127,1,128)
        rec, scales = codec.unpack(llz,n,1024,127,1,128)
        assert np.max(np.abs(rec.astype(np.int32)-codes),initial=0) <= 1
        z = codec.reconstruct(codes,norms,1024,127,np.float32)
        y = codec.reconstruct(rec,scales,1024,127,np.float32)
        error += float(np.sum((z.astype(float)-y)**2))
    ratio = error/stats['input_energy']
    log('calibration',step,idx,ratio)
    return dict(step=step,client=idx,D_add=ratio)


def round_state(pool, cfg, work, step, state, parent):
    start = time.monotonic()
    publish('progress.json',dict(arm=work.name,round=step,status='training'))
    log('starting',work.name,step)
    def collect(phase, path):
        jobs = [pool.submit(client,cfg,step,i,phase,path) for i in range(4)]
        return [job.result() for job in jobs]
    train = collect('train',work/f'round-{step-1:02}.pt')
    records = [RecordDict({'arrays':ArrayRecord(torch.load(work/f'delta-{i}.pt',weights_only=True)),
        'metrics':MetricRecord({'num-examples':row['num-examples']})}) for i,row in enumerate(train)]
    mean = aggregate_arrayrecords(records,'num-examples').to_torch_state_dict()
    state = {key:value+mean[key] for key,value in state.items()}
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise FloatingPointError('Nonfinite global model')
    save(work/'validation.pt',dict(state=state))
    val = collect('evaluate',work/'validation.pt')
    assert sum(r['num-examples'] for r in train)==45000
    assert sum(r['num-examples'] for r in val)==5000
    inp = sum(r['input_energy'] for r in train)
    energy = sum(r['energy'] for r in train)
    result = dict(round=step, parent=parent, model_sha256=model_hash(state),
         validation_accuracy=float(np.mean([r['eval_acc'] for r in val])*100),
         validation_loss=float(np.mean([r['eval_loss'] for r in val])),
         train_loss=float(np.mean([r['train_loss'] for r in train])),
         D_total=energy/inp, D_Q=sum(r['q_error'] for r in train)/inp,
         D_add=sum(r['added'] for r in train)/inp, residual_energy=energy,
         norm_bytes=sum(r['norm_bytes'] for r in train),
         upload_bytes=sum(r['up'] for r in train),
         total_bytes=sum(r['down']+r['up'] for r in train+val),
         compression_s_per_reply=float(np.mean([r['compression_s'] for r in train])),
         seconds=time.monotonic()-start,train_clients=train,validation_clients=val)
    json.dumps(result,allow_nan=False)
    save(work/f'round-{step:02}.pt',dict(state=state,row=result))
    log(work.name,step,'accuracy',result['validation_accuracy'],'D_total',result['D_total'],'time',result['seconds'])
    return state,result


def run(pool, name, method, meta, initial, budget=0.):
    work=WORK/name
    (work/'residuals').mkdir(parents=True,exist_ok=True)
    cfg=dict(meta['config'])
    cfg.update({'block-size':1024,'compression':method,'llz-budget':budget,
                'llz-p':1 if name=='p1' else 0,'num-server-rounds':STEPS,'output-dir':str(work)})
    if (work/'config.json').exists():
        assert json.loads((work/'config.json').read_text()) == cfg
    save(work/'config.json',cfg)
    state=initial
    parent=model_hash(state)
    save(work/'round-00.pt',dict(state=state))
    history=[]
    for step in range(1,STEPS+1):
        ck=work/f'round-{step:02}.pt'
        if ck.exists():
            data=torch.load(ck,weights_only=True)
            state,row=data['state'],data['row']
            assert row['parent']==parent and model_hash(state)==row['model_sha256']
        else:
            state,row=round_state(pool,cfg,work,step,state,parent)
        assert all((work/'residuals'/f'{step:02}-{i}.pt').exists() for i in range(4))
        history.append(row)
        parent=row['model_sha256']
        publish(name+'.json',history)
    return dict(accuracy=row['validation_accuracy'],max_D_total=max(r['D_total'] for r in history),
                upload_bytes=sum(r['upload_bytes'] for r in history),
                total_bytes=sum(r['total_bytes'] for r in history),
                residual_energy=[r['residual_energy'] for r in history],
                D_total=[r['D_total'] for r in history],
                seconds=sum(r['seconds'] for r in history))


def main():
    meta=json.loads(next((BASE/'attempts').glob('*/experiment.json')).read_text())
    cfg=meta['config']
    assert cfg['error-feedback'] and cfg['seed']==42 and cfg['qsgd-levels']==127
    assert cfg['llz-window']==128 and cfg['learning-rate']==0.03
    assert hashlib.sha256(Path(cfg['manifest']).read_bytes()).hexdigest()==meta['manifest_sha256']
    cifar10_task.read_manifest(cfg['manifest'])
    seed_everything(42)
    initial=cifar10_task.Net(10).state_dict()
    assert model_hash(initial)==meta['initial_model_sha256']
    publish('protocol.json',dict(source=meta['initial_model_sha256'],manifest=meta['manifest_sha256'],
        settings=cfg,rounds_per_arm=STEPS,block_size=1024,EF=True,
        calibration='lower quartile of p=1 added error / corrected input energy, four QSGD clients at rounds 1,3,5',
        accounting='local Flower Message object graphs, all 16 messages per round, including norms, excluding transport',
        timing='delta construction through local reconstruction and trial sizing, excluding checkpoint I/O',
        arms=['qsgd','p1','adaptive'],stop='five rounds only, manual review before extension'))
    log('verified manifest and initial model',model_hash(initial))
    result={}
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        result['qsgd']=run(pool,'qsgd','qsgd',meta,initial)
        result['p1']=run(pool,'p1','qsgd-llz',meta,initial)
        publish('progress.json',dict(status='calibrating'))
        samples=list(pool.map(calibration_error,[(s,i) for s in SAMPLES for i in range(4)]))
        budget=float(np.quantile([r['D_add'] for r in samples],.25))
        publish('calibration.json',dict(budget=budget,samples=samples))
        result['adaptive']=run(pool,'adaptive','qsgd-llz-adaptive',meta,initial,budget)
    publish('result.json',dict(status='completed',results=result,budget=budget))
    publish('progress.json',dict(status='completed'))
    log('completed',result)


if __name__=='__main__':
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK/'batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
