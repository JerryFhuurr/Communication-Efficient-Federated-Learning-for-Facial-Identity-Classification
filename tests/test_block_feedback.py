import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, MetricRecord, Message, RecordDict
from compression import block_qsgd as codec, llz_p
from flower_face.block_feedback import encode
from federated_compression.updates import block_candidates, decode_block_update
from flower_face.communication import measure_message


def test_block():
    x = torch.linspace(-1, 1, 2063)
    x[:1024] = 0
    base = {'t':torch.zeros_like(x)}
    trials = block_candidates({'t':x}, base, None, seed=42, step=1, client=1,
                              block=1024, levels=127, window=128, tolerances=(-1,0,1,2))
    assert trials[0]['energy'] == trials[-1]['energy'] > 0
    for p,t in trials.items():
        pkt = t['packets']['t']
        codes,norms = codec.unpack(pkt,len(x),1024,127,p,128)
        assert len(norms)==3 and norms[0]==0 and t['norm_bytes']==24
        assert t['max_error'] <= max(0,p)
        if p == -1:
            dense = codes
            assert len(pkt)==codec.HEADER.size + 24 + len(x)
        else:
            assert pkt[codec.HEADER.size+24:] == llz_p.encode(dense,alphabet_bound=127,p=p,window_size=128)
        y = decode_block_update(t['packets'],base,block=1024,levels=127,p=p,window=128)
        assert torch.equal(t['residual']['t'],x-y['t'])
    assert torch.equal(trials[0]['residual']['t'],trials[-1]['residual']['t'])


def test_two_rounds(tmp_path):
    base = {'t':torch.zeros(2050)}
    x = torch.sin(torch.arange(2050).float())
    for method,p in [('qsgd',0),('qsgd-llz',0),('qsgd-llz',1),('qsgd-llz',2),('qsgd-llz-adaptive',0)]:
        path=tmp_path/(method+str(p))
        (path/'residuals').mkdir(parents=True)
        cfg={'block-size':1024,'qsgd-levels':127,'llz-window':128,'llz-budget':0.,
             'error-feedback':True,'compression':method,'llz-p':p,'seed':42,'output-dir':str(path)}
        prior=0
        for step in (1,2):
            instr=Message(content=RecordDict({'arrays':ArrayRecord(base),
                'config':ConfigRecord({'server-round':step})}),dst_node_id=1,message_type='train')
            r=encode({'t':x},base,cfg,0,instr,MetricRecord({'train_loss':1.,'num-examples':1}))
            chosen=r.content['update']['p']
            assert chosen==(-1 if method=='qsgd' else p)
            payload=r.content['qsgd']
            assert measure_message(r)['codec_payload_bytes']==len(payload['t'])
            y=decode_block_update(payload,base,block=1024,levels=127,p=chosen,window=128)
            saved=torch.load(path/'residuals'/f'{step:02}-0.pt',weights_only=True)['t']
            assert torch.equal(saved,x+prior-y['t'])
            prior=saved
