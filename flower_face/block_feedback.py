"""Block QSGD training replies. Local state is scoped to a single run and client."""
from pathlib import Path
import json
import os
import time

import torch
from flwr.app import ConfigRecord, Message, RecordDict

from federated_compression.updates import block_candidates
from flower_face.communication import measure_message


def save(path, data):
    tmp = path.with_suffix('.tmp')
    if path.suffix == '.json':
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    else:
        torch.save(data, tmp)
    os.replace(tmp, path)


def encode(trained, reference, config, client, instruction, metrics):
    step = int(instruction.content['config']['server-round'])
    method = config['compression']
    block = config['block-size']
    levels = config['qsgd-levels']
    window = config['llz-window']
    budget = config['llz-budget']
    if not config['error-feedback'] or method not in ('qsgd','qsgd-llz','qsgd-llz-adaptive'):
        raise ValueError("This runner requires QSGD with feedback")
    fixed = -1 if method == 'qsgd' else config['llz-p']
    adaptive = method == 'qsgd-llz-adaptive'
    ps = (0, 1, 2) if adaptive else (fixed,)
    work = Path(config['output-dir'])
    residuals = work / 'residuals'
    stem = f'{step:02}-{client}'
    previous = None if step == 1 else torch.load(
        residuals / f'{step-1:02}-{client}.pt', weights_only=True)
    start = time.perf_counter()
    trials = block_candidates(trained, reference, previous, seed=config['seed'],
                              step=step, client=client, block=block, levels=levels,
                              window=window, tolerances=ps)
    replies = {}
    costs = {}
    for p, trial in trials.items():
        meta = ConfigRecord(dict(codec='BQ01', p=p, block=block, levels=levels,
                                 window=window, step=step))
        reply = Message(content=RecordDict(dict(metrics=metrics, update=meta,
                        client=ConfigRecord({'partition-id':client}),
                        qsgd=ConfigRecord(dict(trial['packets'])))), reply_to=instruction)
        replies[p] = reply
        costs[p] = measure_message(reply)['serialized_object_bytes']
    valid = [p for p in ps if not adaptive or trials[p]['D_add'] <= budget]
    chosen = min(valid, key=lambda p:(costs[p], p))
    elapsed = time.perf_counter() - start
    trial = trials[chosen]
    if not all(torch.isfinite(t).all() for t in trial['residual'].values()):
        raise FloatingPointError("Nonfinite residual")
    save(residuals / (stem + '.pt'), trial['residual'])
    stats = {k:v for k,v in trial.items() if k not in ('packets','residual')}
    stats.update(client=client, step=step, selected=chosen, compression_s=elapsed,
                 trial_bytes=costs, trial_ratios={p:t['D_add'] for p,t in trials.items()})
    save(work / (stem+'.json'), stats)
    return replies[chosen]
