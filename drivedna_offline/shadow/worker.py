"""Unprivileged inference subprocess. Receives JSON; never imports CARLA."""
import argparse
import json
import sys
import time
import os
import numpy as np
from .predictor import Predictor
from .clock import seconds


def emit(value):
    print(json.dumps(value, allow_nan=False), flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--contract',required=True)
    parser.add_argument('--fault',default='none',choices=['none','exception','timeout','nan','load_failure'])
    args=parser.parse_args()
    try:
        if args.fault=='load_failure': raise ValueError('Explicit fault probe: model unavailable')
        predictor=Predictor(args.contract)
        emit({'kind':'ready','status':'ready','python':sys.version,'numpy':np.__version__,'pid':os.getpid(),
              'contract_hash':predictor.contract['contract_hash']})
    except Exception as exc:
        emit({'kind':'ready','status':'model_load_failed','reason':str(exc)}); return
    for line in sys.stdin:
        task=json.loads(line); begin=seconds()
        try:
            if args.fault=='timeout': time.sleep(10)
            if args.fault=='exception': raise RuntimeError('Explicit inference exception probe')
            result=predictor.predict(task['features'])
            if args.fault=='nan': raise ValueError('Explicit invalid-output NaN probe')
        except Exception as exc:
            result={'status':'inference_error','reason':str(exc)}
        end=seconds()
        emit(dict(result, kind='result', task_id=task['task_id'],episode_id=task['episode_id'],
                  worker_start=begin,worker_end=end,queue_seconds=begin-task['submitted_wall'],
                  inference_seconds=end-begin))


if __name__=='__main__': main()
