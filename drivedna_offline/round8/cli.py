"""Explicit commands only; the Streamlit reader never calls these functions."""
import argparse
import uuid
from pathlib import Path
from .common import CONFIG, write_json, utc_now
from .pipeline import prepare, train_shared, train_personal, evaluate
from .report import render


def main():
    parser=argparse.ArgumentParser(description='Round8 real DriveDNA offline forecasting')
    parser.add_argument('command',choices=['prepare','train-shared','train-personal','evaluate','report','run'])
    parser.add_argument('--config',type=Path,default=CONFIG); parser.add_argument('--run',type=Path)
    args=parser.parse_args(); folder=args.run
    try:
        if args.command in ('prepare','run'):
            folder,prep=prepare(args.config)
            print('run_folder:',folder,flush=True); print('preparation:',prep['status'],flush=True)
            if prep['status']!='ready':
                print('not_executed:',prep['reason']); render(folder); return 2
            if args.command=='prepare': return 0
        elif folder is None: parser.error('--run is required')
        stages={'train-shared':train_shared,'train-personal':train_personal,'evaluate':evaluate,'report':render}
        if args.command=='run':
            for name,func in stages.items():
                result=func(folder); print(name, str(result) if name=='report' else result.get('training_status','completed'),flush=True)
        else:
            result=stages[args.command](folder)
            print(result if args.command=='report' else {k:result.get(k) for k in ('training_status','selected_alpha','profile_status','effects')})
        return 0
    except Exception as exc:
        if folder is not None and Path(folder).is_dir():
            write_json(Path(folder)/('failure_'+uuid.uuid4().hex+'.json'),{'stage':args.command,'time':utc_now(),'error':str(exc),'status':'failed'})
        print(type(exc).__name__+': '+str(exc)); return 1


if __name__=='__main__': raise SystemExit(main())
