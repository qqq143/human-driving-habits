"""Download only indexed missing CSVs from the official authorized repository.

Use HF_TOKEN in the local environment after the account has dataset access.
No credential is printed or persisted; existing CSVs and index are never replaced.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import uuid
from urllib.request import Request,build_opener,HTTPRedirectHandler
from urllib.parse import urlparse,quote
from urllib.error import HTTPError,URLError

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from drivedna_offline.round8.data import scan
from drivedna_offline.round8.common import ROOT,read_json,write_json,utc_now,file_digest,require_inside
from drivedna_offline.data.adapters.drivedna import load_drive,config_from_index

REPOSITORY='HenryYHW/DriveDNA-Sample'
BASE='https://huggingface.co'


class SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        if urlparse(newurl).scheme!='https': raise ValueError('Refuse non-HTTPS download redirect')
        redirected=super().redirect_request(req,fp,code,msg,headers,newurl)
        if redirected is not None and urlparse(req.full_url).hostname!=urlparse(newurl).hostname:
            redirected.remove_header('Authorization')
        return redirected


def get(url,token,opener,limit):
    headers={'User-Agent':'drivedna-offline-data-preparation/1.0'}
    if token: headers['Authorization']='Bearer '+token
    with opener.open(Request(url,headers=headers),timeout=45) as response:
        content=response.read(limit+1)
        if len(content)>limit: raise ValueError('Download exceeds size bound')
        return content


def validate_csv(content,entry,protocol):
    cfg=config_from_index(entry['index_row'],dataset_id=protocol['dataset_id'],dataset_revision='download-validation',
        source_kind='real',speed_unit=protocol['input_units']['speed_unit'],time_unit=protocol['input_units']['time_unit'],
        distance_unit=protocol['input_units']['distance_unit'])
    d=load_drive(content,cfg,source_name='download-validation.csv')
    expected=entry['index_row']
    if len(d.frame)!=int(expected['csv_rows']) or len(d.metadata['raw_columns'])!=int(expected['csv_cols']):
        raise ValueError('Downloaded CSV does not match indexed row/column counts')
    if expected['csv_schema']=='drivedna_v1' and not {'time_s','vEgo','is_human'}<=set(d.metadata['raw_columns']):
        raise ValueError('Downloaded CSV missing required human-learning channels')
    return {'rows':len(d.frame),'columns':len(d.metadata['raw_columns']),
        'note':'Format validation only; normal quality gates and frozen splitting still required before training'}


def acquire(root=None,output=None,revision=None,execute=False,token=None,opener=None):
    root=require_inside(root or ROOT/'data/raw/drivedna_sample')
    output=require_inside(output or ROOT/'outputs/data_downloads'/uuid.uuid4().hex)
    output.mkdir(parents=True,exist_ok=False)
    protocol=read_json(ROOT/'configs/round5_protocol.json'); manifest=scan(root,protocol)
    missing=[e for e in manifest['entries'] if e['status']=='not_downloaded']
    entries=[{'trip_key':e['trip_key'],'upstream_path':e['index_row']['relative_csv_path'],
              'destination':e['expected_path']} for e in missing]
    result={'started_at_utc':utc_now(),'repository':REPOSITORY,'index_sha256':manifest['index_sha256'],
        'missing_count':len(missing),'entries':entries,'downloaded':[],'status':'planned',
        'existing_files_overwritten':False,'token_recorded':False}
    write_json(output/'plan.json',result)
    if not execute:
        write_json(output/'result.json',result);return output,result
    if not missing:
        result['status']='complete';write_json(output/'result.json',result);return output,result
    token=token or os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    if not token:
        result.update(status='access_required',reason='Official endpoint requires an approved account; configure HF_TOKEN locally or supply files manually')
        write_json(output/'result.json',result);return output,result
    opener=opener or build_opener(SafeRedirect())
    try:
        if revision is None:
            metadata=json.loads(get(BASE+'/api/datasets/'+REPOSITORY,token,opener,2_000_000))
            revision=metadata['sha']
        if not re.fullmatch(r'[0-9a-f]{40}',revision): raise ValueError('Use a fixed 40-character repository commit')
        result['upstream_commit']=revision
        remote_index=get(BASE+'/datasets/'+REPOSITORY+'/resolve/'+revision+'/index.csv',token,opener,2_000_000)
        if hashlib.sha256(remote_index).hexdigest()!=manifest['index_sha256']:
            raise ValueError('Remote index differs from local index; review revision before mixing datasets')
        for e in missing:
            path=require_inside(e['expected_path'],root)
            if path.exists(): raise ValueError('Destination appeared during download; refusing overwrite')
            upstream=e['index_row']['relative_csv_path']
            url=BASE+'/datasets/'+REPOSITORY+'/resolve/'+revision+'/'+quote(upstream,safe='/')
            content=get(url,token,opener,100_000_000)
            validation=validate_csv(content,e,protocol)
            path.parent.mkdir(parents=True,exist_ok=True)
            temp=require_inside(path.with_name(path.name+'.partial-'+uuid.uuid4().hex),root)
            with temp.open('xb') as stream: stream.write(content)
            # Atomic non-overwriting promotion on Windows and POSIX.
            os.link(temp,path);temp.unlink()
            result['downloaded'].append({'trip_key':e['trip_key'],'upstream_path':upstream,'path':str(path),
                'sha256':file_digest(path),'bytes':len(content),'validation':validation,'upstream_commit':revision})
            write_json(output/'result.json',result)
        result['status']='complete'
    except HTTPError as exc:
        result.update(status='access_required' if exc.code in (401,403) else 'download_failed',http_status=exc.code,
                      reason='Official server rejected request; no access checks were bypassed')
    except (URLError,OSError,ValueError,KeyError) as exc:
        result.update(status='download_failed',reason=str(exc) if isinstance(exc,(ValueError,KeyError)) else type(exc).__name__)
    result['finished_at_utc']=utc_now();write_json(output/'result.json',result)
    return output,result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--download',action='store_true')
    parser.add_argument('--revision');parser.add_argument('--output',type=Path);args=parser.parse_args()
    folder,result=acquire(output=args.output,revision=args.revision,execute=args.download)
    print(json.dumps({'status':result['status'],'missing':result['missing_count'],'downloaded':len(result['downloaded']),
        'report':str(folder/'result.json')},ensure_ascii=False))
    return 0 if result['status'] in ('planned','complete') else 2


if __name__=='__main__':raise SystemExit(main())
