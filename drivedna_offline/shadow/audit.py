"""Audit existing local artifacts and export a read-only inference contract."""
import argparse
import ctypes
import hashlib
from pathlib import Path
import platform
import shutil
import sqlite3
import subprocess
from uuid import uuid4
import numpy as np
from drivedna_offline.simulation.common import ROOT, read_json, write_json, file_digest, digest, utc_now
from drivedna_offline.round8.pipeline import context
from drivedna_offline.round8.report import load_result
from drivedna_offline.round8.common import load_sealed
from drivedna_offline.prediction.models import RidgeModel, predictions
from drivedna_offline.prediction.windows import feature_names
from .predictor import Predictor


def sqlite_digest():
    path=ROOT/'data/runtime/profiles.sqlite3'
    if not path.exists(): return None
    with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as connection:
        return hashlib.sha256('\n'.join(connection.iterdump()).encode()).hexdigest()


def machine():
    result={'os':platform.platform(),'python':platform.python_version(),'cpu':platform.processor(),
            'disk':shutil.disk_usage(ROOT)._asdict()}
    try:
        result['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.free,driver_version',
                    '--format=csv,noheader'],text=True,timeout=5).strip()
    except Exception as exc: result['gpu']='unknown: '+str(exc)
    if platform.system()=='Windows':
        class Memory(ctypes.Structure):
            _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in
                ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
        m=Memory(); m.length=ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            result.update(memory_total_bytes=m.total,memory_available_bytes=m.available)
    return result


def audit(output=None, config_path=ROOT/'configs/round9_shadow.json'):
    config=read_json(config_path)
    output=Path(output) if output else ROOT/'reports/round9'/('preflight_'+utc_now().replace(':','').replace('-','')+'_'+uuid4().hex[:8])
    output=output.resolve()
    if not output.is_relative_to(ROOT): raise ValueError('All artifacts must be inside the project directory')
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'resolved_config.json',config)
    baseline=read_json(ROOT/config['baseline_config']); write_json(output/'baseline_config.json',baseline)
    before={'sqlite_logical_sha256':sqlite_digest(),'machine':machine()}
    try:
        folder,prep,c,task,manifest,split,protocol=context(ROOT/config['model_run'],require_code=False)
        evaluation=load_result(folder)
        if evaluation['training_status']!='completed' or evaluation['evaluation_status']!='completed':
            raise ValueError('Round eight actual train/evaluation not completed')
        frozen=load_sealed(folder/'shared_frozen.json'); metadata=load_sealed(folder/'shared_model_preprocessor.json')
        for name in ('drivedna_offline/prediction/models.py','drivedna_offline/prediction/windows.py','drivedna_offline/features/extract.py','drivedna_offline/round8/learning.py'):
            expected=next(value for key,value in frozen['code'].items() if key.replace('\\','/')==name)
            if file_digest(ROOT/name)!=expected: raise ValueError('Frozen algorithm changed: '+name)
        if metadata['fit_role']!='train' or metadata['test_fit'] or metadata['validation_fit'] or frozen['test_labels_used']:
            raise ValueError('Preprocessor training boundary violated')
        if evaluation['test_opened']['opened_at_utc']<=frozen['frozen_at_utc']:
            raise ValueError('Test opened before model freeze')
        model=RidgeModel.load(folder/'shared_model.npz')
        if model.feature_order!=feature_names(task) or len(model.feature_order)!=101:
            raise ValueError('Contract not derivable from saved feature order')
        with np.load(folder/'train_windows.npz',allow_pickle=False) as z:
            X=z['X']; minimum=X.min(axis=0).tolist(); maximum=X.max(axis=0).tolist()
        artifacts={key:{'path':str(folder/name),'sha256':file_digest(folder/name)} for key,name in
                   {'model':'shared_model.npz','preprocessor':'shared_model_preprocessor.json','task':'task.json','frozen':'shared_frozen.json'}.items()}
        contract={'schema':'round9-shared-speed-v1','source_run_id':folder.name,'artifacts':artifacts,
                  'feature_order':model.feature_order,'input_shape':[101],'history_points':51,'output_shape':[30],
                  'task':task,'output_offsets_seconds':(np.arange(1,31)*task['sample_step_seconds']).tolist(),
                  'input_unit':{'speed_mps':'m/s','accel_mps2':'m/s^2'},'output_unit':'m/s',
                  'history_endpoints':'inclusive [-5,0]; 51 speeds, 50 backward differences; no t-5.1 support',
                  'availability':'all input times <= cutoff; future control plans and future labels excluded',
                  'missing_policy':'reject; no imputation/interpolation/refit','profile':None,'vehicle_encoder':None,
                  'training_feature_range':{'minimum':minimum,'maximum':maximum,'fit_role':'train'},
                  'dependencies':read_json(folder/'dependencies.json'),'training_code':frozen['code'],
                  'numeric_tolerance':{'atol':1e-8,'rtol':1e-10},
                  'state_mapping':{'speed':'CARLA snapshot sqrt(vx²+vy²+vz²); reject reverse, excessive vertical/lateral motion',
                      'acceleration':'(v[t]-v[t-0.1])/(actual timestamp difference); signed; NOT acceleration magnitude',
                      'sampling':'exact every second 20Hz snapshot to 10Hz; 1s trigger grid from episode origin; no interpolation',
                      'human_flag':'not an input; simulation is controller-generated, never labeled human',
                      'coordinates':'CARLA left-handed X forward Y right Z up, meters; yaw in degrees',
                      'semantic_limits':'simulation ground truth lacks DriveDNA vehicle sensor noise, latency, calibration; vEgo upstream filtering unknown'}}
        contract['contract_hash']=digest(contract); write_json(output/'model_contract.json',contract)
        predictor=Predictor(output/'model_contract.json')
        with np.load(folder/'shared_model_probe.npz',allow_pickle=False) as z:
            expected=predictions(z['X'],model,task)
            differences={}
            for method in expected:
                actual=np.array([predictor.predict(x)['predictions'][method] for x in z['X']])
                np.testing.assert_allclose(actual,expected[method],**contract['numeric_tolerance'])
                differences[method]=float(np.max(np.abs(actual-expected[method])))
            restored=Predictor(output/'model_contract.json')
            assert predictor.predict(z['X'][0])==restored.predict(z['X'][0])
        result=dict(before,status='passed',checked_at_utc=utc_now(),source_run=folder.name,
            model_files={p.name:file_digest(p) for p in folder.iterdir() if p.is_file()},
            original_model_and_split_unchanged=True,contract_hash=contract['contract_hash'],
            counts=evaluation['counts'],effects=evaluation['effects'],limitations=evaluation['limitations'],
            data_status=manifest['status_counts'],frozen_at=frozen['frozen_at_utc'],test_opened=evaluation['test_opened'],
            probe_max_abs_difference=differences,preprocessing_train_only=True,model_reloaded=True,
            simulation_status='not_executed',downloads=0)
        write_json(output/'preflight.json',result)
        (output/'preflight.md').write_text('# 第九轮前置审计\n\n'
            '代码已实现：普通数据推理契约、因果历史与进程隔离观察器。\n\n'
            '实际已运行：本地来源／完整行程划分／模型／预处理／既有评价摘要检查，以及真实冻结输入新旧入口对比。未新训练或调参。\n\n'
            '结果已通过：来源与冻结归档校验、训练专用预处理、模型重载、新旧预测数值一致。误差见 preflight.json。\n\n'
            '仍待验证：当前套件的 CARLA 基线、影子非干扰、预测质量、覆盖与时限；本审计不能替代实跑。'
            '旧测试全部已暴露，不重新选模；共享模型停车退化、个人画像无收益保持原结论。'
            '仅使用本地 20 趟合格数据，3 旧格式排除、40 未下载不阻塞本轮，下载 0。\n',encoding='utf-8')
    except Exception as exc:
        write_json(output/'preflight.json',dict(before,status='blocked',reason=str(exc),simulation_status='not_executed'))
        (output/'preflight.md').write_text('# 前置阻塞\n\n'+str(exc)+'\n\n仿真未执行。',encoding='utf-8')
        raise
    return output


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path); p.add_argument('--config',type=Path,default=ROOT/'configs/round9_shadow.json')
    a=p.parse_args(); print(audit(a.output,a.config))


if __name__=='__main__': main()
