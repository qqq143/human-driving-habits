"""Explicit REAL CARLA lifecycle verification; operator demo, no driver endorsement.

Requires the long-term and temporary deceleration candidates to have passed.
Creates four actual stop episodes, then leaves the active policy at baseline v1.
"""
import json
import os
import subprocess
from uuid import uuid4

from drivedna_offline.feedback.store import FeedbackStore
from drivedna_offline.simulation.common import ROOT, utc_now, write_json


def main():
    dataset, driver = 'DriveDNA-Sample', 'driver_078'
    destination = ROOT / 'reports/round6/lifecycle' / uuid4().hex
    destination.mkdir(parents=True)
    evidence = {'source':'explicit_operator_demo','public_driver_endorsement':False,'steps':[], 'status':'running'}
    with FeedbackStore() as store:
        candidates = store.candidates(dataset,driver)
        passed = next(c for c in candidates if c['scope']=='long_term' and c['kind']=='smoother_deceleration' and c['status']=='passed')
        temporary = next(c for c in candidates if c['scope']=='temporary' and c['kind']=='smoother_deceleration' and c['status']=='passed')
        failed = next(c for c in candidates if c['scope']=='long_term' and c['kind']=='softer_start' and c['status']=='failed')
        baseline = store.root(dataset,driver)['version']
        assert store.state(dataset,driver)['active_version'] == baseline
        old_state = store.state(dataset,driver)
        try:
            store.schedule(dataset,driver,failed['version'],'lifecycle_demo')
        except ValueError as exc:
            assert store.state(dataset,driver) == old_state
            evidence['steps'].append({'action':'failed_candidate_activation_rejected','reason':str(exc)})
        else:
            raise AssertionError('An unvalidated/failed candidate was activated')
        store.schedule(dataset,driver,passed['version'],'lifecycle_demo')
    with FeedbackStore() as reopened:
        state = reopened.state(dataset,driver)
        assert state['active_version'] == baseline and state['scheduled_version'] == passed['version']
        evidence['steps'].append({'action':'reopen_after_schedule','state':state})
    write_json(destination/'evidence.json',evidence)

    def run(trip_id, expected_version, expected_temporary):
        command = [str(ROOT/'.venv-carla-0915/Scripts/python.exe'),'-m','drivedna_offline.feedback.experiment',
                   'trip','--scenario','stop','--trip-id',trip_id]
        result = subprocess.run(command,cwd=ROOT,env={**os.environ,'PYTHONUTF8':'1'},capture_output=True,text=True,encoding='utf-8')
        (destination/(trip_id+'.log')).write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
        with FeedbackStore() as store:
            trip = store.get_trip(trip_id)
            state = store.state(dataset,driver)
        evidence['steps'].append({'action':'actual_trip','at_utc':utc_now(),'command':command,'exit_code':result.returncode,'trip':trip,'state':state})
        write_json(destination/'evidence.json',evidence)
        assert result.returncode == 0, result.stdout + result.stderr
        assert trip['status'] == 'completed' and trip['payload']['profile_version'] == expected_version
        assert trip['payload']['temporary_candidate_id'] == expected_temporary
        print(trip_id,'passed',flush=True)

    run('round6-enabled-'+uuid4().hex,passed['version'],None)
    with FeedbackStore() as store:
        store.schedule(dataset,driver,baseline,'lifecycle_demo_rollback')
        assert store.state(dataset,driver)['active_version'] == passed['version']
    run('round6-rollback-'+uuid4().hex,baseline,None)
    run(temporary['trip_id'],baseline,temporary['candidate_id'])
    run('round6-after-temporary-'+uuid4().hex,baseline,None)
    with FeedbackStore() as reopened:
        evidence['final_state'] = reopened.state(dataset,driver)
        evidence['history'] = reopened.history(dataset,driver)
        assert evidence['final_state']['active_version'] == baseline and evidence['final_state']['scheduled_version'] is None
        evidence['profile_versions'] = [r[0] for r in reopened.conn.execute('SELECT version FROM profile_versions WHERE dataset_id=? AND driver_id=? ORDER BY version',(dataset,driver))]
    evidence['status'] = 'passed'
    write_json(destination/'evidence.json',evidence)
    write_json(ROOT/'reports/round6/lifecycle_verification.json',evidence)
    print(json.dumps({'status':'passed','actual_trips':4,'final_active_version':baseline,'path':str(destination)}))


if __name__ == '__main__':
    main()
