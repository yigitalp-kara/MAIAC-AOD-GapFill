#!/usr/bin/env python3
"""One-shot dependency chain: verified station inputs, then fixed candidates."""
import fcntl,json,subprocess,sys,time
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,identity_hash,sha256_file
from src.revision.tuning_masks import now


def read(p):return json.loads(p.read_text())
def require(v,message):
    if not v:raise ValueError(message)


def main():
    config=PROJECT/'config/aeronet_prediction_v1.json';d=read(config)
    integration=PROJECT/'results/rebuild_2026_12_08/aeronet_prediction_integration_v1'
    inputs=PROJECT/d['inputs'];out=PROJECT/'results/rebuild_2026_12_08/aeronet_predictions_v1'
    pipeline=PROJECT/'results/rebuild_2026_12_08/aeronet_prediction_pipeline_v1';pipeline.mkdir(parents=True,exist_ok=True)
    with (pipeline/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ip=read(integration/'plan.json');proof=read(integration/'independent_verification.json')
        require(proof['state']=='passed' and proof['signature']==ip['signature'],'Prediction integration not verified')
        require(read(inputs/'plan.json')['signature']==d['input_signature'],'Input registration differs')
        files=[config,Path(__file__),PROJECT/'scripts/predict_aeronet_candidates.py',PROJECT/'scripts/verify_aeronet_predictions.py',
               integration/'plan.json',integration/'independent_verification.json',inputs/'plan.json']
        plan={'input_signature':d['input_signature'],'integration_signature':ip['signature'],'output':str(out.relative_to(PROJECT)),
              'workers':4,'threads_per_model':4,'timeout_hours':24,'source_sha256':{str(p):sha256_file(p) for p in files}}
        plan['signature']=identity_hash(plan)
        if (pipeline/'plan.json').exists():require(read(pipeline/'plan.json')==plan,'Pipeline registration changed')
        else:atomic_json(pipeline/'plan.json',plan)
        status={'state':'waiting_for_verified_inputs','started_utc':now(),'production_model_selected':False,'model_fit_performed':False}
        atomic_json(pipeline/'status.json',status);deadline=time.monotonic()+24*3600
        try:
            while True:
                for p,h in plan['source_sha256'].items():require(sha256_file(Path(p))==h,'Pipeline source changed')
                s=read(inputs/'status.json');require(s['state']!='failed','Station inputs failed: '+str(s.get('error')))
                if s['state']=='complete_and_independently_verified':
                    v=read(inputs/'independent_verification.json');require(v['state']=='passed' and v['signature']==d['input_signature'],'Station input verification differs');break
                require(time.monotonic()<deadline,'Station input wait expired');time.sleep(15)
            status.update(state='running_candidate_predictions',input_verified_utc=v['verified_utc'],updated_utc=now());atomic_json(pipeline/'status.json',status)
            subprocess.run([sys.executable,str(PROJECT/'scripts/predict_aeronet_candidates.py'),'--out-dir',str(out),
                '--integration-dir',str(integration),'--workers','4','--threads','4','--verify-after'],cwd=PROJECT,check=True)
            v=read(out/'independent_verification.json');require(v['state']=='passed','Prediction verification failed')
            status.update(state='complete_and_independently_verified',completed_utc=now(),prediction_signature=v['signature']);atomic_json(pipeline/'status.json',status)
        except Exception as exc:
            status.update(state='failed',error=repr(exc),updated_utc=now());atomic_json(pipeline/'status.json',status);raise


if __name__=='__main__':main()
