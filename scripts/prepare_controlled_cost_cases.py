#!/usr/bin/env python3
"""Prepare dense, common-input timing patches without model measurements or selection."""
import argparse,fcntl,os,sys,json,time
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import LAT,LON,SHAPE,atomic_json,identity_hash,sha256_file
from src.revision.controlled_cost import choose_patch
from src.revision.tuning_masks import now
from src.revision.subdaily import SubdailyReader,load_sources
from src.revision.orbit_grid_builder import add_features
from src.revision.tuning_inputs import audit_features
from src.revision.temporal_support import token_indices
from src.revision.fusion_numerics import support_rows,collapse_support

def read(p):return json.loads(p.read_text())
def require(v,msg):
    if not v:raise ValueError(msg)

def make_plan(config):
    d=read(config);plans={};paths=[config,Path(__file__),PROJECT/'src/revision/controlled_cost.py',PROJECT/'tests/test_controlled_cost.py',PROJECT/'src/revision/orbit_grid_builder.py',PROJECT/'src/revision/subdaily.py',PROJECT/'src/revision/tuning_inputs.py',PROJECT/'src/revision/fusion_numerics.py',PROJECT/'src/revision/temporal_support.py',PROJECT/'src/revision/fusion_family.py',PROJECT/'src/revision/fusion_evaluation.py',PROJECT/'src/revision/rf_stage_b.py',PROJECT/'src/revision/fusion_gate_inputs.py',PROJECT/'src/features/feature_engineering.py',PROJECT/'src/models/model_registry.py']
    for key,sigkey in [('input_source','input_signature'),('target_source','target_signature'),('mask_source','mask_signature'),('innovation_source','innovation_signature'),('registry','registry_signature'),('fusion_registry','fusion_signature')]:
        r=PROJECT/d[key];p,s,a=[read(r/n) for n in ['plan.json','summary.json','completion_audit.json']];require(p['signature']==s['signature']==d[sigkey] and s['state']=='complete' and a['state']=='passed' and all(a['checks'].values()),'Wrong/unaudited source '+key)
        require(sha256_file(r/'summary.json')==a.get('summary_sha256',a.get('output_sha256',{}).get('summary.json')),'Summary changed');paths += [r/n for n in ['plan.json','summary.json','completion_audit.json']]
        if key in ['registry','input_source']:
            v=read(r/'independent_verification.json');require(v['state']=='passed' and v.get('signature',v.get('plan_signature'))==p['signature'] and all(v['checks'].values()),'Independent source proof missing');paths.append(r/'independent_verification.json')
        plans[key]=(p,s)
    ip=plans['input_source'][0];rp=plans['registry'][0];fp=plans['fusion_registry'][0];base=PROJECT/ip['calendar_design'];paths+=[base/'spatial_masks.npz',PROJECT/ip['acquisition_manifest'],PROJECT/ip['acquisition_completion']]
    features=PROJECT/fp['feature_source'];fs=read(features/'summary.json');fa=read(features/'completion_audit.json');require(fa['state']=='passed' and fa['summary_sha256']==sha256_file(features/'summary.json'),'Feature source not audited');paths+=[features/'summary.json',features/'completion_audit.json']
    day_sources={}
    for case in d['cases']:
        day=case['date'];require(day in ip['dates'] and ip['day_sources'][day]['source_complete'],'Invalid case date');day_sources[day]={}
        for key in ['target_source','mask_source','innovation_source']:
            root=PROJECT/d[key];p,s=plans[key];h=s['day_manifest_sha256'][day];require(sha256_file(root/'days'/day/'manifest.json')==h,'Source day differs');day_sources[day][key]=h
        day_sources[day]['features']=fs['day_manifest_sha256'][day]
    models=[m for m in rp['models'] if m['pool']=='primary'];require(len(models)==18 and sum(m['save_tree_dispersion'] for m in models)==3 and len(fp['recipes'])==900,'Model family differs')
    for m in models:
        folder=PROJECT/m['source_root']/'models'/m['source_model_id'];require(sha256_file(folder/'manifest.json')==m['source_manifest_sha256'] and sha256_file(folder/'bundle.joblib')==m['bundle_sha256'],'Bundle changed');paths.extend([folder/'manifest.json',folder/'bundle.joblib'])
    p={**d,'models':models,'recipes':fp['recipes'],'feature_names':rp['feature_names'],'development_bias':rp['development_bias']['primary'],'calendar_design':ip['calendar_design'],'acquisition_manifest':ip['acquisition_manifest'],'acquisition_completion':ip['acquisition_completion'],'grib_identity':ip['grib_identity'],'feature_source':fp['feature_source'],'day_sources':day_sources,'source_sha256':{str(x.resolve()):sha256_file(x) for x in paths},'registered_utc':now()};p['signature']=identity_hash(p);return p

def check(p):
    require(identity_hash({k:v for k,v in p.items() if k!='signature'})==p['signature'],'Plan changed')
    for f,h in p['source_sha256'].items():require(sha256_file(Path(f))==h,'Source changed '+f)

def day_folder(p,day,key,names):
    root=PROJECT/p[key if key!='features' else 'feature_source']/'days'/day;require(sha256_file(root/'manifest.json')==p['day_sources'][day][key],'Day source changed');m=read(root/'manifest.json')
    for n in names:require(sha256_file(root/n)==m['output_sha256'][n],'Source file changed '+n)
    return root

def prepare(p,out,reader,case):
    day=case['date'];maskname=case['mask'];folder=out/'cases'/day;folder.mkdir(parents=True);start=time.monotonic();tr=day_folder(p,day,'target_source',['fragment_support.npz','targets.parquet','weather.parquet']);mr=day_folder(p,day,'mask_source',['masks.npz']);ir=day_folder(p,day,'innovation_source',['innovations.parquet']);fr=day_folder(p,day,'features',['features.parquet']);
    with np.load(PROJECT/p['calendar_design']/'spatial_masks.npz') as z:allowed=~z['primary_excluded'].ravel()
    with np.load(mr/'masks.npz') as z:mask=z['masks'][z['case_ids'].tolist().index(maskname)]
    with np.load(tr/'fragment_support.npz') as z:
        tokens=z['tokens'].tolist();details,patch,q=choose_patch(tokens,z['geometry'],z['observed_n5'],mask,allowed,SHAPE,p['patch_side']);i=details['token_index'];g=np.unpackbits(z['geometry'][i],count=allowed.size,bitorder='little').astype(bool);o1=np.unpackbits(z['observed'][i],count=allowed.size,bitorder='little').astype(bool);o5=np.unpackbits(z['observed_n5'][i],count=allowed.size,bitorder='little').astype(bool)
        # Independent explicit block counts for every candidate token, using integral images rather than reshape sums.
        best=None;side=p['patch_side'];ny,nx=SHAPE;flatmask=np.unpackbits(mask,count=allowed.size,bitorder='little').astype(bool)&allowed
        for j,token in enumerate(tokens):
            gg=np.unpackbits(z['geometry'][j],count=allowed.size,bitorder='little').astype(bool)&allowed;oo=np.unpackbits(z['observed_n5'][j],count=allowed.size,bitorder='little').astype(bool)&allowed
            def blocksum(v):
                u=np.pad(v.reshape(SHAPE).astype('i4'),((1,0),(1,0))).cumsum(0).cumsum(1);yy=np.arange(0,ny-side+1,side);xx=np.arange(0,nx-side+1,side);return u[yy[:,None]+side,xx[None,:]+side]-u[yy[:,None],xx[None,:]+side]-u[yy[:,None]+side,xx[None,:]]+u[yy[:,None],xx[None,:]]
            a,b=blocksum(gg&flatmask),blocksum(oo&~flatmask);score=np.minimum(a,b)
            for y,x in np.argwhere(score>0):
                key=(-int(score[y,x]),-int(a[y,x]),str(token),int(y),int(x));best=key if best is None or key<best else best
        require(best==(-details['score'],-details['masked_query_rows'],details['token'],details['row']//side,details['col']//side),'Independent patch selection differs')
    source=pd.read_parquet(tr/'targets.parquet',columns=['orbit_token','flat_grid_index','maiac_aod','observed_native_pixels','geometry_native_pixels']);inn=pd.read_parquet(ir/'innovations.parquet');np.testing.assert_array_equal(inn.source_row,np.arange(len(source)));np.testing.assert_array_equal(inn.innovation,source.maiac_aod.to_numpy('f8')-inn.cams_aod550.to_numpy('f8'));source['cams_aod550']=inn.cams_aod550.to_numpy()
    token=details['token'];native=source[source.orbit_token.eq(token)].set_index('flat_grid_index');v=native.reindex(q);f=pd.DataFrame(dict(flat_grid_index=q,lat=LAT[q//len(LON)],lon=LON[q%len(LON)],maiac_aod=v.maiac_aod.to_numpy(),orbit_token=token));f,prov=add_features(f,token,reader);f['date']=day;require(np.isfinite(f[p['feature_names']].to_numpy()).all(),'Cost predictors missing')
    w=pd.read_parquet(tr/'weather.parquet');audit=audit_features(f,{token:prov},reader,w,LAT,LON);old=pd.read_parquet(fr/'features.parquet',columns=['orbit_token','flat_grid_index']+p['feature_names']);common=f[['orbit_token','flat_grid_index']+p['feature_names']].merge(old,on=['orbit_token','flat_grid_index'],suffixes=('_new','_old'),validate='one_to_one')
    for col in p['feature_names']:np.testing.assert_array_equal(common[col+'_new'],common[col+'_old'])
    # Include all temporally admissible source fragments for timing support filter and reduction.
    selected=[tokens[j] for j in token_indices(tokens,token,30)];support=source[source.orbit_token.isin(selected)].reset_index(drop=True);require(allowed[support.flat_grid_index.to_numpy(int)].all(),'Reserved support rows')
    for n in [1,5]:
        ss=collapse_support(support_rows(support,selected,token,mask,allowed,30,n));require(not flatmask[ss.flat_grid_index.to_numpy(int)].any(),'Mask support leakage');details['support_cells_n'+str(n)]=len(ss)
    matrix=f[p['feature_names']].to_numpy('f4');np.save(folder/'X.npy',matrix);f.to_parquet(folder/'queries.parquet',index=False);support.to_parquet(folder/'support_source.parquet',index=False);np.save(folder/'mask.npy',mask);np.save(folder/'allowed.npy',allowed)
    patchv=native.reindex(patch);pd.DataFrame(dict(flat_grid_index=patch,geometry=g[patch]&allowed[patch],observed_n1=o1[patch]&allowed[patch],observed_n5=o5[patch]&allowed[patch],inside_mask=flatmask[patch],maiac_aod=patchv.maiac_aod.to_numpy())).to_parquet(folder/'patch_context.parquet',index=False);atomic_json(folder/'predictor_provenance.json',prov)
    details.update(date=day,mask=maskname,source_tokens=selected,query_rows=len(q),sampled_feature_overlap=len(common),raw_predictor_checks=audit['manual_raw_predictor_checks'],seconds=time.monotonic()-start)
    m=dict(signature=p['signature'],**details,output_sha256={x.name:sha256_file(x) for x in folder.iterdir()});atomic_json(folder/'manifest.json',m);return m

def main():
    a=argparse.ArgumentParser();a.add_argument('--config',type=Path,default=PROJECT/'config/controlled_cost_v1.json');a.add_argument('--out-dir',type=Path,required=True);args=a.parse_args();out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():p=read(out/'plan.json');check(p)
        else:require(not [x for x in out.iterdir() if x.name!='.lock'],'Nonempty output');p=make_plan(args.config);atomic_json(out/'plan.json',p)
        if (out/'completion_audit.json').exists():
            for n,h in read(out/'completion_audit.json')['output_sha256'].items():require(sha256_file(out/n)==h,'Output changed');
            for case in p['cases']:
                folder=out/'cases'/case['date'];m=read(folder/'manifest.json')
                for n,h in m['output_sha256'].items():require(sha256_file(folder/n)==h,'Case output changed')
            print('COMPLETE RESUME UNCHANGED',flush=True);return
        status=dict(state='running',cases_total=3,cases_completed=0,started_utc=now());atomic_json(out/'status.json',status)
        reader=SubdailyReader(load_sources(PROJECT/p['acquisition_manifest'],PROJECT/p['acquisition_completion']),PROJECT/'data/subdaily_predictors/header_index_v1',allowed_years={2017,2018,2019},cache_fields=64)
        try:
            records=[]
            for case in p['cases']:
                m=prepare(p,out,reader,case);records.append(m);status.update(cases_completed=len(records),updated_utc=now());atomic_json(out/'status.json',status);print('CASE',json.dumps({k:v for k,v in m.items() if k!='output_sha256'}),flush=True)
            check(p);s=dict(state='complete',signature=p['signature'],cases=3,query_rows=sum(x['query_rows'] for x in records),records=[{k:v for k,v in x.items() if k!='output_sha256'} for x in records],production_model_selected=False,calibration_or_final_values_opened=False,completed_utc=now());atomic_json(out/'summary.json',s);atomic_json(out/'completion_audit.json',dict(state='passed',signature=p['signature'],checks={k:True for k in ['independent_bitmap_patch_choice','same_geometry_query_n1_n5','aligned_predictors_and_raw_oracle','full_case_mask_removed','frozen_model_bundles','no_selection']},output_sha256={'summary.json':sha256_file(out/'summary.json'),**{'cases/'+c['date']+'/manifest.json':sha256_file(out/'cases'/c['date']/'manifest.json') for c in p['cases']}}));status.update(state='complete_and_audited',completed_utc=now());atomic_json(out/'status.json',status);print(json.dumps(s),flush=True)
        except Exception as e:status.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',status);raise
        finally:reader.close()
if __name__=='__main__':main()
