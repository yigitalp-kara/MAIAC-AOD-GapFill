#!/usr/bin/env python3
"""Apply the already registered numeric model-choice rule after all exact timings pass.
Writes immutable, tuning-only decision/bundle manifest; no calibration or final data access."""
import argparse,json,sys,hashlib,time,os
from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from src.revision.build_daily_features import identity_hash,atomic_json,sha256_file
from src.revision.tuning_masks import now
R=P/'results/rebuild_2026_12_08'
D=R/'finalist_direct_cost_v1';E=R/'model_selection_evidence_v1';C=R/'controlled_cost_v1'
def read(f):return json.loads(Path(f).read_text())
def req(v,m):
    if not v:raise ValueError(m)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wait',action='store_true');ap.add_argument('--out-dir',type=Path,required=True);args=ap.parse_args();out=args.out_dir.resolve();out.mkdir(exist_ok=True,parents=True)
    status=dict(state='waiting_for_direct_cost',production_model_selected=False,calibration_or_final_values_opened=False,updated_utc=now());atomic_json(out/'status.json',status)
    try:
        while True:
            s=read(D/'status.json') if (D/'status.json').exists() else {'state':'not_started'}
            if s['state']=='complete_and_audited':break
            req(s['state']!='failed','Finalist direct-cost upstream failed: '+str(s.get('error')))
            req(args.wait,'Direct cost incomplete');time.sleep(20)
        est=read(E/'summary.json');dt=read(D/'summary.json');plan=read(D/'plan.json')
        req(identity_hash({k:v for k,v in plan.items() if k!='signature'})==plan['signature']==dt['signature'],'Direct plan mismatched')
        req(sha256_file(D/'direct_cost_ranking.parquet')==dt['output_sha256'],'Direct ranking changed')
        req(sha256_file(E/'candidate_evidence.parquet')==est['output_sha256']==plan['selection_evidence_sha256'],'Candidate evidence changed')
        req(read(R/'physical_event_evaluation_v1/independent_verification.json')['state']=='passed','Event and map verification incomplete')
        req(read(C/'independent_verification.json')['state']=='passed','Initial cost verification incomplete')
        evidence=pd.read_parquet(E/'candidate_evidence.parquet');f=evidence[evidence.minimum_native_eval==1].copy()
        req(len(f)==920 and f.candidate_id.nunique()==920,'Invalid primary candidate set')
        # Independent reapplication of all numeric eligibility conditions, not previously computed flags.
        passinc=[]
        for r in f.itertuples():
            q=json.loads(r.increment_checks)
            good=all(x['upper']<0 and x['gain']>=.005 and x['relative']>=.01 for x in q)
            passinc.append(good)
        np.testing.assert_array_equal(passinc,f.complexity_increment_passed)
        np.testing.assert_array_equal(f.low_aod_upper95_vs_cams<=.005,f.low_aod_guard_passed)
        eligible=np.array(passinc)&(f.low_aod_upper95_vs_cams.to_numpy()<=.005)
        np.testing.assert_array_equal(eligible,f.numeric_eligibility)
        best=f.loc[eligible,'masked_rmse'].min();near=eligible&(f.masked_rmse<=best+.005+1e-12)
        np.testing.assert_array_equal(near,f.within_0p005_of_best_eligible)
        expected=set(f.loc[near,'candidate_id'])
        req(expected==set(t['candidate_id'] for t in plan['tasks']) and len(expected)==dt['candidate_count'],'Not every close eligible candidate was measured')
        # Independent direct timing/parity check: compare all full prediction byte hashes to initial shared
        # component-timed recipe output on the original cases, and recompute median/mean cost.
        orig=pd.read_parquet(C/'measured_components.parquet')
        orig=orig[(orig.kind=='blend')&(orig.minimum_native==1)].set_index(['method','date'])
        direct=[]
        manifests={}
        for t in plan['tasks']:
            d=D/'tasks'/t['id'];m=read(d/'manifest.json')
            req(m['signature']==plan['signature'] and m['task']==t['id'],'Wrong direct task')
            for k,h in m['output_sha256'].items(): req(sha256_file(d/k)==h,'Direct task changed')
            manifests[t['id']]=sha256_file(d/'manifest.json')
            rows=read(d/'timings.json')['rows'];req({r['date'] for r in rows}=={x['date'] for x in plan['cases']},'Missing case')
            wall=[];rss=[]
            for r in rows:
                req(r['method']==t['candidate_id'] and r['oracle_values']==r['query_rows'] and len(r['wall_seconds'])==3,'Direct prediction failed')
                np.testing.assert_allclose(np.median(r['wall_seconds']),r['median_wall_seconds'],atol=0,rtol=0)
                z=np.load(d/(r['date']+'.npy'),allow_pickle=False)
                req(hashlib.sha256(z.tobytes()).hexdigest()==orig.loc[(t['candidate_id'],r['date'])].prediction_sha256,'Direct and pre-existing shared prediction bytes differ')
                wall.append(r['median_wall_seconds']);rss.append(r['process_peak_rss_bytes'])
            direct.append(dict(candidate_id=t['candidate_id'],direct_mean_case_seconds=float(np.mean(wall)),direct_max_case_peak_rss_bytes=int(max(rss))))
        d=pd.DataFrame(direct)
        q=pd.read_parquet(D/'direct_cost_ranking.parquet').set_index('candidate_id').loc[d.candidate_id]
        np.testing.assert_allclose(d.direct_mean_case_seconds,q.mean_case_seconds,rtol=1e-14,atol=1e-14)
        np.testing.assert_array_equal(d.direct_max_case_peak_rss_bytes,q.max_case_peak_rss_bytes)
        table=f.loc[near].merge(d,on='candidate_id',validate='one_to_one')
        table=table.sort_values(['direct_mean_case_seconds','direct_max_case_peak_rss_bytes','component_count','candidate_id']).reset_index(drop=True)
        winner=table.iloc[0]
        # Apply exact recorded tie-break rule; do not give event/AERONET pooled rank covert decision weight.
        cp=read(C/'plan.json');recipe=next(r for r in cp['recipes'] if 'fusion::'+r['recipe']==winner.candidate_id)
        req(recipe['branch']=='fusion' and recipe['gate'] is None,'Unqualified extra component')
        model_id=cp['model_lookup'][recipe['base']];model=next(m for m in cp['models'] if m['result_id']==model_id)
        bundle=P/model['source_root']/'models'/model['source_model_id']/'bundle.joblib'
        req(sha256_file(bundle)==model['bundle_sha256'],'Selected forest bundle changed')
        # All score/guard sources are tuning only. Preserve exact selected recipe, not a refit or final winner claim.
        decision=dict(state='frozen_tuning_choice',candidate_id=winner.candidate_id,selected_recipe=recipe,forest_identity=model,
            bundle_relative_path=str(bundle.relative_to(P)),bundle_sha256=model['bundle_sha256'],minimum_native=1,
            prediction_policy='Signed statistical predictions; preserve all QA-valid native n1 observed fragments. No clipping. Geometry-absent cells are flagged unavailable; no fabricated overpass timestamp. Separate geometry-absent fallback requires a separately validated policy before full archive release.',
            daily_policy='All geometry-present fragments must have finite values; geometry-native-count weighted mean. No renormalization over failed predictions. No 24-hour mean claim.',
            support_policy='Same-day/platform, +/-30 min, own-time CAMS, registered support filters and frozen kernel/density/taper settings.',
            masked_rmse=float(winner.masked_rmse),lowest_eligible_masked_rmse=float(best),eligible_primary_count=int(eligible.sum()),close_primary_count=len(table),
            aeronet_actual_gap_rmse=float(winner.aeronet_actual_gap_rmse),aeronet_low_aod_rmse=float(winner.aeronet_low_aod_rmse),
            low_aod_upper95_vs_cams=float(winner.low_aod_upper95_vs_cams),daily_any_gap_rmse=float(winner.daily_any_gap_rmse),direct_mean_case_seconds=float(winner.direct_mean_case_seconds),direct_peak_rss_bytes=int(winner.direct_max_case_peak_rss_bytes),
            decision_rule='Registered transferred-mask four-context risk, complexity and low-AOD guard, within 0.005 of minimum eligible risk, then smallest measured mean direct inference cost, peak RSS, component count and lexical id. Timing measures isolated fixed cases, not full archive throughput; small timing differences may be noise.',
            limitations='Tuning choice only; not a claim of overall AERONET superiority; no calibration/final test scientific values opened; no event or spatial texture claim from sparse data, no refit, no reviewer closure. Retain separate task rankings.',
            sources_sha256={str(x.relative_to(P)):sha256_file(x) for x in [E/'candidate_evidence.parquet',E/'summary.json',D/'plan.json',D/'direct_cost_ranking.parquet',D/'summary.json',C/'independent_verification.json',R/'physical_event_evaluation_v1/independent_verification.json',R/'event_map_cases_v1/summary.json',P/'config/expanded_tuning_protocol_v1.json']},
            all_finalist_direct_manifest_hashes=manifests,production_model_selected=True,calibration_or_final_values_opened=False,scientific_closure=False)
        decision['signature']=identity_hash(decision)
        if (out/'frozen_model.json').exists():
            req(read(out/'frozen_model.json')==decision,'Prior freeze differs; never overwrite')
        else:
            table.to_parquet(out/'direct_finalist_decision_table.parquet',index=False)
            atomic_json(out/'frozen_model.json',decision)
        status.update(state='frozen_tuning_choice',production_model_selected=True,candidate_id=winner.candidate_id,updated_utc=now(),direct_finalist_prediction_byte_parity_checks=len(table)*3)
        atomic_json(out/'status.json',status)
        print(json.dumps({k:decision[k] for k in ['candidate_id','masked_rmse','lowest_eligible_masked_rmse','aeronet_actual_gap_rmse','aeronet_low_aod_rmse','direct_mean_case_seconds','close_primary_count','signature']}),flush=True)
    except Exception as e:
        status.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',status);raise
if __name__=='__main__':main()
