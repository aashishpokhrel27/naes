"""External object-specific presence calibration; no MCQ labels fit thresholds."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import presence_calibration_factorial as pcf
import contextual_step1_eval as b
from laion2b_mcq_hybrid import apply_hybrid
from contextual_step1_eval import rank_predict
ROOT=pcf.ISSUE/'outputs/object_specific_c'
MIN_PER_STATE=10


def binary_metrics(y,decision):
    y=np.asarray(y,dtype=bool);decision=np.asarray(decision,dtype=bool)
    false_absence=float(np.mean(~decision[y])) if y.any() else float('nan')
    false_presence=float(np.mean(decision[~y])) if (~y).any() else float('nan')
    return dict(n=len(y),accuracy=100*np.mean(y==decision),balanced_accuracy=100*(1-(false_absence+false_presence)/2),
                false_absence=100*false_absence,false_presence=100*false_presence)


def calibrate(backbone):
    src=pcf.ISSUE/('outputs/cc3m_presence_calibration' if backbone=='openai' else 'outputs/laion2b/cc3m_presence_calibration')
    out=ROOT/backbone;out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(src/'external_scores.csv');cal=d[d.split=='calibration'];ev=d[d.split=='evaluation'].copy()
    assert not set(cal.image_path)&set(ev.image_path)
    assert not set(cal.image_id)&set(ev.image_id)
    global_fit=json.loads((src/'calibrators.json').read_text())['global_clip'];c=global_fit['threshold']
    replay=pcf.fit_sigmoid(cal.global_clip.to_numpy(),cal.present.to_numpy())
    replay_c=replay['mean']-replay['sd']*replay['intercept']/replay['slope']
    assert abs(replay_c-c)<1e-5,(replay_c,c)
    boundaries={};fits={};coverage=[]
    for name in b.NAMES:
        group=cal[cal.object==name];n0=int((group.present==0).sum());n1=int((group.present==1).sum())
        co=c;reason='insufficient_calibration';fit=None
        if min(n0,n1)>=MIN_PER_STATE:
            try:
                fit=pcf.fit_sigmoid(group.global_clip.to_numpy(),group.present.to_numpy())
                if fit['slope']>0 and all(np.isfinite(v) for v in fit.values()):
                    value=fit['mean']-fit['sd']*fit['intercept']/fit['slope']
                    if np.isfinite(value):co=float(value);reason='object_specific'
                    else:reason='nonfinite_boundary'
                else:reason='invalid_or_nonpositive_slope'
            except (ValueError,RuntimeError) as exc:reason='fit_failure:'+type(exc).__name__
        boundaries[name]=co;fits[name]=dict(boundary=co,reason=reason,fit=fit,n_absent=n0,n_present=n1)
        coverage.append(dict(object=name,n_absent=n0,n_present=n1,boundary=co,delta_vs_global=co-c,reason=reason))
    pd.DataFrame(coverage).to_csv(out/'boundaries.csv',index=False)
    (out/'calibrators.json').write_text(json.dumps(dict(global_boundary=c,global_replay_boundary=replay_c,
        minimum_per_state=MIN_PER_STATE,objects=fits),indent=2))
    ev['object_boundary']=ev.object.map(boundaries)
    ev['supported']=ev.object.map(lambda o:fits[o]['reason']=='object_specific')
    metrics=[]
    for method,threshold in [('global',np.full(len(ev),c)),('object_specific',ev.object_boundary.to_numpy())]:
        decision=ev.global_clip.to_numpy()>=threshold
        ev[method+'_present']=decision
        masks={'all':np.ones(len(ev),bool),'seen':ev.seen_category.to_numpy(dtype=bool),
               'unseen':~ev.seen_category.to_numpy(dtype=bool),'supported':ev.supported.to_numpy(dtype=bool)}
        masks.update({'object:'+o:ev.object.to_numpy()==o for o in sorted(ev.object.unique())})
        for name,mask in masks.items():
            if mask.any():metrics.append(dict(method=method,group=name,**binary_metrics(ev.present.to_numpy()[mask],decision[mask])))
    pd.DataFrame(metrics).to_csv(out/'external_metrics.csv',index=False)
    ev.to_csv(out/'external_predictions.csv',index=False)
    external_summary=pd.DataFrame(metrics).query("group in ['all','seen','unseen','supported']")
    print(backbone,'supported objects',sum(v['reason']=='object_specific' for v in fits.values()),flush=True)
    print(external_summary.to_string(index=False),flush=True)
    return c,boundaries,fits,set(d.image_path),external_summary


def correct(views,kinds,neg,objects,global_c,object_c,method):
    out=views.copy()
    for q in range(len(views)):
        for j in range(kinds.shape[1]):
            denied=neg[q][j]
            if kinds[q,j]!='pure_negative' or not denied:continue
            if not all(np.isfinite(objects[q,k]) for k in denied):continue
            if method=='global':value=global_c+min(global_c-objects[q,k] for k in denied)
            elif method=='literal':value=min(object_c[b.NAMES[k]]+(object_c[b.NAMES[k]]-objects[q,k]) for k in denied)
            else:value=global_c+min(object_c[b.NAMES[k]]-objects[q,k] for k in denied)
            out[q,:,j]=value
    return out


def legacy_hybrid(d,backbone,tag,ds):
    native,e=d['native'],d['denied_evidence'];gt=d['gt'];eligible=np.isfinite(e)
    records=pd.read_csv(pcf.ISSUE/f'outputs/mcq_full_stack/{backbone}_{tag}/folds.csv')
    records=records[(records.dataset==ds)&(records.ecpr=='standalone')&(records.order=='post')]
    assert len(records)==5
    out=np.full(native.shape,np.nan,dtype=np.float64);seen=np.zeros(len(native),int)
    for row in records.itertuples():
        ids=json.loads((b.ROOT/f'coco_detector_correction/{ds}_mcq_kfold_5/fold{row.fold}.json').read_text())['val_row_idx']
        val=np.zeros(len(native),bool);val[ids]=True;train=~val
        values=native[np.broadcast_to((train[:,None]&eligible)[:,None,:],native.shape)]
        out[val]=apply_hybrid(native,e,row.lam,float(values.mean()),max(float(values.std()),1e-6),d['boundary'])[val]
        seen[val]+=1
    assert np.isfinite(out).all() and np.all(seen==1)
    return out


def interval(delta,images):
    _,inv=np.unique(images,return_inverse=True);sums=np.bincount(inv,weights=delta);counts=np.bincount(inv)
    rng=np.random.default_rng(20261026);values=[]
    for _ in range(2000):
        pick=rng.integers(0,len(counts),len(counts));values.append(100*sums[pick].sum()/counts[pick].sum())
    return np.percentile(values,[2.5,97.5])


def main():
    torch.set_num_threads(4)
    ROOT.mkdir(parents=True,exist_ok=True)
    results=[];coverage=[];intervals=[]
    for backbone in ['openai','laion']:
        c,object_c,fits,external_paths,external_summary=calibrate(backbone)
        for tag in ['scratch','berttiny']:
            out=ROOT/f'{backbone}_{tag}';out.mkdir(parents=True,exist_ok=True)
            for ds in ['coco','voc']:
                cache=pcf.ISSUE/f'outputs/poolfree_research/{backbone}_{tag}/inputs/{ds}_inputs.pt'
                d=torch.load(cache,map_location='cpu',weights_only=False)
                native,kinds,neg,objects,gt,types=(d[k] for k in ['native','kinds','neg','objects','gt','types'])
                assert abs(d['boundary']-c)<1e-12
                assert not external_paths & set(d['image_paths'])
                n=len(gt);assert n=={'coco':5914,'voc':5031}[ds]
                bare_total=resolved=any_supported=all_supported=0
                for q in range(n):
                    for j in range(kinds.shape[1]):
                        if kinds[q,j]!='pure_negative':continue
                        bare_total+=1;denied=neg[q][j]
                        if not denied:continue
                        resolved+=1
                        supported=[fits[b.NAMES[k]]['reason']=='object_specific' for k in denied]
                        any_supported+=int(any(supported));all_supported+=int(all(supported))
                coverage.append(dict(backbone=backbone,checkpoint=tag,dataset=ds,bare_candidates=bare_total,
                    resolved=resolved,any_supported_object=any_supported,all_supported_objects=all_supported))
                predictions={};score_arrays={}
                for control,views in [('no_hybrid_correction',native),('legacy_fixed_hybrid',legacy_hybrid(d,backbone,tag,ds))]:
                    base=None
                    for method in ['global','literal','shared_anchor']:
                        final=correct(views,kinds,neg,objects,c,object_c,method)
                        mask=kinds!='pure_negative'
                        np.testing.assert_array_equal(final.transpose(0,2,1)[mask],views.transpose(0,2,1)[mask])
                        # When every object uses c_global, both object formulas reduce to the baseline.
                        uniform={o:c for o in b.NAMES}
                        if method!='global':
                            np.testing.assert_array_equal(correct(views,kinds,neg,objects,c,uniform,method),
                                                          correct(views,kinds,neg,objects,c,uniform,'global'))
                        pred=rank_predict(final);key=control+'_'+method;predictions[key]=pred;score_arrays[key]=final
                        if method=='global':base=pred
                        if control=='legacy_fixed_hybrid' and method=='global':
                            old=pd.read_csv(pcf.ISSUE/f'outputs/mcq_full_stack/{backbone}_{tag}/{ds}_standalone_correction_post_predictions.csv')
                            np.testing.assert_array_equal(pred,old.prediction.to_numpy())
                        rec=dict(backbone=backbone,checkpoint=tag,dataset=ds,control=control,method=method,
                                 overall=100*np.mean(pred==gt),rescues=int(((pred==gt)&(base!=gt)).sum()),
                                 harms=int(((pred!=gt)&(base==gt)).sum()))
                        for t in ['positive','negative','hybrid']:
                            m=types==t;rec[t]=100*np.mean(pred[m]==gt[m])
                            rec[t+'_rescues']=int((m&(pred==gt)&(base!=gt)).sum())
                            rec[t+'_harms']=int((m&(pred!=gt)&(base==gt)).sum())
                        results.append(rec);print(rec,flush=True)
                        if method!='global':
                            for t in ['all','positive']:
                                m=np.ones(n,bool) if t=='all' else types==t
                                delta=(pred[m]==gt[m]).astype(float)-(base[m]==gt[m]).astype(float)
                                lo,hi=interval(delta,np.asarray(d['image_paths'])[m])
                                intervals.append(dict(backbone=backbone,checkpoint=tag,dataset=ds,control=control,
                                    method=method,template=t,delta_pp=100*delta.mean(),ci_low=lo,ci_high=hi))
                pd.DataFrame(dict(question_index=np.arange(n),image_path=d['image_paths'],gt=gt,template=types,**predictions)).to_csv(out/f'{ds}_predictions.csv',index=False)
                np.savez_compressed(out/f'{ds}_scores.npz',gt=gt,kinds=kinds,**score_arrays)
    pd.DataFrame(results).to_csv(ROOT/'mcq_results.csv',index=False)
    pd.DataFrame(coverage).to_csv(ROOT/'mcq_coverage.csv',index=False)
    pd.DataFrame(intervals).to_csv(ROOT/'paired_intervals.csv',index=False)
    (ROOT/'COMPLETE').write_text('External-only calibration and all MCQ controls evaluated; baseline replay/invariance checks passed.\n')
    (ROOT/'PROTOCOL.json').write_text(json.dumps(dict(min_per_state=MIN_PER_STATE,seed=20261026,
        fitting='CC3M calibration split only; same sigmoid recipe as global boundary',candidate_pool=False,
        new_correctness_predictor=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        labels='OWL-ViT pseudo presence/absence, not human-verified absence',legacy_hybrid='replayed existing folds; no new tuning'),indent=2))


if __name__=='__main__':main()
