"""Candidate-independent fixed80 image context, external-only recalibration."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import contextual_step1_eval as b
from borrowed_stable_localized import score_average

ISSUE=Path(__file__).resolve().parents[1];BORROWED=ISSUE/'outputs/borrowed_options'
PREV=ISSUE/'outputs/research_next';OLD=BORROWED/'stable_localized'
OUT=BORROWED/'fixed_image_reference';SEEDS=[20261026,20261027,20261028]
METHODS=['raw_replay','centered80','standardized80']


def normalize(raw):
    raw=np.asarray(raw,dtype=np.float64);assert raw.shape[1]==80 and np.isfinite(raw).all()
    mean=raw.mean(1,keepdims=True);spread=raw.std(1,keepdims=True)
    centered=raw-mean;std=centered/np.maximum(spread,1e-6)
    return dict(raw_replay=raw,centered80=centered,standardized80=std),mean[:,0],spread[:,0]


def fit_sigmoid(x,y):
    x=torch.tensor(x,dtype=torch.float64);y=torch.tensor(y,dtype=torch.float64)
    mean=float(x.mean());sd=max(float(x.std()),1e-6);z=(x-mean)/sd
    slope=torch.tensor(1.,dtype=torch.float64,requires_grad=True);intercept=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([slope,intercept],max_iter=100,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad();loss=F.binary_cross_entropy_with_logits(slope*z+intercept,y)+1e-4*slope.square();loss.backward();return loss
    opt.step(closure)
    fit=dict(mean=mean,sd=sd,slope=float(slope.detach()),intercept=float(intercept.detach()))
    assert fit['slope']>0 and all(np.isfinite(v) for v in fit.values())
    fit['threshold']=mean-sd*fit['intercept']/fit['slope'];return fit


def binary_metrics(x,y,fit):
    x=np.asarray(x);y=np.asarray(y,bool);logit=(x-fit['threshold'])*fit['slope']/fit['sd']
    p=1/(1+np.exp(-np.clip(logit,-50,50)));pred=p>=.5
    ranks=pd.Series(x).rank(method='average').to_numpy();n1=y.sum();n0=(~y).sum()
    return dict(n=len(y),auc=float((ranks[y].sum()-n1*(n1+1)/2)/(n1*n0)),
        accuracy=100*np.mean(pred==y),brier=float(np.mean((p-y)**2)),
        false_presence=100*np.mean(pred[~y]),false_absence=100*np.mean(~pred[y]))


def calibrate(bb):
    dest=OUT/bb;dest.mkdir(exist_ok=True)
    features=torch.load(PREV/bb/'external_features.pt',weights_only=False,map_location='cpu')
    concepts=torch.load(PREV/bb/'concepts.pt',weights_only=False,map_location='cpu')['concepts'].float().numpy()
    assert concepts.shape[0]==len(b.NAMES)==80
    frame=pd.read_csv(PREV/bb/'external_evidence.csv');lookup={str(Path(p).resolve()):i for i,p in enumerate(features['paths'])}
    ii=np.array([lookup[str(Path(p).resolve())] for p in frame.image_path]);oo=np.array([b.NAMEIDX[name] for name in frame.object])
    cal=frame.split.to_numpy()=='calibration';ev=frame.split.to_numpy()=='evaluation';assert np.all(cal|ev)
    assert not set(frame.loc[cal,'image_id'])&set(frame.loc[ev,'image_id'])
    assert not set(frame.loc[cal,'image_path'])&set(frame.loc[ev,'image_path'])
    raw=[]
    for start in range(0,len(features['paths']),128):
        sims=features['crops'][start:start+128].float().numpy()@concepts.T
        raw.append((sims-np.median(sims,axis=-1,keepdims=True)).max(1))
    raw=np.concatenate(raw);delta=float(np.max(np.abs(raw[ii,oo]-frame.crop_centered.to_numpy())))
    assert delta<2e-6,delta
    values,mean,spread=normalize(raw)
    fits={'raw_replay':json.loads((PREV/bb/'calibrators.json').read_text())['crop_centered']}
    rows=[];labels=frame.present.to_numpy();saved=frame.copy()
    for method in METHODS:
        x=values[method][ii,oo]
        if method!='raw_replay':fits[method]=fit_sigmoid(x[cal],labels[cal])
        saved[method]=x
        for group,mask in [('all',ev),('seen',ev&frame.seen_category.to_numpy(bool)),('unseen',ev&~frame.seen_category.to_numpy(bool))]:
            rows.append(dict(backbone=bb,method=method,group=group,**binary_metrics(x[mask],labels[mask],fits[method])))
    saved.to_csv(dest/'external_predictions.csv',index=False);pd.DataFrame(rows).to_csv(dest/'external_metrics.csv',index=False)
    (dest/'calibrators.json').write_text(json.dumps(fits,indent=2))
    (dest/'CALIBRATION_VALIDATION.json').write_text(json.dumps(dict(raw_replay_max_error=delta,
        calibration_rows=int(cal.sum()),evaluation_rows=int(ev.sum()),image_disjoint=True,
        vocabulary=b.NAMES,minimum_spread=float(spread.min()),spread_floor=1e-6,
        floored_images=int(np.sum(spread<1e-6)),feature_fingerprint=features['fingerprint']),indent=2))
    np.savez_compressed(dest/'external_fixed_bank.npz',raw=raw,mean=mean,spread=spread)
    print('EXTERNAL CALIBRATION COMPLETE',bb,flush=True)
    return fits,set(str(Path(p).resolve()) for p in frame.image_path)


def replace_bare(base,kinds,neg,evidence,fit,ref,raw_replay=False):
    out=base.astype(np.float64).copy();eligible=np.zeros(kinds.shape,bool)
    for q in range(len(base)):
        for j in range(kinds.shape[1]):
            nn=neg[q][j]
            if kinds[q,j]=='pure_negative' and nn and np.isfinite(evidence[q,list(nn)]).all():
                eligible[q,j]=True
                if not raw_replay:
                    logit=(evidence[q,list(nn)].max()-fit['threshold'])*fit['slope']/fit['sd']
                    out[q,:,j]=ref['threshold']-logit*ref['sd']/ref['slope']
    assert np.isfinite(out).all();mask=np.broadcast_to(~eligible[:,None,:],out.shape)
    np.testing.assert_array_equal(out[mask],base[mask]);return out,eligible


def paired_intervals(deltas,images):
    _,inv=np.unique(images,return_inverse=True);counts=np.bincount(inv)
    sums=np.column_stack([np.bincount(inv,weights=delta) for delta in deltas]);rng=np.random.default_rng(20261026)
    weights=np.zeros((2000,len(counts)),np.float64)
    for r in range(2000):weights[r]=np.bincount(rng.integers(0,len(counts),len(counts)),minlength=len(counts))
    weights=torch.from_numpy(weights)
    boot=100*(weights@torch.from_numpy(sums))/(weights@torch.from_numpy(counts.astype(np.float64)))[:,None]
    return np.percentile(boot.numpy(),[2.5,97.5],axis=0)


def main():
    torch.set_num_threads(4);OUT.mkdir(exist_ok=True)
    parent=json.loads((BORROWED/'RUN_MANIFEST.json').read_text());hashes={}
    for p in BORROWED.glob('*_questions.csv'):
        h=hashlib.sha256(p.read_bytes()).hexdigest();assert h==parent['csv_sha256'][p.name];hashes[p.name]=h
    external={bb:calibrate(bb) for bb in ['laion','openai']}
    (OUT/'EXTERNAL_COMPLETE').write_text('Both backbones externally calibrated before loading MCQ scores/answers.\n')
    records=[];summaries=[];comparisons=[];audits=[];coverage=[]
    for bb in ['laion','openai']:
        fits,external_paths=external[bb];dest=OUT/bb
        ref=json.loads((PREV/bb/'grounded_reference/calibrators.json').read_text())['crops']
        for ds in ['coco','voc']:
            d=torch.load(ISSUE/f'outputs/poolfree_research/{bb}_scratch/inputs/{ds}_inputs.pt',weights_only=False,map_location='cpu')
            assert not external_paths&{str(Path(p).resolve()) for p in d['image_paths']}
            lookup={p:i for i,p in enumerate(sorted(set(d['image_paths'])))};qi=np.array([lookup[p] for p in d['image_paths']])
            raw=np.load(PREV/bb/f'{ds}_evidence.npz')['crop_centered'];banks,mean,spread=normalize(raw)
            np.savez_compressed(dest/f'{ds}_fixed_bank.npz',mean=mean,spread=spread,standardized80=banks['standardized80'],centered80=banks['centered80'])
            flatneg=[n for row in d['neg'] for n in row];results={};baseline={}
            for seed in SEEDS:
                z=np.load(BORROWED/bb/f'scratch_{ds}_seed{seed}_scores.npz');ids=z['qids'];gt=z['gt'];kinds=z['kinds']
                old=np.load(OLD/bb/f'scratch_{ds}_seed{seed}_scores.npz');oldcc=np.load(OLD/bb/f'scratch_{ds}_seed{seed}_correctness.npz')
                np.testing.assert_array_equal(old['qids'],ids);np.testing.assert_array_equal(old['gt'],gt)
                base=old['stable_local_penalty_K8'];neg=[d['neg'][q]+[flatneg[i] for i in src] for q,src in zip(ids,z['source'])]
                saved={};savedcc={};results[seed]={};baseline[seed]={};types=np.asarray(d['types'])[ids];images=np.asarray(d['image_paths'])[ids]
                for method in METHODS:
                    values,eligible=replace_bare(base,kinds,neg,banks[method][qi[ids]],fits[method],ref,method=='raw_replay')
                    unchanged=np.broadcast_to((kinds!='pure_negative')[:,None,:],values.shape)
                    np.testing.assert_array_equal(values[unchanged],base[unchanged])
                    saved[method]=values
                    for k in [4,6,8]:
                        rerun,_=replace_bare(base[:,:,:k],kinds[:,:k],[n[:k] for n in neg],banks[method][qi[ids]],fits[method],ref,method=='raw_replay')
                        np.testing.assert_array_equal(rerun,values[:,:,:k]);np.testing.assert_array_equal(rerun.mean(1),values.mean(1)[:,:k])
                        avg=score_average(rerun,gt);fused=rerun.mean(1)
                        # Independent rank-of-gold check with expected ties.
                        target=fused[np.arange(len(gt)),gt];greater=(fused>target[:,None]).any(1);ties=(fused==target[:,None]).sum(1)
                        np.testing.assert_array_equal(avg,np.where(greater,0.,1./ties))
                        if method=='raw_replay':
                            np.testing.assert_array_equal(rerun,old['stable_local_penalty_K'+str(k)])
                            np.testing.assert_array_equal(avg,oldcc['stable_local_penalty_score_K'+str(k)])
                        results[seed][method+'_K'+str(k)]=avg;savedcc[method+'_K'+str(k)]=avg
                        row=dict(backbone=bb,dataset=ds,seed=seed,method=method,k=k,n=len(gt),accuracy=100*avg.mean())
                        for family in ['positive','negative','hybrid']:row[family]=100*avg[types==family].mean()
                        records.append(row)
                        audits.append(dict(backbone=bb,dataset=ds,seed=seed,method=method,k=k,stable_scores_exact=True,
                            hybrid_positive_exact=True,independent_accuracy_exact=True,raw_replay=method=='raw_replay'))
                        coverage.append(dict(backbone=bb,dataset=ds,seed=seed,method=method,k=k,
                            pure_negative=int(np.sum(kinds[:,:k]=='pure_negative')),resolved=int(eligible[:,:k].sum()),
                            fallback=int(np.sum((kinds[:,:k]=='pure_negative')&~eligible[:,:k]))))
                    assert np.all(results[seed][method+'_K8']<=results[seed][method+'_K6'])
                    assert np.all(results[seed][method+'_K6']<=results[seed][method+'_K4'])
                for k in [4,6,8]:
                    baseline[seed]['pool_K'+str(k)]=oldcc['pool_local_penalty_score_K'+str(k)]
                    baseline[seed]['stable_K'+str(k)]=oldcc['stable_local_penalty_score_K'+str(k)]
                np.savez_compressed(dest/f'scratch_{ds}_seed{seed}_scores.npz',gt=gt,qids=ids,**saved)
                np.savez_compressed(dest/f'scratch_{ds}_seed{seed}_correctness.npz',**savedcc)
                print('SCORED',bb,ds,seed,flush=True)
            deltas=[];rows=[]
            for method in METHODS:
                four=np.mean([results[s][method+'_K4'] for s in SEEDS],axis=0)
                for k in [4,6,8]:
                    stack=np.array([results[s][method+'_K'+str(k)] for s in SEEDS]);avg=stack.mean(0)
                    sr=dict(backbone=bb,dataset=ds,method=method,k=k,n=len(avg),accuracy=100*avg.mean(),
                        seed_min=100*stack.mean(1).min(),seed_max=100*stack.mean(1).max(),drop_vs4=100*(avg-four).mean())
                    for family in ['positive','negative','hybrid']:sr[family]=100*avg[types==family].mean()
                    summaries.append(sr)
                    for name,reference in [('K4',four)]+[(m,np.mean([baseline[s][m+'_K'+str(k)] for s in SEEDS],axis=0)) for m in ['stable','pool']]:
                        delta=avg-reference;deltas.append(delta)
                        rows.append(dict(backbone=bb,dataset=ds,method=method,k=k,reference=name,
                            accuracy=100*avg.mean(),reference_accuracy=100*reference.mean(),delta=100*delta.mean()))
            ci=paired_intervals(deltas,images)
            for j,row in enumerate(rows):row.update(ci_low=ci[0,j],ci_high=ci[1,j]);comparisons.append(row)
            pd.DataFrame(records).to_csv(OUT/'results_by_seed.csv',index=False)
            pd.DataFrame(summaries).to_csv(OUT/'summary.csv',index=False)
            pd.DataFrame(comparisons).to_csv(OUT/'paired_comparisons.csv',index=False)
            pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
            (OUT/'VALIDATION.json').write_text(json.dumps(audits,indent=2));print('GROUP COMPLETE',bb,ds,flush=True)
    manuscript=ISSUE.parents[1]/'Training-free Negation Awareness/paper_6.tex';digest=hashlib.sha256(manuscript.read_bytes()).hexdigest()
    assert digest=='9ad40f29700282e1bde42fed26c496425b9b42c760f1c56fc4435161c5b220ce'
    (OUT/'RUN_MANIFEST.json').write_text(json.dumps(dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_hashes=hashes,manuscript_sha256=digest,encoder_training=False,external_calibration_refit=True,target_fitting=False),indent=2))
    (OUT/'EVAL_COMPLETE').write_text('Primary standardized80 and all predeclared controls complete; no target fitting or manuscript edit.\n')
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
