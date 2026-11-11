"""Predeclared stable normalization/local-evidence factorial; CPU cached features."""
import hashlib,itertools,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from order_neutral_eval import predict
from borrowed_options_pool_validate import independent_correctness

ISSUE=Path(__file__).resolve().parents[1]
BORROWED=ISSUE/'outputs/borrowed_options'
PREV=ISSUE/'outputs/research_next'
OUT=BORROWED/'stable_localized'
SEEDS=[20261026,20261027,20261028]


def rank_average(x,gt):
    k=x.shape[-1];out=np.zeros(len(gt));n=0
    if k<8:perms=itertools.permutations(range(k))
    else:
        rng=np.random.default_rng(20261026+k);perms=[]
        for _ in range(64):
            p=rng.permutation(k);perms.extend(np.roll(p,s) for s in range(k))
    for p in perms:
        p=np.asarray(p);out+=p[predict(x[:,:,p])]==gt;n+=1
    return out/n


def score_average(x,gt):
    fused=x.mean(1);best=fused==fused.max(1,keepdims=True)
    return best[np.arange(len(gt)),gt]/best.sum(1)


def mapped(raw,fit,ref):
    ratio=ref['sd']*fit['slope']/(ref['slope']*fit['sd'])
    return ref['threshold']+ratio*(raw-fit['threshold'])


def correct(base,kinds,neg,evidence,ref,direction):
    out=base.astype(np.float64).copy();eligible=np.zeros(kinds.shape,bool);denied=np.full(kinds.shape,np.nan)
    for q in range(len(base)):
        for j in range(kinds.shape[1]):
            nn=neg[q][j]
            if kinds[q,j]=='hybrid' and nn and np.isfinite(evidence[q,list(nn)]).all():
                eligible[q,j]=True;denied[q,j]=evidence[q,list(nn)].max()
    shift=np.where(eligible,ref['threshold']-denied,0.)
    if direction=='penalty':shift=np.minimum(shift,0.)
    gate=1/(1+np.exp(-np.clip((base-ref['threshold'])*ref['slope']/ref['sd'],-50,50)))
    out+=shift[:,None,:]*gate
    mask=np.broadcast_to(~eligible[:,None,:],base.shape)
    np.testing.assert_array_equal(out[mask],base[mask])
    if direction=='penalty':assert np.all(out<=base)
    assert np.isfinite(out).all()
    return out,eligible,denied


def interval(delta,paths):
    _,inv=np.unique(paths,return_inverse=True);sums=np.bincount(inv,weights=delta);counts=np.bincount(inv)
    rng=np.random.default_rng(20261026);pick=rng.integers(0,len(counts),(2000,len(counts)))
    values=100*sums[pick].sum(1)/counts[pick].sum(1)
    return np.percentile(values,[2.5,97.5])


def main():
    torch.set_num_threads(4);OUT.mkdir(exist_ok=True)
    records=[];checks=[];coverage=[];summaries=[];comparisons=[]
    manifest=json.loads((BORROWED/'RUN_MANIFEST.json').read_text());hashes={}
    for p in BORROWED.glob('*_questions.csv'):
        digest=hashlib.sha256(p.read_bytes()).hexdigest();assert digest==manifest['csv_sha256'][p.name];hashes[p.name]=digest
    for bb in ['laion','openai']:
        dest=OUT/bb;dest.mkdir(exist_ok=True)
        f=json.loads((PREV/bb/'calibrators.json').read_text())
        ref=json.loads((PREV/bb/'grounded_reference/calibrators.json').read_text())['crops']
        (dest/'calibration.json').write_text(json.dumps(dict(source=f,reference=ref,new_fitting=False),indent=2))
        for ds in ['coco','voc']:
            d=torch.load(ISSUE/f'outputs/poolfree_research/{bb}_scratch/inputs/{ds}_inputs.pt',map_location='cpu',weights_only=False)
            bank=np.load(PREV/bb/f'{ds}_evidence.npz');lookup={p:i for i,p in enumerate(sorted(set(d['image_paths'])))}
            qi=np.array([lookup[p] for p in d['image_paths']]);flatneg=[n for row in d['neg'] for n in row]
            results={};images=None
            for seed in SEEDS:
                z=np.load(BORROWED/bb/f'scratch_{ds}_seed{seed}_scores.npz');ids=z['qids'];gt=z['gt'];kinds=z['kinds']
                pool=np.load(BORROWED/'candidate_pool'/bb/f'scratch_{ds}_seed{seed}_scores.npz')
                np.testing.assert_array_equal(pool['qids'],ids)
                neg=[d['neg'][q]+[flatneg[i] for i in src] for q,src in zip(ids,z['source'])]
                evidence={name:mapped(bank[key][qi[ids]],f[key],ref) for name,key in [('global','global_flip'),('local','crop_centered')]}
                images=np.asarray(d['image_paths'])[ids];types=np.asarray(d['types'])[ids]
                saved={};savedcc={};results[seed]={}
                for base_name in ['stable','pool']:
                    prefix={}
                    for k in [4,6,8]:
                        base=z['grounded_localized'][:,:,:k] if base_name=='stable' else pool['localized_pool_K'+str(k)]
                        methods={'none':(base.astype(np.float64),None,None)}
                        for source in ['global','local']:
                            for direction in ['signed','penalty']:
                                methods[source+'_'+direction]=correct(base,kinds[:,:k],[n[:k] for n in neg],evidence[source],ref,direction)
                        for variant,(values,eligible,denied) in methods.items():
                            method=base_name+'_'+variant;saved[method+'_K'+str(k)]=values
                            if k==4:prefix[method]=values
                            elif base_name=='stable':
                                np.testing.assert_array_equal(values[:,:,:4],prefix[method])
                                np.testing.assert_array_equal(values.mean(1)[:,:4],prefix[method].mean(1))
                            if eligible is not None:
                                goldhybrid=(types=='hybrid')&eligible[np.arange(len(gt)),gt]
                                coverage.append(dict(backbone=bb,dataset=ds,seed=seed,base=base_name,source=variant,k=k,
                                    hybrids=int(np.sum(kinds[:,:k]=='hybrid')),eligible=int(eligible.sum()),
                                    missing=int(np.sum((kinds[:,:k]=='hybrid')&~eligible)),
                                    eligible_gold_hybrids=int(goldhybrid.sum()),
                                    above_boundary_gold_hybrids=int(np.sum(goldhybrid&(denied[np.arange(len(gt)),gt]>ref['threshold'])))))
                            sample=np.linspace(0,len(gt)-1,6,dtype=int)
                            for fusion in ['rank','score']:
                                avg=rank_average(values,gt) if fusion=='rank' else score_average(values,gt)
                                if fusion=='rank':np.testing.assert_array_equal(independent_correctness(values[sample],gt[sample]),avg[sample])
                                else:
                                    p=np.arange(k)[::-1];newgt=k-1-gt
                                    np.testing.assert_array_equal(score_average(values[:,:,p],newgt),avg)
                                key=method+'_'+fusion+'_K'+str(k);savedcc[key]=avg;results[seed][key]=avg
                                row=dict(backbone=bb,checkpoint='scratch',dataset=ds,seed=seed,method=method,fusion=fusion,k=k,n=len(gt),accuracy=100*avg.mean())
                                for family in ['positive','negative','hybrid']:row[family]=100*avg[types==family].mean()
                                records.append(row)
                            checks.append(dict(backbone=bb,dataset=ds,seed=seed,method=method,k=k,finite=True,
                                stable_prefix_exact=base_name=='stable',independent_rank_questions=6))
                    print('scored',bb,ds,seed,base_name,flush=True)
                # Historical benchmark comparator, never used to choose any parameter.
                old=np.load(BORROWED/'retrieval_style_hybrid'/bb/f'scratch_{ds}_seed{seed}_correctness.npz')
                for k in [4,6,8]:results[seed]['historical_pool_rank_K'+str(k)]=old['pool_K'+str(k)]
                np.savez_compressed(dest/f'scratch_{ds}_seed{seed}_scores.npz',qids=ids,gt=gt,**saved)
                np.savez_compressed(dest/f'scratch_{ds}_seed{seed}_correctness.npz',**savedcc)
                pd.DataFrame(records).to_csv(OUT/'results_by_seed.csv',index=False)
            keys=[key for key in results[SEEDS[0]] if not key.startswith('historical')]
            for key in keys:
                head,kk=key.rsplit('_K',1);method,fusion=head.rsplit('_',1);k=int(kk)
                stack=np.array([results[s][key] for s in SEEDS]);avg=stack.mean(0)
                four=np.mean([results[s][head+'_K4'] for s in SEEDS],axis=0)
                old=np.mean([results[s]['historical_pool_rank_K'+str(k)] for s in SEEDS],axis=0)
                lo,hi=interval(avg-four,images)
                row=dict(backbone=bb,checkpoint='scratch',dataset=ds,method=method,fusion=fusion,k=k,n=len(avg),accuracy=100*avg.mean(),
                    seed_min=100*stack.mean(1).min(),seed_max=100*stack.mean(1).max(),drop_vs4=100*(avg-four).mean(),drop_ci_low=lo,drop_ci_high=hi)
                for family in ['positive','negative','hybrid']:row[family]=100*avg[types==family].mean()
                summaries.append(row)
                lo,hi=interval(avg-old,images)
                comparisons.append(dict(backbone=bb,dataset=ds,method=method,fusion=fusion,k=k,accuracy=100*avg.mean(),
                    historical=100*old.mean(),delta=100*(avg-old).mean(),ci_low=lo,ci_high=hi))
            pd.DataFrame(summaries).to_csv(OUT/'summary.csv',index=False)
            pd.DataFrame(comparisons).to_csv(OUT/'historical_comparisons.csv',index=False)
            pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
            (OUT/'VALIDATION.json').write_text(json.dumps(dict(checks=checks,source_hashes=hashes),indent=2))
            print('GROUP COMPLETE',bb,ds,flush=True)
    manuscript=ISSUE.parents[1]/'Training-free Negation Awareness/paper_6.tex'
    digest=hashlib.sha256(manuscript.read_bytes()).hexdigest();assert digest=='9ad40f29700282e1bde42fed26c496425b9b42c760f1c56fc4435161c5b220ce'
    (OUT/'EVAL_COMPLETE').write_text('All predeclared controls and seeds evaluated; source identities and stable prefixes exact; no fitting; manuscript unchanged.\n')
    (OUT/'RUN_MANIFEST.json').write_text(json.dumps(dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_hashes=hashes,manuscript_sha256=digest,new_fitting=False,new_encoding=False),indent=2))
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
