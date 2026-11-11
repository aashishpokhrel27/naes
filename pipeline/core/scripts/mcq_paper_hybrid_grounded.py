"""Paper signed/gated correction on grounded MCQ; CV explicitly answer-supervised."""
import hashlib
import itertools
import json
import numpy as np
import pandas as pd
import torch
import contextual_step1_eval as b
from research_next_features import OUT as PREV
from laion2b_mcq_hybrid import apply_hybrid,LAMBDA_GRID
from order_neutral_eval import metrics,correctness,smoke_checks
from object_specific_c import interval

OUT=b.ISSUE/'outputs/mcq_paper_hybrid_grounded'
GRID=[0.]+LAMBDA_GRID


def select(native,base,evidence,gt,train,boundary):
    """Only TRAIN answers are accessed. Gate statistics use TRAIN native scores."""
    eligible=np.isfinite(evidence)
    values=native[np.broadcast_to((train[:,None]&eligible)[:,None,:],native.shape)]
    assert len(values)>0
    mu=float(values.mean());sd=max(float(values.std()),1e-6)
    scores=[]
    for lam in GRID:
        changed=apply_hybrid(base[train],evidence[train],lam,mu,sd,boundary)
        avg,_=correctness(changed,gt[train])
        scores.append(float(avg.mean()))
    best=int(np.argmax(scores)) # Ascending grid; exact ties prefer smaller lambda.
    return GRID[best],mu,sd,scores


def folds_for(ds,paths):
    foldof=np.full(len(paths),-1,dtype=int);seen=np.zeros(len(paths),int)
    for fold in range(5):
        indices=np.array(json.loads((b.ROOT/f'coco_detector_correction/{ds}_mcq_kfold_5/fold{fold}.json').read_text())['val_row_idx'])
        val=np.zeros(len(paths),bool);val[indices]=True
        assert not set(np.asarray(paths)[val])&set(np.asarray(paths)[~val])
        foldof[val]=fold;seen[val]+=1
    np.testing.assert_array_equal(seen,np.ones(len(paths),int))
    return foldof


def main():
    torch.set_num_threads(4);smoke_checks();OUT.mkdir(exist_ok=True)
    records=[];fold_records=[];audits=[];effects=[]
    for bb in ['laion','openai']:
        dest=OUT/bb;dest.mkdir(exist_ok=True)
        for tag in ['scratch','berttiny']:
            for ds in ['coco','voc']:
                prefix=dict(backbone=bb,checkpoint=tag,dataset=ds)
                print('START',prefix,flush=True)
                d=torch.load(b.ISSUE/f'outputs/poolfree_research/{bb}_{tag}/inputs/{ds}_inputs.pt',weights_only=False,map_location='cpu')
                parent=PREV/bb;native=np.load(parent/tag/f'{ds}_scores.npz')['affirm_crops_native']
                e=d['denied_evidence'];c=float(d['boundary']);eligible=np.isfinite(e)
                assert not eligible[d['kinds']!='hybrid'].any()
                foldof=folds_for(ds,d['image_paths'])
                source=b.ISSUE/f'outputs/poolfree_research/{bb}_{tag}/inputs/{ds}_inputs.pt'
                saved={};arrays={}
                for mode in ['standalone','pool']:
                    if mode=='standalone':
                        old=np.load(parent/'grounded_reference'/f'{tag}_{ds}_scores.npz');base=old['crops_embedding_matched']
                        prior_correct=np.load(parent/'grounded_reference'/f'{tag}_{ds}_correctness.npz')['crops_embedding_matched']
                    else:
                        old=np.load(parent/'grounded_reference'/f'{tag}_{ds}_pool.npz');base=old['scores'];prior_correct=old['correctness']
                    _,before=metrics(base,d['gt'],d['types']);np.testing.assert_array_equal(before,prior_correct)
                    outputs={'baseline':base,'fixed_weight_1':np.full(base.shape,np.nan),
                             'cv_selected_weight':np.full(base.shape,np.nan)}
                    for fold in range(5):
                        val=foldof==fold;train=~val
                        lam,mu,sd,qualities=select(native,base,e,d['gt'],train,c)
                        # A concrete no-leakage check: replace every held-out answer.
                        if fold==0:
                            altered=np.asarray(d['gt']).copy();altered[val]=(altered[val]+1)%4
                            other=select(native,base,e,altered,train,c)
                            assert (lam,mu,sd,qualities)==other
                        outputs['fixed_weight_1'][val]=apply_hybrid(base[val],e[val],1.,mu,sd,c)
                        outputs['cv_selected_weight'][val]=apply_hybrid(base[val],e[val],lam,mu,sd,c)
                        zero=apply_hybrid(base[val],e[val],0.,mu,sd,c);np.testing.assert_array_equal(zero,base[val])
                        fold_records.append(dict(**prefix,mode=mode,fold=fold,lambda_=lam,mu=mu,sd=sd,
                            n_train=int(train.sum()),n_val=int(val.sum()),train_uniform=100*max(qualities),
                            boundary=c,grid=json.dumps(GRID),train_grid_accuracy=json.dumps([100*x for x in qualities])))
                        print(prefix,mode,'fold',fold,'lambda',lam,'train',round(100*max(qualities),3),flush=True)
                    for method,views in outputs.items():
                        assert np.isfinite(views).all()
                        fixed=~eligible
                        np.testing.assert_array_equal(views.transpose(0,2,1)[fixed],base.transpose(0,2,1)[fixed])
                        rec,avg=metrics(views,d['gt'],d['types']);delta=avg-before
                        lo,hi=interval(delta,np.asarray(d['image_paths'])) if method!='baseline' else (0.,0.)
                        record=dict(**prefix,mode=mode,method=method,**rec,delta=100*delta.mean(),ci_low=lo,ci_high=hi)
                        for family in ['positive','negative','hybrid']:
                            mask=np.asarray(d['types'])==family
                            record[family+'_delta']=100*delta[mask].mean()
                            l,h=interval(delta[mask],np.asarray(d['image_paths'])[mask]) if method!='baseline' else (0.,0.)
                            record[family+'_ci_low']=l;record[family+'_ci_high']=h
                        records.append(record);saved[mode+'_'+method]=views;arrays[mode+'_'+method]=avg
                        for family in ['positive','negative','hybrid']:
                            mask=np.asarray(d['types'])==family
                            effects.append(dict(**prefix,mode=mode,method=method,family=family,n=int(mask.sum()),
                                improved=int((delta[mask]>0).sum()),harmed=int((delta[mask]<0).sum()),unchanged=int((delta[mask]==0).sum())))
                        print('RESULT',record,flush=True)
                    # Per-option correction is permutation equivariant with frozen fold parameters.
                    maximum=0.
                    for perm in itertools.permutations(range(4)):
                        p=np.array(perm);inverse=np.argsort(p)
                        for row in fold_records[-5:]:
                            val=foldof==row['fold']
                            changed=apply_hybrid(base[val][:,:,p],e[val][:,p],row['lambda_'],row['mu'],row['sd'],c)
                            maximum=max(maximum,float(np.abs(changed[:,:,inverse]-outputs['cv_selected_weight'][val]).max()))
                    assert maximum==0
                    audits.append(dict(**prefix,mode=mode,image_disjoint_folds=True,all_questions_once=True,
                        baseline_correctness_exact=True,noneligible_scores_exact=True,zero_weight_identity=True,
                        heldout_label_mutation_no_effect=True,permutations=24,correction_score_max_error=maximum,
                        evidence_source=str(source),evidence_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        boundary=c,eligible_candidates=int(eligible.sum())))
                np.savez_compressed(dest/f'{tag}_{ds}_scores.npz',gt=d['gt'],fold=foldof,eligible=eligible,**saved)
                np.savez_compressed(dest/f'{tag}_{ds}_correctness.npz',gt=d['gt'],fold=foldof,**arrays)
                pd.DataFrame(records).to_csv(OUT/'results.csv',index=False)
                pd.DataFrame(fold_records).to_csv(OUT/'folds.csv',index=False)
                pd.DataFrame(effects).to_csv(OUT/'family_effects.csv',index=False)
                (OUT/'VALIDATION.json').write_text(json.dumps(audits,indent=2))
    paper=hashlib.sha256((b.ROOT/'Training-free Negation Awareness/paper_6.tex').read_bytes()).hexdigest()
    assert paper=='9ad40f29700282e1bde42fed26c496425b9b42c760f1c56fc4435161c5b220ce'
    (OUT/'COMPLETE').write_text('All 48 rows and fold/score/order/no-heldout-label-leakage checks passed; paper unchanged '+paper+'\n')


if __name__=='__main__':main()
