"""Independent ranks, source-draw identity, numerical tables and report checks."""
import hashlib,itertools,json,math,subprocess
from pathlib import Path
import numpy as np
import pandas as pd

ISSUE=Path(__file__).resolve().parents[1]
BORROWED=ISSUE/'outputs/borrowed_options'
OUT=BORROWED/'candidate_pool'


def independent_correctness(scores,gt):
    k=scores.shape[-1];pos=np.arange(k);acc=np.zeros(len(gt));count=0
    if k<8:perms=itertools.permutations(range(k))
    else:
        rng=np.random.default_rng(20261026+k);perms=[]
        for _ in range(64):
            p=rng.permutation(k);perms.extend(np.roll(p,s) for s in range(k))
    for p in perms:
        p=np.array(p);x=scores[:,:,p]
        greater=x[:,:,:,None]<x[:,:,None,:]
        tied=x[:,:,:,None]==x[:,:,None,:]
        earlier=pos[None,:]<pos[:,None]
        ranks=np.sum(greater|(tied&earlier),axis=-1)
        pred=p[ranks.sum(1).argmin(1)];acc+=pred==gt;count+=1
    return acc/count


def main():
    assert (OUT/'EVAL_COMPLETE').exists()
    raw=pd.read_csv(OUT/'results_by_seed.csv');summary=pd.read_csv(OUT/'summary.csv');comparisons=pd.read_csv(OUT/'paired_comparisons.csv')
    assert len(raw)==144 and len(summary)==48 and len(comparisons)==48
    parentmanifest=json.loads((BORROWED/'RUN_MANIFEST.json').read_text());sourcehash={}
    for path in BORROWED.glob('*_questions.csv'):
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest==parentmanifest['csv_sha256'][path.name]
        sourcehash[path.name]=digest
    checked=0;sample_checks=[]
    for bb in ['laion','openai']:
        for tag in ['scratch','berttiny']:
            for ds in ['coco','voc']:
                for seed in [20261026,20261027,20261028]:
                    source=np.load(BORROWED/bb/f'{tag}_{ds}_seed{seed}_scores.npz')
                    scores=np.load(OUT/bb/f'{tag}_{ds}_seed{seed}_scores.npz')
                    cc=np.load(OUT/bb/f'{tag}_{ds}_seed{seed}_correctness.npz')
                    np.testing.assert_array_equal(scores['gt'],source['gt']);np.testing.assert_array_equal(scores['qids'],source['qids'])
                    questions=pd.read_csv(BORROWED/f'{ds}_seed{seed}_questions.csv').set_index('question_index').loc[scores['qids']]
                    types=questions.template.to_numpy()
                    ids=np.linspace(0,len(types)-1,8,dtype=int)
                    for method in ['localized_pool','global_pool']:
                        for k in [4,6,8]:
                            key=method+'_K'+str(k);avg=cc[key];views=scores[key]
                            assert views.shape==(len(types),2,k) and np.isfinite(views).all()
                            assert np.all((avg>=0)&(avg<=1))
                            row=raw[(raw.backbone==bb)&(raw.checkpoint==tag)&(raw.dataset==ds)&(raw.seed==seed)&(raw.method==method)&(raw.k==k)]
                            assert len(row)==1
                            np.testing.assert_allclose(100*avg.mean(),row.iloc[0].uniform,atol=1e-10)
                            for family in ['positive','negative','hybrid']:
                                np.testing.assert_allclose(100*avg[types==family].mean(),row.iloc[0][family],atol=1e-10)
                            np.testing.assert_array_equal(independent_correctness(views[ids],scores['gt'][ids]),avg[ids])
                            checked+=1
                    sample_checks.append(dict(backbone=bb,checkpoint=tag,dataset=ds,seed=seed,questions=len(types),independent_rank_sample=8))
    for r in summary.itertuples():
        sub=raw[(raw.backbone==r.backbone)&(raw.checkpoint==r.checkpoint)&(raw.dataset==r.dataset)&(raw.method==r.method)&(raw.k==r.k)]
        assert len(sub)==3
        np.testing.assert_allclose(sub.uniform.mean(),r.mean_accuracy,atol=1e-10)
    standalone=pd.read_csv(BORROWED/'summary.csv')
    for r in comparisons.itertuples():
        local=summary[(summary.backbone==r.backbone)&(summary.checkpoint==r.checkpoint)&(summary.dataset==r.dataset)&(summary.method=='localized_pool')&(summary.k==r.k)].iloc[0]
        if r.reference=='global_pool':reference=summary[(summary.backbone==r.backbone)&(summary.checkpoint==r.checkpoint)&(summary.dataset==r.dataset)&(summary.method=='global_pool')&(summary.k==r.k)].iloc[0].mean_accuracy
        else:reference=standalone[(standalone.backbone==r.backbone)&(standalone.checkpoint==r.checkpoint)&(standalone.dataset==r.dataset)&(standalone.method=='grounded_localized')&(standalone.k==r.k)].iloc[0].mean_accuracy
        np.testing.assert_allclose([r.pool_accuracy,r.reference_accuracy,r.delta],[local.mean_accuracy,reference,local.mean_accuracy-reference],atol=1e-10)
    changes=pd.read_csv(OUT/'pool_score_changes.csv');assert (changes.changed_original_positive_hybrid_scores==0).all()
    cover=pd.read_csv(OUT/'route_coverage.csv')
    totals=cover.groupby(['backbone','checkpoint','dataset','seed','method','k']).candidates.sum()
    for key,total in totals.items():
        bb,tag,ds,seed,method,k=key;assert total=={'coco':5914,'voc':5031}[ds]*k
    audits=json.loads((OUT/'VALIDATION.json').read_text())['permutation_audits']
    assert len(audits)==144 and sum(r['prediction_mismatches'] for r in audits)==0
    tex=OUT/'CANDIDATE_POOL_RESULTS.tex';pdf=tex.with_suffix('.pdf')
    text=subprocess.check_output(['pdftotext','-layout',str(pdf),'-'],text=True)
    log=tex.with_suffix('.log').read_text();assert not any(x in log for x in ['Overfull','Undefined','Warning'])
    assert pdf.stat().st_mtime>=tex.stat().st_mtime
    for value in summary.mean_accuracy:assert f'{value:.2f}' in text
    for value in comparisons.pool_accuracy:assert f'{value:.2f}' in text
    manuscript=ISSUE.parents[1]/'Training-free Negation Awareness/paper_6.tex'
    digest=hashlib.sha256(manuscript.read_bytes()).hexdigest()
    assert digest=='9ad40f29700282e1bde42fed26c496425b9b42c760f1c56fc4435161c5b220ce'
    result=dict(passed=True,checked_per_seed_metrics=checked,source_draws_unchanged=True,source_caption_hashes=sourcehash,
        independent_rank_checks=sample_checks,paired_comparisons_replayed=True,nonbare_scores_unchanged=True,
        pool_permutation_prediction_mismatches=0,max_pool_permutation_score_error=max(r['max_score_error'] for r in audits),
        pdf_built_from_tex=True,no_document_warnings=True,manuscript_unchanged=True,manuscript_sha256=digest)
    (OUT/'REPORT_VALIDATION.json').write_text(json.dumps(result,indent=2))
    (OUT/'RUN_MANIFEST.json').write_text(json.dumps(dict(cpu_only=True,new_fitting=False,new_image_encoding=False,
        script_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ISSUE.joinpath('scripts').glob('borrowed_options_pool*.py')},
        csv_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob('*.csv')},
        source_draws=sourcehash,artifact_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [tex,pdf]},
        manuscript_sha256=digest),indent=2))
    (OUT/'COMPLETE').write_text('Matched candidate-pool comparison, source identity, independent ranks, K4 replay, paired tables and TeX/PDF validated.\n')
    print('Candidate-pool validation passed: 144 per-seed metrics, 48 aggregate rows, 48 paired comparisons, identical source draws, manuscript unchanged.',flush=True)


if __name__=='__main__':main()
