"""Evaluate the paper's signed/gated hybrid correction in retrieval at fixed lambda.

Uses the paper retrieval galleries/prompts, free-text denied-object evidence,
top-50 reranking, and fold-training-only unlabeled gate moments. No retrieval
answers select lambda or any other parameter.
"""
import ast, hashlib, json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import grounded_retrieval as g
from retrieval_localized_external_gate import text_features, dense, fusion_stats, recall, POLICIES
from research_next import load

ISSUE=g.b.ISSUE
OUT=ISSUE/'outputs/retrieval_signed_fixed_lambda'
BASE=ISSUE/'outputs/retrieval_localized_external_gate'

def single_stats(scores,targets,policy):
    ranks=dense(scores) if policy=='paper_ordinal' else g.midranks(scores)
    return g.target_stats(ranks,targets)


def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--backbone',choices=['laion','openai','negclip_negfull'],required=True)
    ap.add_argument('--weight',type=float,default=.3);ap.add_argument('--output-root',default=None)
    ap.add_argument('--boundary',type=float,default=None,help='Override external boundary; use only a matched saved calibration.')
    args=ap.parse_args();bb=args.backbone;weight=float(args.weight)
    if not np.isfinite(weight) or weight<0:raise ValueError('weight must be finite and nonnegative')
    global OUT
    OUT=ISSUE/f'outputs/{args.output_root or f"retrieval_signed_fixed_lambda_{weight:g}"}'
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    dest=OUT/bb;dest.mkdir(parents=True,exist_ok=True)
    if bb=='negclip_negfull':
        import os
        os.environ['NEGCLIP_CKPT']='negclip_negfull'
        from local_ckpt_backbone import clip_model
        model,_,tok=clip_model('cuda')
    else:
        model,_,tok=load(bb)
    for p in model.parameters():p.requires_grad_(False)
    if bb=='openai':
        c=0.22004440789527946 if args.boundary is None else float(args.boundary)
    elif bb=='laion':
        c=json.loads((ISSUE/'outputs/laion2b/cc3m_presence_calibration/calibrators.json').read_text())['global_clip']['threshold']
    else:
        c=json.loads((ISSUE/'outputs/negclip_negfull/cc3m_presence_calibration/calibrators.json').read_text())['global_clip']['threshold']
    rng=np.random.default_rng(0);rows=[];interval_rows=[];manifests=[]
    for ds in ['coco','msrvtt']:
        caps,targets,groups,ids,paths=g.paired_data(ds);n=len(targets);gallery_n=len(ids)
        folds=(rng.permutation(len(ids))%5)[targets] if ds=='coco' else rng.permutation(n)%5
        parsed=json.loads((g.OUT/bb/'scratch'/f'{ds}_R_Neg_parsed.json').read_text())
        routes=[g.ROUTE[p['route']] for p in parsed]
        phrases=[(p.get('neg_obj') or '').strip() if r=='hybrid' else '' for p,r in zip(parsed,routes)]
        eligible=np.asarray([bool(x) for x in phrases])
        assert eligible.any()
        # Reuse the exact gallery features used by the paper retrieval evaluation.
        gallery=torch.load(ISSUE/f'outputs/retrieval_mqrr_cv/cache_{bb}/{ds}_gallery.pt',weights_only=True,map_location='cpu').float().cuda()
        assert gallery.shape==(gallery_n,512)
        tf,phrases,phrase_lookup=text_features(model,tok,bb,ds,caps['R'],caps['R-Neg'],parsed)
        views=tf['views'].cuda()
        # Preserve the paper's separate per-view text-to-gallery GEMM path.
        native=torch.stack([views[:,v]@gallery.T for v in range(2)],dim=1)
        base_original=tf['original'].cuda()@gallery.T
        top_idx=native.mean(1).topk(min(50,gallery_n),dim=-1).indices
        shortlist=native.gather(2,top_idx[:,None].expand(-1,2,-1))
        # Score the denied free-text phrase against each query's top-50 candidate images/videos.
        denied=tf['denied'].cuda();phrase_ids=torch.tensor([phrase_lookup[x] if x else 0 for x in phrases],device='cuda')
        e=torch.zeros((n,top_idx.shape[1]),device='cuda',dtype=native.dtype)
        for start in range(0,n,128):
            stop=min(start+128,n);valid=eligible[start:stop]
            if not valid.any():continue
            q=torch.arange(start,stop,device='cuda')[torch.as_tensor(valid,device='cuda')]
            feats=denied[phrase_ids[q]]
            e[q]=(gallery[top_idx[q]]*feats[:,None,:]).sum(-1)
        # The gate is query-score scale normalization estimated from training-fold
        # resolved hybrids only. It is unlabeled; lambda is fixed by the user.
        mus=[];sds=[]
        for fold in range(5):
            train=torch.as_tensor((folds!=fold)&eligible,device='cuda')
            a=shortlist[train]
            mu=torch.stack([a[:,v].contiguous().mean() for v in range(2)])
            sd=torch.stack([a[:,v].contiguous().std().clamp_min(1e-6) for v in range(2)])
            mus.append(mu);sds.append(sd)
        corrected=native.clone()
        for fold in range(5):
            q=torch.as_tensor(np.flatnonzero((folds==fold)&eligible),device='cuda')
            if q.numel()==0:continue
            a=shortlist[q]
            z=torch.sigmoid((a-mus[fold][None,:,None])/sds[fold][None,:,None])
            s=a+weight*(c-e[q])[:,None,:]*z
            corrected[q]=corrected[q].scatter(2,top_idx[q,None,:].expand(-1,2,-1),s)
        # R is unchanged. R-Neg baseline/corrected both use paper ordinal-rank
        # fusion; also report neutral midrank expected-tie policy as a diagnostic.
        targets_t=torch.as_tensor(targets,device='cuda')
        correction_name=f'signed_fixed_{weight:g}'
        for policy in POLICIES:
            for name,score in [('affirmative_k2',native),(correction_name,corrected)]:
                above,ties=fusion_stats(score,targets_t,policy)
                row=dict(backbone=bb,dataset=ds,method=name,policy=policy,n=n,gallery=gallery_n,
                         resolved_hybrids=int(eligible.sum()))
                for k in (1,5,10):row[f'RNeg{k}']=100*recall(above,ties,k,policy).mean()
                # Original caption R baseline, same for both methods.
                orig_above,orig_ties=single_stats(base_original,targets_t,policy)
                for k in (1,5,10):row[f'R{k}']=100*recall(orig_above,orig_ties,k,policy).mean()
                rows.append(row)
            for k in (1,5,10):
                ba,bt=fusion_stats(native,targets_t,policy);fa,ft=fusion_stats(corrected,targets_t,policy)
                delta=recall(fa,ft,k,policy)-recall(ba,bt,k,policy)
                # Paired bootstrap over query's image/video group, same helper as prior reports.
                lo,hi=g.bootstrap_delta(delta,delta*0,groups)
                interval_rows.append(dict(backbone=bb,dataset=ds,policy=policy,k=k,delta=100*delta.mean(),ci_low=lo,ci_high=hi))
        # exact source baseline check against the already validated source replay
        prev=pd.read_csv(BASE/bb/'results.csv')
        for policy in POLICIES:
            for method,source_method in [('affirmative_k2','affirmative_k2')]:
                old=prev[(prev.dataset==ds)&(prev.method==source_method)&(prev.policy==policy)].iloc[0]
                got=next(x for x in rows if x['dataset']==ds and x['method']==method and x['policy']==policy)
                for k in (1,5,10):
                    assert abs(got[f'RNeg{k}']-float(old[f'RNeg{k}']))<1e-8,(bb,ds,policy,k,got,old)
        manifests.append(dict(backbone=bb,dataset=ds,c=c,weight=weight,gate='per-view mean/sample-SD (torch.std default) of top-50 native scores over resolved training-fold hybrid queries',
            resolved=int(eligible.sum()),topk=50,source_gallery='paper retrieval_mqrr_cv cache',no_answer_fitting=True,
            prompt_feature_hash=hashlib.sha256(tf['fingerprint'].encode()).hexdigest(),fold_sizes=[int((folds==f).sum()) for f in range(5)]))
        print('DONE',bb,ds,[r for r in rows if r['backbone']==bb and r['dataset']==ds],flush=True)
    pd.DataFrame(rows).to_csv(dest/'results.csv',index=False)
    pd.DataFrame(interval_rows).to_csv(dest/'paired_intervals.csv',index=False)
    (dest/'RUN_MANIFEST.json').write_text(json.dumps(manifests,indent=2))
    (dest/'COMPLETE').write_text(f'Fixed lambda={weight:g} signed/gated hybrid correction evaluated on paper retrieval galleries; baseline replay passed.\n')
    # Array jobs for the two primary backbones may run concurrently; avoid a
    # racy aggregate write here. Per-backbone files are authoritative.
    if bb!='negclip_negfull':
        pd.DataFrame(rows).to_csv(OUT/'results.csv',index=False);pd.DataFrame(interval_rows).to_csv(OUT/'paired_intervals.csv',index=False)
        (OUT/'COMPLETE').write_text(f'Primary backbones completed at fixed lambda={weight:g}. See per-backbone manifests and results.\n')

if __name__=='__main__':main()
