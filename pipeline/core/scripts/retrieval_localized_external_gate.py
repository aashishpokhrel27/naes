"""Current MCQ gated local penalty before paper-compatible retrieval rank fusion."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import grounded_retrieval as g
from borrowed_stable_localized import correct as mcq_correct
from borrowed_fixed_image_reference import paired_intervals
from mcq_held_out_minimal import _wrap,encode_texts
from retrieval_mqrr_cv_backbone import dense
from research_next import load

ISSUE=g.b.ISSUE;ROOT=g.b.ROOT
OUT=ISSUE/'outputs/retrieval_localized_external_gate'
METHODS=['affirmative_k2','paper_signed_replay','mcq_gate_top50','mcq_gate_full','global_gate_top50','global_gate_full']
POLICIES=['paper_ordinal','neutral_midrank']


def localized_correct(native,kinds,negative,raw,source,reference,scope='top50',k=50):
    n,_,gallery=native.shape
    eligible=torch.tensor([typ=='hybrid' and bool(nn) for typ,nn in zip(kinds,negative)],device=native.device)
    e=torch.zeros((n,gallery),device=native.device,dtype=native.dtype)
    for q in eligible.nonzero(as_tuple=True)[0].tolist():e[q]=raw[:,list(negative[q])].amax(-1)
    if scope=='full':inside=torch.ones_like(e,dtype=torch.bool)
    else:
        average=native.mean(1);threshold=average.topk(min(k,gallery),dim=-1).values[:,-1]
        inside=average>=threshold[:,None]
    active=inside&eligible[:,None]
    gamma=reference['sd']*source['slope']/(reference['slope']*source['sd'])
    margin=gamma*(e-source['threshold']).clamp_min(0)
    gate=torch.sigmoid((native-reference['threshold'])*reference['slope']/reference['sd'])
    corrected=torch.where(active[:,None],native-margin[:,None]*gate,native)
    assert bool((corrected<=native).all())
    torch.testing.assert_close(corrected[~eligible],native[~eligible],atol=0,rtol=0)
    torch.testing.assert_close(corrected.transpose(1,2)[~active],native.transpose(1,2)[~active],atol=0,rtol=0)
    return corrected,dict(eligible=eligible,inside=inside,evidence=e,margin=margin)


def synthetic_checks():
    torch.manual_seed(21);x=torch.randn(5,2,13);x[0,:,3]=x[0,:,2]
    kinds=['hybrid','positive_only','pure_negative','hybrid','hybrid'];neg=[(0,),(1,),(2,),(),(1,2)]
    raw=torch.randn(13,80)*.05;src=dict(sd=.06,slope=3.,threshold=.07);ref=dict(sd=.055,slope=3.1,threshold=.24)
    full,_=localized_correct(x,kinds,neg,raw,src,ref,'full')
    pair=x.permute(0,2,1).reshape(-1,2,1).numpy()
    pp=np.repeat(kinds,13).reshape(-1,1);nn=[[n] for n in neg for _ in range(13)]
    evidence=ref['threshold']+ref['sd']*src['slope']/(ref['slope']*src['sd'])*(np.tile(raw.numpy(),(5,1))-src['threshold'])
    expected,_,_=mcq_correct(pair,pp,nn,evidence,ref,'penalty')
    np.testing.assert_allclose(full.numpy(),expected.reshape(5,13,2).transpose(0,2,1),atol=2e-7,rtol=1e-6)
    p=torch.randperm(13);inv=p.argsort();maximum=0.
    for scope in ['top50','full']:
        original,_=localized_correct(x,kinds,neg,raw,src,ref,scope,k=5)
        changed,_=localized_correct(x[:,:,p],kinds,neg,raw[p],src,ref,scope,k=5)
        torch.testing.assert_close(original,changed[:,:,inv],atol=0,rtol=0)
        for q in range(5):
            singleton,_=localized_correct(x[q:q+1],[kinds[q]],[neg[q]],raw,src,ref,scope,k=5)
            torch.testing.assert_close(singleton,original[q:q+1],atol=0,rtol=0)
        zero,_=localized_correct(x,kinds,neg,torch.full_like(raw,src['threshold']),src,ref,scope,k=5)
        torch.testing.assert_close(zero,x,atol=0,rtol=0)
    return dict(mcq_pair_formula_replay=True,gallery_permutation_scores_exact=True,query_independence=True,
        zero_margin_identity=True,one_sided_monotonic=True,inactive_and_outside_raw_scores_exact=True)


def fusion_stats(native,targets,policy):
    rank=(dense(native[:,0])+dense(native[:,1]))/2 if policy=='paper_ordinal' else (g.midranks(native[:,0])+g.midranks(native[:,1]))/2
    return g.target_stats(rank,targets)


def recall(above,ties,k,policy):
    return ((np.asarray(above)+1)<=k).astype(float) if policy=='paper_ordinal' else g.expected_recall(above,ties,k)


def text_features(model,tok,bb,ds,orig,neg,parsed):
    dest=OUT/bb;file=dest/f'{ds}_text.pt'
    affirmed=[p['affirmed'] if p['route']=='hybrid' else cap for p,cap in zip(parsed,neg)]
    phrases=[(p.get('neg_obj') or '').strip() if p['route']=='hybrid' else '' for p in parsed]
    unique=list(dict.fromkeys(p for p in phrases if p));lookup={p:i for i,p in enumerate(unique)}
    views=[[_wrap(a,w) for a in affirmed] for w in ['{}','a photo of {}']]
    fp=hashlib.sha256(json.dumps(dict(backbone=bb,original=orig,views=views,phrases=unique)).encode()).hexdigest()
    if file.exists():
        z=torch.load(file,weights_only=False,map_location='cpu');assert z['fingerprint']==fp
    else:
        z=dict(original=encode_texts(orig,model,tok,'cuda',batch_size=256).cpu(),
            views=torch.stack([encode_texts(v,model,tok,'cuda',batch_size=128).cpu() for v in views],dim=1),
            denied=encode_texts(['a photo of a '+p for p in unique],model,tok,'cuda',batch_size=256).cpu(),fingerprint=fp)
        torch.save(z,file)
    return z,phrases,lookup


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--backbone',choices=['laion','openai'],required=True);args=ap.parse_args();bb=args.backbone
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    dest=OUT/bb;dest.mkdir(parents=True,exist_ok=True);(dest/'synthetic_checks.json').write_text(json.dumps(synthetic_checks(),indent=2))
    manuscripts=[ROOT/'Training-free Negation Awareness'/name for name in ['paper_6.tex','paper_5_overleaf.tex']]
    manuscript_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in manuscripts}
    model,_,tok=load(bb)
    for param in model.parameters():param.requires_grad_(False)
    fit=json.loads((g.OUT/bb/'calibrators.json').read_text());source=fit['source'];mcqref=fit['grounded_reference'];globalref=fit['global_reference']
    historical_c=.22004440789527946 if bb=='openai' else json.loads((ISSUE/'outputs/laion2b/cc3m_presence_calibration/calibrators.json').read_text())['global_clip']['threshold']
    oldcv=pd.read_csv(ISSUE/f'outputs/retrieval_mqrr_cv/{bb}_scratch/summary.csv')
    oldpaper=pd.read_csv(ISSUE/f'outputs/retrieval_r5_rneg5/{bb}_scratch/summary.csv')
    oldorig=pd.read_csv(ISSUE/f'outputs/retrieval_r5_rneg5/{bb}_original_r1.csv')
    (dest/'calibrators.json').write_text(json.dumps(dict(source=source,mcq_reference=mcqref,global_reference=globalref,
        new_weight=1.,historical_boundary=historical_c,new_fitting=False),indent=2))
    rng=np.random.default_rng(0);records=[];interval_rows=[];checks=[];coverage=[];legacy_params=[]
    for ds in ['coco','msrvtt']:
        caps,targets,groups,ids,paths=g.paired_data(ds);label='COCO' if ds=='coco' else 'MSR-VTT';n=len(targets)
        # Exact paper folds: COCO image folds, then MSRVTT query folds from RNG0.
        folds=(rng.permutation(len(ids))%5)[targets] if ds=='coco' else rng.permutation(n)%5
        gallery=torch.load(ISSUE/f'outputs/retrieval_mqrr_cv/cache_{bb}/{ds}_gallery.pt',weights_only=True,map_location='cpu').float().cuda()
        assert gallery.shape==(len(ids),512)
        parsed=json.loads((g.OUT/bb/'scratch'/f'{ds}_R_Neg_parsed.json').read_text());assert len(parsed)==n
        kinds=[g.ROUTE[p['route']] for p in parsed]
        negative=[g.b.categories(p['negated']) if kind=='hybrid' else () for kind,p in zip(kinds,parsed)]
        tf,phrases,phrase_lookup=text_features(model,tok,bb,ds,caps['R'],caps['R-Neg'],parsed)
        native=torch.stack([tf['views'][:,v].cuda()@gallery.T for v in range(2)],dim=1)
        original=tf['original'].cuda()@gallery.T;tt=torch.tensor(targets,device='cuda')
        original_stats={}
        for policy in POLICIES:
            rank=dense(original) if policy=='paper_ordinal' else g.midranks(original)
            original_stats[policy]=g.target_stats(rank,tt)
        del original
        np.savez_compressed(dest/f'{ds}_original_stats.npz',targets=targets,**{p+'_'+key:value for p,(a,t) in original_stats.items() for key,value in [('above',a),('ties',t)]})
        raw=torch.from_numpy(np.load(g.OUT/bb/f'{ds}_localized_evidence.npz')['evidence']).cuda()
        assert raw.shape==(len(ids),80)
        exact50=native.mean(1).topk(min(50,len(ids)),dim=-1).indices
        shortlist=native.gather(2,exact50[:,None].expand(-1,2,-1))
        oldeligible=np.array([bool(p) for p in phrases]);oldR=np.flatnonzero(oldeligible);oldRt=torch.tensor(oldR,device='cuda')
        phrase_e=torch.zeros(n,exact50.shape[1],device='cuda')
        denied=tf['denied'].cuda()
        for s in range(0,len(oldR),512):
            ii=oldR[s:s+512];idx=exact50[ii];pidx=torch.tensor([phrase_lookup[phrases[i]] for i in ii],device='cuda')
            phrase_e[ii]=(gallery[idx]*denied[pidx][:,None]).sum(-1)
        cv=oldcv[(oldcv.dataset==label)&(oldcv.form=='amplified')];assert len(cv)==1
        lambdas=json.loads(cv.iloc[0].cv_lambdas);mus=[];sds=[]
        for fold in range(5):
            train=torch.tensor(folds[oldR]!=fold,device='cuda');a=shortlist[oldRt][train]
            mu=torch.stack([a[:,v].contiguous().mean() for v in range(2)]);sd=torch.stack([a[:,v].contiguous().std().clamp_min(1e-6) for v in range(2)])
            mus.append(mu);sds.append(sd)
            legacy_params.append(dict(backbone=bb,dataset=ds,fold=fold,lambda_=lambdas[fold],mu=mu.cpu().tolist(),sd=sd.cpu().tolist(),saved_answer_selected_weight=True))
        saved={m:{p:dict(above=[],ties=[]) for p in POLICIES} for m in METHODS}
        qdf=pd.DataFrame(dict(query=np.arange(n),target=targets,group=groups,caption=caps['R-Neg'],route=kinds,
            denied_objects=[';'.join(g.b.NAMES[o] for o in nn) for nn in negative],legacy_phrase_resolved=oldeligible))
        targetlocal=[];inside50=[];eligible=[];top_saved={m:[] for m in METHODS}
        for start in range(0,n,128):
            stop=min(start+128,n);base=native[start:stop];t=tt[start:stop]
            changed={'affirmative_k2':base};legacy=base.clone()
            for fold in range(5):
                val=np.flatnonzero((folds[start:stop]==fold)&oldeligible[start:stop])
                if not len(val):continue
                ii=val+start;corrected=shortlist[ii]+float(lambdas[fold])*(historical_c-phrase_e[ii])[:,None]*torch.sigmoid((shortlist[ii]-mus[fold][None,:,None])/sds[fold][None,:,None])
                legacy[val]=legacy[val].scatter(2,exact50[ii,None].expand(-1,2,-1),corrected)
            changed['paper_signed_replay']=legacy
            for prefix,ref in [('mcq_gate',mcqref),('global_gate',globalref)]:
                for scope in ['top50','full']:
                    value,audit=localized_correct(base,kinds[start:stop],negative[start:stop],raw,source,ref,scope)
                    changed[prefix+'_'+scope]=value
                    if prefix=='mcq_gate' and scope=='top50':
                        eligible.extend(audit['eligible'].cpu().tolist());inside50.extend(audit['inside'].gather(-1,t[:,None]).squeeze(-1).cpu().tolist())
                        targetlocal.extend(audit['evidence'].gather(-1,t[:,None]).squeeze(-1).cpu().tolist())
            for method,values in changed.items():
                for policy in POLICIES:
                    a,ties=fusion_stats(values,t,policy);saved[method][policy]['above'].extend(a);saved[method][policy]['ties'].extend(ties)
                # Save neutral fused top10 only; primary accuracy uses above/ties,
                # so arbitrary ordering within these displayed ties has no effect.
                ranks=(g.midranks(values[:,0])+g.midranks(values[:,1]))/2
                top_saved[method].append(ranks.argsort(dim=-1,stable=True)[:,:10].cpu().numpy())
            if start%8192==0:print(bb,ds,'scored',stop,'/',n,flush=True)
        qdf['eligible_new']=eligible;qdf['target_in_top50']=inside50;qdf['target_local_evidence']=targetlocal
        for method in METHODS:
            for policy in POLICIES:
                a=np.array(saved[method][policy]['above']);ties=np.array(saved[method][policy]['ties'])
                qdf[method+'_'+policy+'_above']=a;qdf[method+'_'+policy+'_ties']=ties
                basea=saved['affirmative_k2'][policy]['above'];baset=saved['affirmative_k2'][policy]['ties'];inactive=~np.asarray(eligible)
                if method not in ['affirmative_k2','paper_signed_replay']:
                    np.testing.assert_array_equal(a[inactive],np.asarray(basea)[inactive]);np.testing.assert_array_equal(ties[inactive],np.asarray(baset)[inactive])
                row=dict(backbone=bb,dataset=ds,checkpoint='scratch',method=method,policy=policy,n=n,gallery=len(ids))
                for k in [1,5,10]:
                    row['R'+str(k)]=100*recall(*original_stats[policy],k,policy).mean()
                    row['RNeg'+str(k)]=100*recall(a,ties,k,policy).mean()
                records.append(row);print(row,flush=True)
            np.savez_compressed(dest/f'{ds}_{method}_neutral_top10.npz',ids=np.concatenate(top_saved[method]),targets=targets)
        # Baseline and legacy replay checks against paper's actual source metrics.
        expected=oldpaper[oldpaper.dataset==label].iloc[0];original_old=oldorig[oldorig.dataset==label].iloc[0]
        for method,columns in [('affirmative_k2',('R1_base_negated','R5_base_negated')),('paper_signed_replay',('R1_corrected_negated','R5_corrected_negated'))]:
            result=[r for r in records if r['dataset']==ds and r['method']==method and r['policy']=='paper_ordinal'][0]
            err={f'RNeg{k}':result[f'RNeg{k}']-float(expected[col]) for k,col in zip([1,5],columns)}
            err.update({f'R{k}':result[f'R{k}']-float(original_old[f'R{k}_original']) for k in [1,5]})
            checks.append(dict(backbone=bb,dataset=ds,method=method,paper_source_metric_delta=err,exact=all(abs(v)<1e-8 for v in err.values())))
            print('PAPER REPLAY',checks[-1],flush=True)
        qdf.to_csv(dest/f'{ds}_queries.csv',index=False)
        deltas=[];cirows=[]
        for method in METHODS[1:]:
            for policy in POLICIES:
                for k in [1,5,10]:
                    values=recall(saved[method][policy]['above'],saved[method][policy]['ties'],k,policy)
                    before=recall(saved['affirmative_k2'][policy]['above'],saved['affirmative_k2'][policy]['ties'],k,policy)
                    deltas.append(values-before);cirows.append(dict(backbone=bb,dataset=ds,method=method,policy=policy,k=k,reference='affirmative_k2',delta=100*(values-before).mean()))
        ci=paired_intervals(deltas,groups)
        for j,row in enumerate(cirows):row.update(ci_low=ci[0,j],ci_high=ci[1,j]);interval_rows.append(row)
        coverage.append(dict(backbone=bb,dataset=ds,n=n,legacy_resolved=int(oldeligible.sum()),new_resolved=int(np.sum(eligible)),
            resolved_target_above_boundary=100*np.mean((np.asarray(targetlocal)>source['threshold'])[eligible]),
            resolved_target_in_top50=100*np.mean(np.asarray(inside50)[eligible])))
        pd.DataFrame(records).to_csv(dest/'results.csv',index=False);pd.DataFrame(interval_rows).to_csv(dest/'paired_intervals.csv',index=False)
        pd.DataFrame(coverage).to_csv(dest/'coverage.csv',index=False);(dest/'PAPER_REPLAY.json').write_text(json.dumps(checks,indent=2))
        (dest/'historical_parameters.json').write_text(json.dumps(legacy_params,indent=2))
        del native,gallery,raw,denied,shortlist,exact50,phrase_e
        torch.cuda.empty_cache()
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==manuscript_hashes[p.name] for p in manuscripts)
    (dest/'RUN_MANIFEST.json').write_text(json.dumps(dict(manuscript_sha256=manuscript_hashes,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        new_fitting=False,new_image_encoding=False,historical_weights_replayed_not_selected=True),indent=2))
    (dest/'COMPLETE').write_text('Both datasets/protocols, six methods/two tie policies evaluated; preserve explicit paper replay deltas, no new fitting or manuscript changes.\n')

if __name__=='__main__':main()
