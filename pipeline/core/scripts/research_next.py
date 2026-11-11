"""Predeclared frozen representation experiments, external presence fits only."""
import argparse,hashlib,itertools,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import contextual_step1_eval as b
import presence_calibration_factorial as pcf
from ecpr_review_controls import encode,metadata,score
from laion2b_mcq_ensemble import texts_for
from mcq_hybrid_pool_backbones import ROUTE
from negsplit import load_negsplit,parse_captions
from order_neutral_eval import metrics,smoke_checks
from research_next_features import OUT,extract,evidence,grounded_vectors
from ktn_paper_control import concept_features,parse_spacy,evaluate as ktn_evaluate
from object_specific_c import interval


def load(backbone):
    if backbone=='openai':from quickgelu_model import clip_model
    else:
        from laion2b_backbone import clip_model,TAG
        assert TAG=='laion2b_s34b_b79k'
    return clip_model('cuda')


def fit_metrics(values,labels):
    values=np.asarray(values);labels=np.asarray(labels,bool)
    fit=pcf.fit_sigmoid(values,labels.astype(float));fit['threshold']=fit['mean']-fit['sd']*fit['intercept']/fit['slope']
    return fit


def binary_metrics(values,labels,fit):
    labels=np.asarray(labels,bool);values=np.asarray(values);pred=values>=fit['threshold']
    rank=pd.Series(values).rank(method='average').to_numpy();n1=int(labels.sum());n0=len(labels)-n1
    auc=(rank[labels].sum()-n1*(n1+1)/2)/(n1*n0) if n1*n0 else np.nan
    prob=1/(1+np.exp(-np.clip(fit['slope']*(values-fit['mean'])/fit['sd']+fit['intercept'],-50,50)))
    tp=(pred&labels).sum();fp=(pred&~labels).sum()
    return dict(n=len(labels),auc=auc,accuracy=100*np.mean(pred==labels),
        presence_precision=100*tp/max(1,tp+fp),presence_recall=100*pred[labels].mean() if n1 else np.nan,
        false_presence=100*pred[~labels].mean() if n0 else np.nan,brier=float(np.mean((prob-labels)**2)))


def calibrated_evidence(raw,fit,reference):
    assert fit['slope']>0 and reference['slope']>0
    scale=reference['sd']*fit['slope']/(reference['slope']*fit['sd'])
    return reference['threshold']+scale*(raw-fit['threshold'])


def external(backbone,features,concepts,model,tok):
    folder=OUT/backbone
    src=b.ISSUE/('outputs/cc3m_presence_calibration' if backbone=='openai' else 'outputs/laion2b/cc3m_presence_calibration')
    frame=pd.read_csv(src/'external_scores.csv');lookup={p:i for i,p in enumerate(features['paths'])}
    ii=np.array([lookup[str(Path(p).resolve())] for p in frame.image_path]);oo=np.array([b.NAMEIDX[o] for o in frame.object])
    cal=frame.split.to_numpy()=='calibration';ev=~cal
    assert not set(frame.loc[cal,'image_path'])&set(frame.loc[ev,'image_path'])
    assert not set(frame.loc[cal,'image_id'])&set(frame.loc[ev,'image_id'])
    bank,locations,neighbors=evidence(features,concepts.numpy());fits={};rows=[]
    records=frame.copy()
    # Fixed-neighbor context validates whether a residual axis distinguishes B,
    # without pretending that neighboring context A is actually present.
    nearest=neighbors[:,0]
    base=['a photo of a '+b.NAMES[i] for i in nearest]
    pair=[a+' and a '+name for a,name in zip(base,b.NAMES)]
    context=F.normalize(encode(pair,model,tok,'cuda')-encode(base,model,tok,'cuda'),dim=-1)
    neutral=F.normalize(encode(['a photo','a picture','an image','a scene'],model,tok,'cuda').mean(0),dim=0)
    centered=F.normalize(concepts-neutral[None],dim=-1)
    bank['axis_context']=features['flip'].numpy()@context.numpy().T
    bank['axis_centered']=features['flip'].numpy()@centered.numpy().T
    for source,values in bank.items():
        x=values[ii,oo];fit=fit_metrics(x[cal],frame.present.to_numpy()[cal]);fits[source]=fit
        records[source]=x
        for group,mask in [('all',ev),('seen',ev&frame.seen_category.to_numpy(dtype=bool)),('unseen',ev&~frame.seen_category.to_numpy(dtype=bool))]:
            rows.append(dict(backbone=backbone,source=source,group=group,positive_slope=bool(fit['slope']>0),**binary_metrics(x[mask],frame.present.to_numpy()[mask],fit)))
    pd.DataFrame(rows).to_csv(folder/'external_metrics.csv',index=False)
    records.to_csv(folder/'external_evidence.csv',index=False)
    (folder/'calibrators.json').write_text(json.dumps(fits,indent=2))
    torch.save(dict(concepts=concepts,centered=centered,context=context,neighbors=neighbors),folder/'concepts.pt')
    return fits,bank


def permutation_audit(native,kinds,pos,neg,objects,boundary):
    ids=np.arange(min(8,len(native)));a=native[ids];t=kinds[ids];p=[pos[i] for i in ids];n=[neg[i] for i in ids];o=objects[ids]
    reference=score(a,t,p,n,o,boundary);maximum=0.
    for perm in itertools.permutations(range(4)):
        perm=np.array(perm);inverse=np.argsort(perm)
        changed=score(a[:,:,perm],t[:,perm],[[v[j] for j in perm] for v in p],[[v[j] for j in perm] for v in n],o,boundary)
        maximum=max(maximum,float(np.max(np.abs(changed[:,:,inverse]-reference))))
    assert maximum<3e-5,maximum
    # Candidate-independent singleton scores are exactly the standalone branch by construction.
    return dict(questions=len(ids),permutations=24,score_permutation_max_error=maximum,
        note='Reruns pool scorer on permuted metadata, not just ranking cached scores; tolerance 3e-5. Primary accuracy still explicitly audits fixed scores.')


def geometry(tf,rows,kinds,concepts,model,tok,axis):
    altered=tf.clone();mask=kinds.ravel()=='hybrid';indices=np.flatnonzero(mask)
    if axis=='centered':
        neutral=F.normalize(encode(['a photo','a picture','an image','a scene'],model,tok,'cuda').mean(0),dim=0)
    views=texts_for(rows,2,'positive');directions=[];eligible=[]
    pairtexts=[];anchor=[]
    for i in indices:
        ids=b.categories(rows[i]['negsplit']['negated'])
        if not ids:continue
        eligible.append(i)
        if axis=='context':
            for v in range(2):
                a=views[2*i+v].rstrip('. ');anchor.append(a);pairtexts.append(a+' and '+ ' and '.join('a '+b.NAMES[z] for z in ids))
        else:directions.append(F.normalize(concepts[list(ids)].mean(0)-neutral,dim=0))
    if eligible:
        if axis=='context':d=F.normalize(encode(pairtexts,model,tok,'cuda')-encode(anchor,model,tok,'cuda'),dim=-1).reshape(-1,2,tf.shape[-1])
        else:d=torch.stack(directions)[:,None,:].expand(-1,2,-1)
        a=tf[eligible];changed=a-2*(a*d).sum(-1,keepdim=True)*d
        changed=torch.where(changed.norm(dim=-1,keepdim=True)>1e-6,F.normalize(changed,dim=-1),a)
        altered[eligible]=changed
    return altered,len(eligible)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--backbone',choices=['openai','laion'],required=True);ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args();smoke_checks();assert torch.cuda.is_available()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    folder=OUT/args.backbone;folder.mkdir(parents=True,exist_ok=True)
    (folder/'COMPLETE').unlink(missing_ok=True)
    model,prep,tok=load(args.backbone)
    for p in model.parameters():p.requires_grad_(False)
    # The first extraction differed only on the final six-image batch. Compare
    # both convolution precision modes directly; do not silently relax replay.
    from PIL import Image
    oldloc=torch.load(b.ISSUE/f'outputs/localized_reflection/{args.backbone}/coco_evidence.pt',weights_only=False,map_location='cpu')
    pooled_path=b.ISSUE/('outputs/professor2_critical/quickgelu/coco_images.pt' if args.backbone=='openai' else 'outputs/laion2b/cache/coco_images.pt')
    oldpooled=torch.load(pooled_path,weights_only=True,map_location='cpu').float()[-6:]
    pixels=torch.stack([prep(Image.open(p).convert('RGB')) for p in oldloc['paths'][-22:]]).cuda()
    precision={}
    with torch.inference_mode():
        for size in [6,8,22]:
            torch.backends.cudnn.allow_tf32=False
            fresh=F.normalize(model.encode_image(pixels[-size:]).float(),dim=-1).cpu()[-6:]
            precision[str(size)]=float((fresh-oldpooled).abs().max())
        padded=torch.cat([pixels[-6:],pixels[-1:].expand(2,-1,-1,-1)])
        fresh=F.normalize(model.encode_image(padded).float(),dim=-1).cpu()[:6]
        precision['padded8']=float((fresh-oldpooled).abs().max())
    torch.backends.cudnn.allow_tf32=False
    (folder/'PRECISION_PREFLIGHT.json').write_text(json.dumps(dict(final_batch_images=6,batch_shape_max_error=precision,
        decision='Compare last-image outputs across batch shapes, disable convolution TF32 and pad partial extraction batches. Historical mismatches must remain explicit.'),indent=2))
    print('PRECISION PREFLIGHT',precision,flush=True)
    # Historical tail differs across every tested batch shape; TF32 is not the
    # established cause. Use fresh matched controls, retaining explicit drift.
    cosine=F.cosine_similarity(fresh,oldpooled)
    assert float(cosine.min())>.9999 and precision['padded8']<.002
    precision_note=json.loads((folder/'PRECISION_PREFLIGHT.json').read_text())
    precision_note.update(historical_replay_exact=False,historical_min_cosine=float(cosine.min()),
        decision='Batch-shape/TF32 changes do not resolve historical six-image drift. Root cause unproven. Keep strict current-model self replay; all new contrasts use fresh matched controls; export history drift separately.')
    (folder/'PRECISION_PREFLIGHT.json').write_text(json.dumps(precision_note,indent=2))
    del oldloc,oldpooled,pixels
    concepts=concept_features(b.NAMES,model,tok,'cuda')
    src=b.ISSUE/('outputs/cc3m_presence_calibration' if args.backbone=='openai' else 'outputs/laion2b/cc3m_presence_calibration')
    extframe=pd.read_csv(src/'external_scores.csv');extpaths=sorted(extframe.image_path.unique())
    ext=extract(extpaths,model,prep,args.backbone,'external',args.workers)
    fits,_=external(args.backbone,ext,concepts,model,tok);reference=fits['global_flip']
    del ext
    results=[];intervals=[];audits=[]
    for ds in ['coco','voc']:
        oldbank=torch.load(b.ISSUE/f'outputs/localized_reflection/{args.backbone}/{ds}_evidence.pt',weights_only=False,map_location='cpu')
        features=extract(oldbank['paths'],model,prep,args.backbone,ds,args.workers)
        assert not set(features['paths'])&set(str(Path(p).resolve()) for p in extpaths)
        raw,locations,neighbors=evidence(features,concepts.numpy())
        np.savez_compressed(folder/f'{ds}_evidence.npz',**raw,**{k+'_argmax':v for k,v in locations.items()})
        single=encode(['a photo of a '+name for name in b.NAMES],model,tok,'cuda')
        replay=(features['original']@single.T).numpy();historical=oldbank['evidence']['global']
        object_error=np.max(np.abs(replay-historical),axis=1)
        drift=dict(dataset=ds,object_max_abs_error=float(object_error.max()),
            objects_outside_strict_tolerance=int((~np.isclose(replay,historical,atol=2e-5,rtol=1e-5)).sum()),
            affected_images=[features['paths'][i] for i in np.flatnonzero(object_error>2e-5)])
        (folder/f'{ds}_historical_drift.json').write_text(json.dumps(drift,indent=2))
        original=torch.load(b.ISSUE/f'outputs/step2_exclusion/{ds}_score_inputs.pt',weights_only=True)['rows']
        captions=[r['caption'] for r in original]
        unique=sorted(set(captions));cache=folder/f'{ds}_spacy_sm.json'
        if cache.exists():spacy_unique=json.loads(cache.read_text())
        else:spacy_unique=dict(zip(unique,parse_spacy(unique)));cache.write_text(json.dumps(spacy_unique))
        spacy_parsed=[spacy_unique[t] for t in captions]
        for tag in ['scratch','berttiny']:
            ns,nt=load_negsplit(str(b.ROOT/f'negsplit/checkpoints/negsplit-{tag}'),device='cuda')
            parsed=parse_captions(captions,ns,nt,device='cuda');del ns,nt
            rows=[dict(r,negsplit=p,caption_type=ROUTE[p['route']]) for r,p in zip(original,parsed)]
            kinds,pos,neg=metadata(rows);n=len(rows)//4
            d=torch.load(b.ISSUE/f'outputs/poolfree_research/{args.backbone}_{tag}/inputs/{ds}_inputs.pt',weights_only=False,map_location='cpu')
            np.testing.assert_array_equal(kinds,d['kinds']);assert pos==d['pos'] and neg==d['neg']
            paths=sorted(set(d['image_paths']));assert len(paths)==len(features['paths'])
            assert all(Path(a).stem==Path(z).stem for a,z in zip(paths,features['paths']))
            lookup={p:i for i,p in enumerate(paths)};qi=np.array([lookup[p] for p in d['image_paths']]);flatqi=np.repeat(qi,4)
            tf=encode(texts_for(rows,2,'positive'),model,tok,'cuda').reshape(n*4,2,-1)
            images=features['flip'][flatqi]
            native=(tf*images[:,None]).sum(-1).reshape(n,4,2).permute(0,2,1).numpy()
            original_native=(tf*features['original'][flatqi,None]).sum(-1).reshape(n,4,2).permute(0,2,1).numpy()
            view_error=float(np.max(np.abs(original_native-d['native'])))
            audits.append(dict(**dict(backbone=args.backbone,checkpoint=tag,dataset=ds),
                historical_native_max_error=view_error,historical_replay_exact=bool(np.allclose(original_native,d['native'],atol=2e-5,rtol=1e-5))))
            gt=d['gt'];types=d['types'];prefix=dict(backbone=args.backbone,checkpoint=tag,dataset=ds)
            outputs={'native_flip_prompts4':native};base_correct=None;predictions={};arrays={}
            mapped={source:calibrated_evidence(values[qi],fits[source],reference) for source,values in raw.items() if fits[source]['slope']>0}
            assert 'crop_centered' in mapped
            for source,values in mapped.items():
                for mode in ['standalone','current']:
                    name=source+('_standalone' if mode=='standalone' else '_pool')
                    outputs[name]=score(native,kinds,pos,neg,values,reference['threshold'],mode)
            for feature_source in ['crops','csa']:
                pp=[p for group in pos for p in group]
                grounded=grounded_vectors(features,flatqi,pp,concepts,float(model.logit_scale.exp()),feature_source)
                relevance=(tf*grounded[:,None]).sum(-1).reshape(n,4,2).permute(0,2,1).numpy()
                outputs['affirm_'+feature_source+'_native']=relevance
                # Same presence source for both affirmative representations isolates the image-side change.
                for mode in ['standalone','current']:
                    outputs['affirm_'+feature_source+('_standalone' if mode=='standalone' else '_pool')]=score(relevance,kinds,pos,neg,mapped['crop_centered'],reference['threshold'],mode)
            for axis in ['centered','context']:
                altered,eligible=geometry(tf,rows,kinds,concepts,model,tok,axis)
                relevance=(altered*images[:,None]).sum(-1).reshape(n,4,2).permute(0,2,1).numpy()
                outputs['geometry_'+axis+'_standalone']=score(relevance,kinds,pos,neg,mapped['crop_centered'],reference['threshold'],'standalone')
                audits.append(dict(**prefix,geometry=axis,eligible=eligible))
            for parser,pp in [('spacy_sm',spacy_parsed),('negsplit',[dict(positive=[b.NAMES[o] for o in p],negative=[b.NAMES[o] for o in z]) for p,z in zip([x for g in pos for x in g],[x for g in neg for x in g])])]:
                scalar,audit=ktn_evaluate(captions,pp,images,model,tok,concepts)
                outputs['KTN_paper_formula_'+parser]=scalar.reshape(n,1,4)
                audits.append(dict(**prefix,ktn_parser=parser,**audit))
            old=np.load(b.ISSUE/f'outputs/research_next/{args.backbone}_{tag}_{ds}_cached_correctness.npz')
            base_correct=old['centered_crop_max_standalone']
            fresh_control,fresh_correct=metrics(outputs['crop_centered_standalone'],gt,types)
            for method,values in outputs.items():
                rec,avg=metrics(values,gt,types);delta=avg-base_correct
                lo,hi=interval(delta,np.asarray(d['image_paths']))
                matched_delta=avg-fresh_correct;ml,mh=interval(matched_delta,np.asarray(d['image_paths']))
                results.append(dict(**prefix,method=method,**rec,change_vs_old_local_standalone=100*delta.mean(),ci_low=lo,ci_high=hi,
                    change_vs_fresh_crop_standalone=100*matched_delta.mean(),matched_ci_low=ml,matched_ci_high=mh))
                arrays[method]=values;predictions[method]=avg
                print(prefix,method,'uniform',round(rec['uniform'],4),'families',round(rec['positive'],2),round(rec['negative'],2),round(rec['hybrid'],2),flush=True)
            audits.append(dict(**prefix,**permutation_audit(native,kinds,pos,neg,mapped['crop_centered'],reference['threshold'])))
            sub=folder/tag;sub.mkdir(exist_ok=True)
            np.savez_compressed(sub/f'{ds}_scores.npz',gt=gt,**arrays)
            np.savez_compressed(sub/f'{ds}_correctness.npz',gt=gt,**predictions)
            (sub/f'{ds}_parsed.json').write_text(json.dumps(parsed))
            pd.DataFrame(results).to_csv(folder/'results.csv',index=False)
            (folder/'audits.json').write_text(json.dumps(audits,indent=2))
    (folder/'PROTOCOL.json').write_text(json.dumps(dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        fixed_plan='../PLAN.md',external_fits_only=True,author_ktn_reproduction=False,backbone=args.backbone),indent=2))
    (folder/'COMPLETE').write_text('Frozen representation matrix completed; replay and numeric score-equivariance checks passed.\n')


if __name__=='__main__':main()
