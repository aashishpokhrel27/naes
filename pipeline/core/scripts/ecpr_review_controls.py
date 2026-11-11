"""Frozen NAES reviewer controls: visual reliance, verified-false distractors, components.

No labels fit scoring parameters. Labels only identify the protected correct option
and evaluate predictions. Annotated present objects justify false negated distractors;
original correct-caption truth is inherited, not newly adjudicated. All-order audit
uses production stable ordinal fusion. Image controls shuffle UNIQUE images, not rows.
"""
import argparse, copy, hashlib, itertools, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import contextual_step1_eval as b
from standalone_bare_ecpr_eval import annotation_objects
from presence_calibration_factorial import clip_model
from step2_exclusion_eval import _wrap, A_TEMPLATES_EXT
sys.path.insert(0, str(b.ROOT))
from final_results.bare_ecpr import correct_bare_ecpr
sys.path.insert(0, str(b.ROOT/'negsplit'))
from negsplit import load_negsplit, parse_captions
EPS=1e-6
PERMS=[np.array(p) for p in itertools.permutations(range(4))]


def metadata(rows):
    n=len(rows)//4
    kinds=np.array([r['caption_type'] for r in rows]).reshape(n,4)
    pos=[b.categories(r['negsplit']['affirmed']) if r['caption_type']!='pure_negative' else () for r in rows]
    neg=[b.categories(r['negsplit']['negated']) if r['caption_type']!='positive_only' else () for r in rows]
    return kinds,[pos[i:i+4] for i in range(0,len(pos),4)],[neg[i:i+4] for i in range(0,len(neg),4)]


def score(native, kinds, pos, neg, objects, boundary, variant='current'):
    out=native.copy()
    for q in range(len(native)):
        a=native[q];obj=objects[q];t=kinds[q];p=pos[q];nn=neg[q]
        if variant=='standalone':
            for j in range(4):
                if t[j]=='pure_negative':
                    out[q,:,j]=correct_bare_ecpr(a[:,j:j+1],[t[j]],[p[j]],[nn[j]],dict(enumerate(obj)),boundary)[0][:,0]
            continue
        baseline,routes=correct_bare_ecpr(a,t,p,nn,dict(enumerate(obj)),boundary)
        out[q]=baseline
        if variant=='current':continue
        ids=sorted({k for g in p+nn for k in g})
        if len(ids)<2:continue
        h=float(obj[ids].mean())
        if variant=='fixed_external_center':h=boundary
        elif variant=='uncentered_support':h=0.
        elif variant=='denied_reference_only':
            refs=sorted({k for g in nn for k in g})
            if not refs:continue
            h=float(obj[refs].mean())
        claims=np.array([np.mean([obj[k]-h for k in pp]+[h-obj[k] for k in n]) if pp or n else 0. for pp,n in zip(p,nn)])
        sd=claims.std()
        if sd<=EPS:continue  # Same information eligibility as production.
        z=(claims-claims.mean())/sd
        target=a.mean(1,keepdims=True)+np.maximum(a.std(1,keepdims=True),EPS)*z
        if variant=='raw_signed_support':target=np.broadcast_to(claims,(2,4))
        elif variant=='unstandardized_native_mapping':target=a.mean(1,keepdims=True)+np.maximum(a.std(1,keepdims=True),EPS)*(claims-claims.mean())
        elif variant=='unit_scale_mapping':target=a.mean(1,keepdims=True)+z
        for j in range(4):
            if routes[j]=='candidate_context':out[q,:,j]=target[:,j]
    mask=kinds!='pure_negative'
    assert np.array_equal(out.transpose(0,2,1)[mask],native.transpose(0,2,1)[mask])
    assert np.isfinite(out).all()
    return out


def encode(texts,model,tok,device):
    unique=list(dict.fromkeys(texts)); chunks=[]
    with torch.inference_mode():
        for i in range(0,len(unique),256):
            feat=F.normalize(model.encode_text(tok(unique[i:i+256]).to(device)).float(),dim=-1)
            chunks.append(feat.cpu())
    bank=torch.cat(chunks);lookup={t:i for i,t in enumerate(unique)}
    return bank[[lookup[t] for t in texts]]


def native_texts(rows):
    text=[]
    for r in rows:
        if r['caption_type']=='hybrid':
            a=r['negsplit']['affirmed'];text.extend([_wrap(a,t) for t in A_TEMPLATES_EXT[:2]])
        else:text.extend([r['caption'],r['caption']])
    # Original MCQ encode_texts substitutes a period for empty extracted spans.
    return [t if t else '.' for t in text]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',choices=['coco','voc'],required=True)
    ap.add_argument('--device',default='cuda');ap.add_argument('--seeds',type=int,nargs='+',default=[11,23,37,53,71])
    ap.add_argument('--out-dir')
    ap.add_argument('--boundary-override',type=float,default=None,
                    help='use this CLIP boundary instead of the cached standalone_bare_ecpr/calibration.json value')
    ap.add_argument('--force-recompute',action='store_true',
                    help='ignore native_text_features.pt cache and re-encode text with CLIP fresh, overwriting it')
    args=ap.parse_args();ds=args.dataset
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('GPU requested but unavailable')
    torch.set_num_threads(4)
    out=Path(args.out_dir) if args.out_dir else b.ISSUE/f'outputs/ecpr_review_controls/{ds}'
    out.mkdir(parents=True,exist_ok=True)
    (out/'COMPLETE').unlink(missing_ok=True)
    d=torch.load(b.ISSUE/f'outputs/step2_exclusion/{ds}_score_inputs.pt',weights_only=True)
    rows=d['rows'];n=len(rows)//4;assert len(rows)%4==0
    native=d['views'].numpy().reshape(2,n,4).transpose(1,0,2)
    gt=np.array([r['correct_answer'] for r in rows[::4]])
    types=np.array([r['correct_answer_template'] for r in rows[::4]])
    paths=sorted({r['image_path'] for r in rows});lookup={p:i for i,p in enumerate(paths)}
    qi=np.array([lookup[r['image_path']] for r in rows[::4]])
    key={'coco':'c26576e2698b','voc':'4937dd29a65e'}[ds]
    images=torch.load(b.ISSUE/f'scripts/cache_{ds}_original/pooled_{key}.pt',weights_only=True).float()
    assert len(images)==len(paths)
    concepts=torch.load(b.ISSUE/'outputs/presence_calibration_factorial/concept_features.pt',weights_only=True)
    all_objects=(images@concepts.T).numpy();objects=all_objects[qi]
    boundary=args.boundary_override if args.boundary_override is not None else json.loads((b.ISSUE/'outputs/standalone_bare_ecpr/calibration.json').read_text())['global_clip_saved_logistic']['threshold']
    kinds,pos,neg=metadata(rows)
    masks={'full':np.ones(n,bool)}
    for fold in range(5):
        split=json.loads((b.ROOT/f'coco_detector_correction/{ds}_mcq_kfold_5/fold{fold}.json').read_text())
        mask=np.ones(n,bool);mask[split['val_row_idx']]=False
        assert not set(qi[mask])&set(qi[~mask]);masks[f'fold{fold}_test']=mask
    results=[]
    base_views=score(native,kinds,pos,neg,objects,boundary)
    base_pred=b.rank_predict(base_views)
    def record(experiment,variant,views,seed=-1,eligible=None,reference=None):
        pred=b.rank_predict(views)
        oks=np.stack([p[b.rank_predict(views[:,:,p])]==gt for p in PERMS])
        sel=np.ones(n,bool) if eligible is None else eligible
        ref=base_pred if reference is None else b.rank_predict(reference)
        np.savez_compressed(out/f'{experiment}_{variant}_seed{seed}.npz',pred=pred,gt=gt,eligible=sel,
                            uniform_correct=oks.mean(0),all_order_correct=oks.all(0))
        for population,mask in masks.items():
            use=mask&sel
            if not use.any():continue
            rec=dict(dataset=ds,experiment=experiment,variant=variant,seed=seed,population=population,
                     questions=int(use.sum()),accuracy=100*(pred[use]==gt[use]).mean(),
                     uniform_order_accuracy=100*oks[:,use].mean(),all_order_accuracy=100*oks[:,use].all(0).mean(),
                     prediction_change_pct=100*(pred[use]!=ref[use]).mean(),
                     rescues=int(((pred==gt)&(ref!=gt)&use).sum()),harms=int(((pred!=gt)&(ref==gt)&use).sum()))
            for typ in ['positive','negative','hybrid']:
                z=use&(types==typ);rec[typ+'_accuracy']=100*(pred[z]==gt[z]).mean() if z.any() else float('nan')
                rec[typ+'_uniform_order_accuracy']=100*oks[:,z].mean() if z.any() else float('nan')
            results.append(rec)
        b.write(out/'metrics.csv',results)
        print(ds,experiment,variant,seed,results[-6] if len(results)>=6 else results[-1],flush=True)
    record('baseline','current',base_views)
    prior=json.loads((b.ISSUE/'outputs/combined_bare_ecpr/metadata.json').read_text())
    # Compare numeric aggregate to recorded current router (not pool-only historical reference).
    import csv
    reference=list(csv.DictReader((b.ISSUE/'outputs/combined_bare_ecpr/metrics.csv').open()))
    expected=next(float(r['accuracy']) for r in reference if r['dataset']==ds and r['method']=='combined_bare_ecpr' and r['population']=='full')
    if args.boundary_override is None:
        assert abs(100*(base_pred==gt).mean()-expected)<1e-7
    else:
        print(f'[boundary override={args.boundary_override}] baseline acc={100*(base_pred==gt).mean():.4f} vs cached paper-boundary ref={expected:.4f} (mismatch expected)',flush=True)
    for variant in ['standalone','fixed_external_center','uncentered_support','denied_reference_only',
                    'raw_signed_support','unstandardized_native_mapping','unit_scale_mapping']:
        record('components',variant,score(native,kinds,pos,neg,objects,boundary,variant))
    print('Loading matched CLIP for GPU text inference',flush=True)
    model,_,tok=clip_model(args.device)
    texts=native_texts(rows);cache=out/'native_text_features.pt'
    text_hash=hashlib.sha256(json.dumps(texts).encode()).hexdigest()
    saved=torch.load(cache,weights_only=True) if (cache.exists() and not args.force_recompute) else None
    if saved is not None and saved['text_hash']==text_hash:
        features=saved['features']
    else:
        features=encode(texts,model,tok,args.device).reshape(n,4,2,-1).permute(0,2,1,3).contiguous()
        torch.save(dict(features=features,text_hash=text_hash),cache)
    reconstructed=(features*images[qi,None,None,:]).sum(-1).numpy()
    error=float(np.max(np.abs(reconstructed-native)))
    print('Native feature reconstruction max absolute delta',error,flush=True)
    if error>0.003:raise RuntimeError('Native text construction does not match original score cache')
    record('baseline','native_feature_replay',score(reconstructed,kinds,pos,neg,objects,boundary))
    raw_text=encode([r['caption'] for r in rows],model,tok,args.device).reshape(n,4,-1)
    raw=(raw_text*images[qi,None,:]).sum(-1).numpy()
    record('baseline','plain_clip',np.stack([raw,raw],axis=1))
    # Templated CLIP: full (undecomposed) caption, same 2-view template fusion the
    # pipeline's own affirmative-remainder scoring uses (A_TEMPLATES_EXT[:2] = "{}",
    # "a photo of {}"), so the gap to plain_clip isolates template ensembling alone,
    # and the gap to the full method isolates decomposition + NAES.
    raw_text_t1=encode([_wrap(r['caption'],A_TEMPLATES_EXT[1]) for r in rows],model,tok,args.device).reshape(n,4,-1)
    raw_t1=(raw_text_t1*images[qi,None,:]).sum(-1).numpy()
    record('baseline','templated_clip',np.stack([raw,raw_t1],axis=1))
    for seed in args.seeds:
        rng=np.random.default_rng(seed);order=rng.permutation(len(paths));donor=np.empty(len(paths),int)
        donor[order]=np.roll(order,1);assert (donor!=np.arange(len(paths))).all()
        np.save(out/f'image_donor_seed{seed}.npy',donor)
        shuffled_native=(features*images[donor[qi],None,None,:]).sum(-1).numpy()
        shuffled_objects=all_objects[donor[qi]]
        record('visual','shuffle_all',score(shuffled_native,kinds,pos,neg,shuffled_objects,boundary),seed)
        record('visual','shuffle_objects_only',score(native,kinds,pos,neg,shuffled_objects,boundary),seed)
        record('visual','shuffle_native_only',score(shuffled_native,kinds,pos,neg,objects,boundary),seed)
        shuffled_raw=(raw_text*images[donor[qi],None,:]).sum(-1).numpy()
        record('visual','shuffle_plain_clip',np.stack([shuffled_raw]*2,axis=1),seed)
        shuffled_raw_t1=(raw_text_t1*images[donor[qi],None,:]).sum(-1).numpy()
        record('visual','shuffle_templated_clip',np.stack([shuffled_raw,shuffled_raw_t1],axis=1),seed)
    zero_native=np.zeros_like(native);zero_objects=np.zeros_like(objects)
    record('visual','no_image_zero',score(zero_native,kinds,pos,neg,zero_objects,boundary))
    # A separate image-independent prior, not a query-specific image signal.
    avg_image=images.mean(0);prior_native=(features*avg_image).sum(-1).numpy()
    prior_objects=np.broadcast_to(all_objects.mean(0),objects.shape)
    record('visual','no_image_gallery_prior',score(prior_native,kinds,pos,neg,prior_objects,boundary))
    record('visual','equalized_objects_native_image_retained',score(native,kinds,pos,neg,zero_objects,boundary))
    print('Building annotation-verified false distractors',flush=True)
    annotations=annotation_objects(ds,paths)
    parser,ptok=load_negsplit(str(b.ROOT/'negsplit/checkpoints/scratch-v2'),device=args.device)
    changes=[]
    for family in ['negation_present_object','hybrid_present_objects']:
        rr=copy.deepcopy(rows);eligible=np.zeros(n,bool);changed=[]
        for q in range(n):
            truth=annotations[qi[q]]
            if truth is None:continue
            present=[b.NAMEIDX[x] for x in truth if x in b.NAMEIDX]
            present=sorted(present,key=lambda k:(-float(objects[q,k]),b.NAMES[k]))
            need=1 if family=='negation_present_object' else 2
            if len(present)<need:continue
            for denied in present:
                if family=='negation_present_object':text=f'No {b.NAMES[denied]} is present in this image.'
                else:
                    affirmed=next(k for k in present if k!=denied)
                    text=f'This image features a {b.NAMES[affirmed]}, but no {b.NAMES[denied]} is present.'
                if text not in [r['caption'] for r in rows[q*4:q*4+4]]:break
            else:continue
            # Prefer replacing a same-structure wrong option; never replace the answer.
            target_type='pure_negative' if family=='negation_present_object' else 'hybrid'
            wrong=[j for j in range(4) if j!=gt[q]]
            j=min(wrong,key=lambda j:(kinds[q,j]!=target_type,j))
            i=q*4+j;changed.append(i);eligible[q]=True;rr[i]['caption']=text
            changes.append(dict(dataset=ds,family=family,row_idx=q,cap_idx=j,correct_answer=int(gt[q]),
                old_caption=rows[i]['caption'],new_caption=text,denied_object=b.NAMES[denied],
                truth_basis='denied category has an annotated instance; correct caption unchanged',image_path=paths[qi[q]]))
        assert eligible.any()
        captions=[rr[i]['caption'] for i in changed];unique=list(dict.fromkeys(captions))
        with torch.inference_mode():parsed=parse_captions(unique,parser,ptok,device=args.device)
        parses=dict(zip(unique,parsed))
        for i in changed:
            r=rr[i];r['negsplit']=parses[r['caption']]
            r['caption_type']={'bare':'pure_negative','hybrid':'hybrid','positive':'positive_only'}[r['negsplit']['route']]
        mf=encode(native_texts([rr[i] for i in changed]),model,tok,args.device).reshape(len(changed),2,-1)
        modified=native.copy()
        for k,i in enumerate(changed):modified[i//4,:,i%4]=(mf[k]*images[qi[i//4]]).sum(-1).numpy()
        kt,pp,nn=metadata(rr)
        for variant in ['current','standalone']:
            original=base_views if variant=='current' else score(native,kinds,pos,neg,objects,boundary,'standalone')
            record('pool',family+'_'+variant,score(modified,kt,pp,nn,objects,boundary,variant),eligible=eligible,reference=original)
            record('pool',family+'_matched_original_'+variant,original,eligible=eligible,reference=original)
        raw_mod=raw.copy();fresh=encode(captions,model,tok,args.device)
        for k,i in enumerate(changed):raw_mod[i//4,i%4]=(fresh[k]*images[qi[i//4]]).sum().item()
        record('pool',family+'_plain_clip',np.stack([raw_mod]*2,axis=1),eligible=eligible,reference=np.stack([raw]*2,axis=1))
        b.write(out/f'{family}_routes.csv',[dict(row_idx=i//4,cap_idx=i%4,route=rr[i]['caption_type'],
              recognized_denied='|'.join(b.NAMES[k] for k in b.categories(rr[i]['negsplit']['negated']))) for i in changed])
    b.write(out/'distractor_changes.csv',changes)
    metadata_record=dict(dataset=ds,seeds=args.seeds,boundary=boundary,device=args.device,
        gpu=torch.cuda.get_device_name() if args.device=='cuda' else '',native_reconstruction_max_abs_error=error,
        questions=n,unique_images=len(paths),checkpoint='negsplit/checkpoints/scratch-v2',
        controls='Frozen settings; all 24 option orders; unique-image derangements',
        robustness='False distractors denied annotated-present objects; original answer truth inherited; no absence inferred from omitted annotations',
        scope='Controlled synthetic distractors; not adjudicated broad natural distractor robustness',
        component_selection='Fixed architecture ablations; no selection from test labels',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'metadata.json').write_text(json.dumps(metadata_record,indent=2)+'\n')
    (out/'COMPLETE').write_text('All three reviewer experiment families completed.\n')
    print('COMPLETE',ds,out,flush=True)

if __name__=='__main__':main()
