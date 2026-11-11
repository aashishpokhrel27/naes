"""External annotated presence calibration, transfer, and MCQ composition pilot.

Frozen CLIP and OWL-ViT; image-disjoint external train/test; 40 calibration
categories and 40 unseen categories. No MCQ labels fit any calibration.
Annotation absence is a proxy for visual absence. All probabilities assume
the balanced present/absent sampling prior, not population prevalence.
"""
import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import open_clip
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
ISSUE = ROOT / "cache"
sys.path.insert(0, str(ROOT / "coco_detector_correction"))
from mcq_held_out_minimal import COCO_INSTANCE_CATEGORY_NAMES, NAME_TO_ID, VOC_ALIASES
from step2_exclusion_eval import select

# Override these with environment variables to point at your own copies of
# COCO train2014 (images + annotations) and the VOC2007/MSR-VTT data root,
# instead of editing this file. Defaults match this project's own cluster
# layout and will not exist on another machine.
ANN = Path(os.environ.get('COCO_ANNOTATIONS_DIR', '/cluster/medbow/gscratch/apokhrel/coco_annotations/annotations'))
IMAGES = Path(os.environ.get('COCO_IMAGES_DIR', '/cluster/medbow/gscratch/apokhrel/coco_images/train2014'))
NEAT = Path(os.environ.get('NEAT_DATA_DIR', str(Path.home() / 'Desktop/neat/neat_c/NEAT')))
NAMES = [n for n in COCO_INSTANCE_CATEGORY_NAMES if n not in ('__background__', 'N/A')]


def log(message):
    print(message, flush=True)


def sample_pairs(out, per_state):
    manifest = out / 'manifest.csv'
    if manifest.exists():
        return pd.read_csv(manifest), json.loads((out/'sampling.json').read_text())
    ann = json.loads((ANN/'instances_train2014.json').read_text())
    cats = {c['id']: c['name'] for c in ann['categories']}
    present = defaultdict(set)
    area = defaultdict(float)
    dims = {im['id']: im['width']*im['height'] for im in ann['images']}
    for a in ann['annotations']:
        present[a['image_id']].add(a['category_id'])
        key = (a['image_id'], a['category_id'])
        area[key] = max(area[key], a['area']/dims[a['image_id']])
    mcq_ids = {int(Path(p).stem) for p in pd.read_csv(ROOT/'retrieval/COCO-MCQ.csv').image_path}
    rng = np.random.default_rng(20261002)
    ids = np.array(sorted(set(dims)-mcq_ids))
    rng.shuffle(ids)
    cutoff = len(ids)//2
    pools = {'calibration': ids[:cutoff], 'evaluation': ids[cutoff:]}
    categories = sorted(cats)
    rng.shuffle(categories)
    seen = set(categories[:40])
    records = []
    for split, pool in pools.items():
        for cid in sorted(cats):
            if split=='calibration' and cid not in seen:
                continue
            for label in [0, 1]:
                eligible = [int(i) for i in pool if (cid in present[int(i)])==bool(label)]
                rng.shuffle(eligible)
                selected = 0
                for iid in eligible:
                    path = IMAGES/f'COCO_train2014_{iid:012d}.jpg'
                    if not path.is_file():
                        continue
                    records.append(dict(image_id=iid, image_path=str(path), object=cats[cid],
                                        present=label, split=split, seen_category=cid in seen,
                                        max_relative_area=area.get((iid,cid),0.0)))
                    selected += 1
                    if selected == per_state:
                        break
                if selected != per_state:
                    raise ValueError(f'Insufficient images for {cats[cid]}, split={split}, y={label}')
    d = pd.DataFrame(records)
    assert not set(d[d.split=='calibration'].image_id)&set(d[d.split=='evaluation'].image_id)
    assert not set(d.image_id)&mcq_ids
    meta = {'seed': 20261002, 'per_state': per_state, 'calibration_categories': sorted(cats[c] for c in seen),
            'heldout_categories': sorted(cats[c] for c in cats if c not in seen),
            'absence_definition': 'object category not annotated in image', 'balanced_prior': 0.5}
    d.to_csv(manifest,index=False)
    (out/'sampling.json').write_text(json.dumps(meta,indent=2)+'\n')
    return d, meta


def clip_model(device):
    # Match the original create_model('ViT-B-32', pretrained='openai')
    # configuration exactly; loading OpenAI directly changes the activation.
    weights = open_clip.load_openai_model(str(Path.home()/'.cache/clip/ViT-B-32.pt'),device='cpu')
    model, _, prep = open_clip.create_model_and_transforms('ViT-B-32',pretrained=None,device=device)
    model.load_state_dict(weights.state_dict())
    del weights
    return model.eval(), prep, open_clip.get_tokenizer('ViT-B-32')


def score_external(d, out, device):
    path = out/'external_scores.csv'
    if path.exists():
        return pd.read_csv(path), torch.load(out/'concept_features.pt',weights_only=True)
    model, prep, tok = clip_model(device)
    with torch.no_grad():
        concepts = model.encode_text(tok([f'a photo of a {n}' for n in NAMES]).to(device)).float()
        concepts = F.normalize(concepts,dim=-1)
    paths = sorted(d.image_path.unique())
    index = {p:i for i,p in enumerate(paths)}
    chunks=[]
    for start in range(0,len(paths),64):
        pixels=torch.stack([prep(Image.open(p).convert('RGB')) for p in paths[start:start+64]]).to(device)
        with torch.no_grad():
            f=F.normalize(model.encode_image(pixels).float(),dim=-1)
            chunks.append((f@concepts.T).cpu())
        if start%512==0:
            log(f'CLIP external images {start}/{len(paths)}')
    sims=torch.cat(chunks)
    torch.save(concepts.cpu(),out/'concept_features.pt')
    del model
    if device=='cuda': torch.cuda.empty_cache()
    detector_path=out/'external_detector.pt'
    if detector_path.exists():
        detector=torch.load(detector_path,weights_only=True)
    else:
        from transformers import OwlViTForObjectDetection, OwlViTProcessor
        proc=OwlViTProcessor.from_pretrained('google/owlvit-base-patch32',local_files_only=True)
        det=OwlViTForObjectDetection.from_pretrained('google/owlvit-base-patch32',local_files_only=True).eval().to(device)
        detector=torch.zeros(len(paths),len(NAMES))
        post=getattr(proc,'post_process_grounded_object_detection',None) or proc.post_process_object_detection
        with torch.no_grad():
            for i,p in enumerate(paths):
                image=Image.open(p).convert('RGB')
                inp=proc(text=[NAMES],images=image,return_tensors='pt').to(device)
                result=post(outputs=det(**inp),threshold=0.0,target_sizes=torch.tensor([image.size[::-1]],device=device))[0]
                labels,scores=result['labels'].cpu(),result['scores'].cpu()
                # Match cached MCQ detector: max postprocessed score per class,
                # with score_floor=0.0. OWL-ViT emits one winning label per box.
                for label, score in zip(labels.tolist(),scores.tolist()):
                    detector[i,label]=max(float(detector[i,label]),score)
                if i%100==0: log(f'OWL-ViT external images {i}/{len(paths)}')
        torch.save(detector,detector_path)
        (out/'external_image_paths.json').write_text(json.dumps(paths))
        del det
    name_index={n:i for i,n in enumerate(NAMES)}
    r=[index[p] for p in d.image_path];c=[name_index[n] for n in d.object]
    d=d.copy();d['global_clip']=sims[r,c].numpy();d['grounded_owlvit']=detector[r,c].numpy()
    d.to_csv(path,index=False)
    return d,concepts.cpu()


def fit_sigmoid(x,y):
    x=torch.tensor(x,dtype=torch.float64);y=torch.tensor(y,dtype=torch.float64)
    mean=float(x.mean());sd=max(float(x.std()),1e-6);z=(x-mean)/sd
    slope=torch.tensor(1.,dtype=torch.float64,requires_grad=True)
    intercept=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([slope,intercept],max_iter=100,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad();loss=F.binary_cross_entropy_with_logits(slope*z+intercept,y)+1e-4*slope.square()
        loss.backward();return loss
    opt.step(closure)
    return dict(mean=mean,sd=sd,slope=float(slope.detach()),intercept=float(intercept.detach()))


def probability(x,fit,method):
    if method=='percentile':
        return np.clip((np.asarray(x)-fit['lo'])/max(fit['hi']-fit['lo'],1e-8),0,1)
    z=fit['slope']*(np.asarray(x)-fit['mean'])/fit['sd']+fit['intercept']
    return 1/(1+np.exp(-np.clip(z,-50,50)))


def auc(x,y):
    # Average ranks handle tied detector scores.
    ranks=pd.Series(x).rank(method='average').to_numpy();y=np.asarray(y,dtype=bool)
    n=int(y.sum());m=int((~y).sum())
    return (ranks[y].sum()-n*(n+1)/2)/(n*m) if n and m else float('nan')


def calibrate(d,out):
    fits={};metrics=[]
    train=d[d.split=='calibration'];test=d[d.split=='evaluation']
    for source in ['global_clip','grounded_owlvit']:
        x=train[source].to_numpy();y=train.present.to_numpy()
        fit=fit_sigmoid(x,y);fit['lo'],fit['hi']=np.quantile(x,[.02,.98]).tolist()
        fit['threshold']=fit['mean']-fit['sd']*fit['intercept']/fit['slope']
        fits[source]=fit
        for group,sub in [('all',test),('seen_categories',test[test.seen_category]),('heldout_categories',test[~test.seen_category])]:
            for method in ['percentile','supervised']:
                p=probability(sub[source].to_numpy(),fit,method);labels=sub.present.to_numpy();decision=p>=.5
                metrics.append(dict(source=source,method=method,group=group,n=len(sub),
                                    auroc=auc(sub[source].to_numpy(),labels),accuracy=float((decision==labels).mean()),
                                    brier=float(np.mean((p-labels)**2)),false_absence=float((~decision[labels==1]).mean()),
                                    false_presence=float(decision[labels==0].mean())))
        for name,sub in test.groupby('object'):
            for method in ['percentile','supervised']:
                p=probability(sub[source].to_numpy(),fit,method);y=sub.present.to_numpy()
                metrics.append(dict(source=source,method=method,group='object:'+name,n=len(sub),auroc=auc(sub[source],y),
                                    accuracy=float(((p>=.5)==y).mean()),brier=float(np.mean((p-y)**2)),
                                    false_absence=float((p[y==1]<.5).mean()),false_presence=float((p[y==0]>=.5).mean())))
    (out/'calibrators.json').write_text(json.dumps(fits,indent=2)+'\n')
    pd.DataFrame(metrics).to_csv(out/'external_metrics.csv',index=False)
    return fits


def categories(text):
    text=str(text).lower()
    aliases={n:n for n in NAMES};aliases.update(VOC_ALIASES)
    aliases.update({'people':'person','table':'dining table','plant':'potted plant','phone':'cell phone'})
    hits=[]
    for name,canonical in aliases.items():
        for m in re.finditer(r'\b'+re.escape(name)+r'(?:s)?\b',text):
            hits.append((m.start(),m.end(),canonical))
    chosen=[]
    for start,end,name in sorted(hits,key=lambda h:-(h[1]-h[0])):
        if not any(start<b and end>a for a,b,_ in chosen): chosen.append((start,end,name))
    return sorted({n for _,_,n in chosen})


def oracle_objects(ds,paths):
    if ds=='coco':
        ann=json.loads((ANN/'instances_val2014.json').read_text());names={c['id']:c['name'] for c in ann['categories']}
        present=defaultdict(set);known={im['id'] for im in ann['images']}
        for a in ann['annotations']:present[a['image_id']].add(names[a['category_id']])
        return [present[int(Path(p).stem)] if int(Path(p).stem) in known else None for p in paths]
    result=[]
    for p in paths:
        xml=NEAT/'raw_data/images/VOC2007/Annotations'/f'{Path(p).stem}.xml'
        if not xml.exists(): result.append(None);continue
        annotation_aliases={**VOC_ALIASES,'diningtable':'dining table','pottedplant':'potted plant'}
        result.append({annotation_aliases.get(n.text,n.text) for n in ET.parse(xml).findall('object/name')})
    return result


def mcq(fits,concepts,out):
    stats=[];ambiguities=[];coverage=[]
    for ds,key,csv in [('coco','c26576e2698b',ROOT/'retrieval/COCO-MCQ.csv'),('voc','4937dd29a65e',ROOT/'coco_detector_correction/VOC2007-MCQ.csv')]:
        data=torch.load(ISSUE/f'outputs/step2_exclusion/{ds}_score_inputs.pt',weights_only=True)
        rows,views,pn,evidence=(data[k] for k in ['rows','views','pn','affirmative'])
        paths=sorted(pd.read_csv(csv).image_path.unique());path_index={p:i for i,p in enumerate(paths)}
        cache=ISSUE/f'scripts/cache_{ds}_original'
        pooled=torch.load(cache/f'pooled_{key}.pt',weights_only=True).float()
        det=torch.load(next(cache.glob('detector_conf_owlvit_*.pt')),weights_only=True).numpy()
        global_scores=(pooled@concepts.T).numpy()
        ground_scores=det[:,[NAME_TO_ID[n] for n in NAMES]]
        source_scores={'global_clip':global_scores,'grounded_owlvit':ground_scores}
        object_df=pd.read_csv(ISSUE/f'outputs/{ds}_original/pureneg_scores.csv').set_index(['row_idx','cap_idx'])
        obj=[object_df.loc[(i//4,i%4),'neg_object'] for i in pn]
        name_index={n:i for i,n in enumerate(NAMES)}
        row_images=np.array([path_index[r['image_path']] for r in rows])
        affirmative_sets=[];negative_sets=[]
        for r in rows:
            route=r['caption_type']
            negative=categories(r['negsplit']['negated']) if route!='positive_only' else []
            positive=categories(r['negsplit']['affirmed']) if route!='pure_negative' else []
            affirmative_sets.append(positive);negative_sets.append(negative)
        valid=np.array([bool(a or n) for a,n in zip(affirmative_sets,negative_sets)])
        coverage.append(dict(dataset=ds,candidates=len(rows),resolved_candidates=int(valid.sum()),
                             unresolved_bare_objects=sum(not isinstance(o,str) or o not in name_index for o in obj)))
        oracle=oracle_objects(ds,paths)
        oracle_truth=[]
        for i,(pos,neg) in enumerate(zip(affirmative_sets,negative_sets)):
            present=oracle[row_images[i]]
            oracle_truth.append(None if present is None or not valid[i] else all(n in present for n in pos) and all(n not in present for n in neg))
        gt=np.array([r['correct_answer'] for r in rows[::4]]);types=np.array([r['correct_answer_template'] for r in rows[::4]])
        # Presence scores on original bare candidates must match the legacy run.
        resolved=[k for k,o in enumerate(obj) if isinstance(o,str) and o in name_index]
        delta=np.array([global_scores[row_images[pn[k]],name_index[obj[k]]]-float(evidence[k]) for k in resolved])
        log(f'{ds}: stock CLIP evidence max drift={abs(delta).max():.8f}')
        if abs(delta).max()>1e-5:raise ValueError('CLIP configuration differs from legacy embeddings')
        for q in range(len(gt)):
            truth=oracle_truth[q*4:q*4+4]
            if all(t is not None for t in truth):
                ambiguities.append(dict(dataset=ds,row_idx=q,image_path=rows[q*4]['image_path'],
                                        correct_answer=int(gt[q]),true_choices=json.dumps([i for i,t in enumerate(truth) if t]),
                                        true_choice_n=sum(truth),ground_truth_true=bool(truth[int(gt[q])])))
        for fold in range(5):
            split=json.loads((ROOT/f'coco_detector_correction/{ds}_mcq_kfold_5/fold{fold}.json').read_text())
            val=np.zeros(len(gt),bool);val[split['val_row_idx']]=True;test=~val
            lo,hi=torch.quantile(evidence[torch.tensor(val[np.array(pn)//4])],torch.tensor([.02,.98])).tolist()
            configurations=[]
            legacy=views.clone();legacy[:,pn]=(lo+hi-evidence).clamp(lo,hi)
            _,pred=select(legacy,torch.zeros(len(rows),dtype=torch.bool),'rank_fusion')
            configurations.append(('legacy_global_percentile',pred.numpy()))
            for source,matrix in source_scores.items():
                for method in ['percentile','supervised']:
                    p=probability(matrix,fits[source],method)
                    # Preserve positive/hybrid scoring; common numeric band isolates
                    # evidence/calibration changes without arbitrary detector scale.
                    scores=views.clone();fallback=legacy[:,pn].clone()
                    for k,i in enumerate(pn):
                        if isinstance(obj[k],str) and obj[k] in name_index:
                            scores[:,i]=lo+(hi-lo)*(1-float(p[row_images[i],name_index[obj[k]]]))
                        else:scores[:,i]=fallback[:,k]
                    _,pred=select(scores,torch.zeros(len(rows),dtype=torch.bool),'rank_fusion')
                    configurations.append((f'{source}_{method}_bare_only',pred.numpy()))
                    # Shared proposition scoring: literal conjunction (sum logs)
                    # and length-normalized support (mean logs), both reported.
                    logsum=np.full(len(rows),np.log(.5));logmean=logsum.copy()
                    for i,(pos,neg) in enumerate(zip(affirmative_sets,negative_sets)):
                        terms=[np.log(np.clip(p[row_images[i],name_index[n]],1e-6,1-1e-6)) for n in pos]
                        terms += [np.log(np.clip(1-p[row_images[i],name_index[n]],1e-6,1-1e-6)) for n in neg]
                        if terms:logsum[i]=sum(terms);logmean[i]=np.mean(terms)
                    for composition,values in [('sum',logsum),('mean',logmean)]:
                        configurations.append((f'{source}_{method}_shared_{composition}',values.reshape(-1,4).argmax(1)))
            for variant,pred in configurations:
                ok=pred==gt
                result=dict(dataset=ds,fold=fold,variant=variant,test_n=int(test.sum()),test_acc=100*ok[test].mean())
                for typ in ['positive','hybrid','negative']:
                    mask=test&(types==typ);result[typ+'_acc']=100*ok[mask].mean()
                stats.append(result)
                pd.DataFrame(dict(row_idx=np.arange(len(gt)),is_test=test,ground_truth=gt,prediction=pred,type=types)).to_csv(
                    out/f'{ds}_fold{fold}_{variant}_predictions.csv',index=False)
        log(f'{ds} MCQ complete')
    s=pd.DataFrame(stats);s.to_csv(out/'mcq_per_fold.csv',index=False)
    s.groupby(['dataset','variant'])[['test_acc','positive_acc','hybrid_acc','negative_acc']].agg(['mean','std']).to_csv(out/'mcq_aggregate.csv')
    pd.DataFrame(coverage).to_csv(out/'composition_coverage.csv',index=False)
    pd.DataFrame(ambiguities).to_csv(out/'annotation_truth_audit.csv',index=False)
    log(s.groupby(['dataset','variant']).test_acc.mean().to_string())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--per-state',type=int,default=20)
    ap.add_argument('--replay',action='store_true');args=ap.parse_args()
    torch.set_num_threads(4)
    out=ISSUE/'outputs/presence_calibration_factorial';out.mkdir(parents=True,exist_ok=True)
    device='cuda' if torch.cuda.is_available() else 'cpu';log(f'device={device}')
    d,meta=sample_pairs(out,args.per_state);log(f'External pairs: {len(d)}, unique images: {d.image_id.nunique()}')
    if args.replay:
        d=pd.read_csv(out/'external_scores.csv');concepts=torch.load(out/'concept_features.pt',weights_only=True)
    else:d,concepts=score_external(d,out,device)
    fits=calibrate(d,out)
    log(pd.read_csv(out/'external_metrics.csv').query("group in ['all','seen_categories','heldout_categories']").to_string(index=False))
    mcq(fits,concepts,out)
    log('All experiments complete.')


if __name__=='__main__':main()
