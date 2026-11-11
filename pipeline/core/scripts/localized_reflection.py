"""Fixed crop evidence + image-relative reference, externally calibrated on CC3M."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import contextual_step1_eval as b
import presence_calibration_factorial as pcf
from ecpr_review_controls import encode
from mcq_held_out_minimal import resolve
from object_specific_c import legacy_hybrid, binary_metrics, interval
from contextual_step1_eval import rank_predict
ROOT=pcf.ISSUE/'outputs/localized_reflection'
SIGNALS=['global','crop_max','centered_crop_max']
LAYOUT='whole_plus_nonoverlapping_2x2_and_3x3_v1'


def crops(image):
    w,h=image.size
    out=[image]
    for grid in [2,3]:
        for y in range(grid):
            for x in range(grid):
                out.append(image.crop((round(x*w/grid),round(y*h/grid),round((x+1)*w/grid),round((y+1)*h/grid))))
    assert len(out)==14
    return out


class CropDataset(Dataset):
    def __init__(self,paths,prep):self.paths=paths;self.prep=prep
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):
        with Image.open(self.paths[i]) as raw:
            image=raw.convert('RGB')
            return torch.stack([self.prep(crop) for crop in crops(image)])


def worker_init(_):torch.set_num_threads(1)


def image_evidence(paths,model,prep,concepts,cache,backbone,workers):
    paths=[str(Path(p).resolve()) for p in paths]
    fingerprint=hashlib.sha256(json.dumps(dict(paths=paths,layout=LAYOUT,backbone=backbone,
        concepts_sha256=hashlib.sha256(concepts.cpu().numpy().tobytes()).hexdigest())).encode()).hexdigest()
    if cache.exists():
        saved=torch.load(cache,map_location='cpu',weights_only=False)
        assert saved['fingerprint']==fingerprint,'Cache protocol/path mismatch'
        return saved['evidence']
    ds=CropDataset(paths,prep)
    loader=DataLoader(ds,batch_size=8,num_workers=workers,pin_memory=True,
                      worker_init_fn=worker_init,persistent_workers=workers>0)
    bank=concepts.cuda();results={name:[] for name in SIGNALS};started=time.monotonic();done=0
    with torch.inference_mode():
        for batch in loader:
            batch=batch.flatten(0,1);encoded=[]
            for start in range(0,len(batch),64):
                f=F.normalize(model.encode_image(batch[start:start+64].cuda(non_blocking=True)).float(),dim=-1)
                encoded.append((f@bank.T).cpu())
            sim=torch.cat(encoded).numpy().reshape(-1,14,len(b.NAMES))
            results['global'].append(sim[:,0,:])
            results['crop_max'].append(sim.max(axis=1))
            results['centered_crop_max'].append((sim-np.median(sim,axis=-1,keepdims=True)).max(axis=1))
            done+=len(sim)
            if done%400==0 or done==len(paths):
                print(cache.stem,done,'/',len(paths),'elapsed',round(time.monotonic()-started,1),flush=True)
    evidence={k:np.concatenate(v) for k,v in results.items()}
    assert all(v.shape==(len(paths),80) and np.isfinite(v).all() for v in evidence.values())
    cache.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(fingerprint=fingerprint,paths=paths,layout=LAYOUT,evidence=evidence),cache)
    return evidence


def external(backbone,model,prep,concepts,out,workers):
    src=pcf.ISSUE/('outputs/cc3m_presence_calibration' if backbone=='openai' else 'outputs/laion2b/cc3m_presence_calibration')
    d=pd.read_csv(src/'external_scores.csv');paths=sorted(d.image_path.unique());lookup={p:i for i,p in enumerate(paths)}
    cal=d.split.to_numpy()=='calibration';ev=~cal
    assert not set(d.loc[cal,'image_path'])&set(d.loc[ev,'image_path'])
    # Detect encoder/preprocessing mismatches before the full crop pass.
    probe=d.iloc[:16]
    with torch.inference_mode():
        pixels=[]
        for p in probe.image_path:
            with Image.open(p) as im:pixels.append(prep(im.convert('RGB')))
        f=F.normalize(model.encode_image(torch.stack(pixels).cuda()).float(),dim=-1).cpu()
        values=(f*concepts[[b.NAMEIDX[o] for o in probe.object]]).sum(-1).numpy()
    matched=np.allclose(values,probe.global_clip.to_numpy(),atol=2e-5,rtol=1e-5)
    audit=dict(saved_evidence_matches_current_encoder=bool(matched),
               current_max_abs_error=float(np.max(np.abs(values-probe.global_clip.to_numpy()))))
    if not matched:
        assert backbone=='openai','Unexpected encoder mismatch on LAION'
        old_model,old_prep,old_tok=pcf.clip_model('cuda')
        old_concepts=encode(['a photo of a '+name for name in b.NAMES],old_model,old_tok,'cuda')
        with torch.inference_mode():
            pixels=[]
            for p in probe.image_path:
                with Image.open(p) as im:pixels.append(old_prep(im.convert('RGB')))
            old_f=F.normalize(old_model.encode_image(torch.stack(pixels).cuda()).float(),dim=-1).cpu()
            old_values=(old_f*old_concepts[[b.NAMEIDX[o] for o in probe.object]]).sum(-1).numpy()
        np.testing.assert_allclose(old_values,probe.global_clip.to_numpy(),atol=2e-5,rtol=1e-5)
        audit['legacy_standard_gelu_matches_saved']=True
        audit['legacy_max_abs_error']=float(np.max(np.abs(old_values-probe.global_clip.to_numpy())))
        del old_model
        torch.cuda.empty_cache()
        print('Confirmed saved CC3M scores use legacy GELU; refitting current QuickGELU and adding recalibrated_global control',flush=True)
    else:print('External whole-image preflight matched saved scores',flush=True)
    (out/'ENCODER_AUDIT.json').write_text(json.dumps(audit,indent=2))
    evidence=image_evidence(paths,model,prep,concepts,out/'external_evidence.pt',backbone,workers)
    ii=np.array([lookup[p] for p in d.image_path]);oo=np.array([b.NAMEIDX[o] for o in d.object])
    if matched:
        np.testing.assert_allclose(evidence['global'][ii,oo],d.global_clip.to_numpy(),atol=2e-5,rtol=1e-5)
    stored=json.loads((src/'calibrators.json').read_text())['global_clip'];fits={};metrics=[]
    heldout=d.loc[ev].copy()
    signals=SIGNALS if matched else ['global','recalibrated_global','crop_max','centered_crop_max']
    for signal in signals:
        values=evidence['global' if signal=='recalibrated_global' else signal][ii,oo]
        fresh=pcf.fit_sigmoid(values[cal],d.present.to_numpy()[cal])
        threshold=fresh['mean']-fresh['sd']*fresh['intercept']/fresh['slope']
        assert fresh['slope']>0 and np.isfinite(threshold)
        if signal=='global':
            if matched:assert abs(threshold-stored['threshold'])<1e-5
            fit=dict(stored)
        else:fit=dict(fresh,threshold=float(threshold))
        fit['score_scale']=stored['sd']/fit['sd']
        fits[signal]=fit
        heldout[signal+'_evidence']=values[ev]
        decision=values[ev]>=fit['threshold'];heldout[signal+'_present']=decision
        group_masks={'all':np.ones(ev.sum(),bool),'seen':heldout.seen_category.to_numpy(dtype=bool),
                     'unseen':~heldout.seen_category.to_numpy(dtype=bool)}
        group_masks.update({'object:'+o:heldout.object.to_numpy()==o for o in sorted(heldout.object.unique())})
        for group,mask in group_masks.items():
            metrics.append(dict(backbone=backbone,signal=signal,group=group,
                **binary_metrics(heldout.present.to_numpy()[mask],decision[mask])))
    (out/'calibrators.json').write_text(json.dumps(fits,indent=2))
    pd.DataFrame(metrics).to_csv(out/'external_metrics.csv',index=False)
    heldout.to_csv(out/'external_predictions.csv',index=False)
    print('EXTERNAL',pd.DataFrame(metrics).query("group=='all'").to_string(index=False),flush=True)
    return fits,set(str(Path(p).resolve()) for p in paths)


def reflect(views,kinds,neg,objects,global_c,fit):
    out=views.copy()
    for q in range(len(views)):
        for j in range(kinds.shape[1]):
            denied=neg[q][j]
            if kinds[q,j]!='pure_negative' or not denied:continue
            if not all(np.isfinite(objects[q,k]) for k in denied):continue
            value=global_c+fit['score_scale']*min(fit['threshold']-objects[q,k] for k in denied)
            out[q,:,j]=value
    return out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--backbone',choices=['openai','laion'],required=True)
    ap.add_argument('--workers',type=int,default=4);args=ap.parse_args()
    assert torch.cuda.is_available();torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    if args.backbone=='openai':from quickgelu_model import clip_model
    else:from laion2b_backbone import clip_model
    model,prep,tok=clip_model('cuda');concepts=encode(['a photo of a '+n for n in b.NAMES],model,tok,'cuda')
    out=ROOT/args.backbone;out.mkdir(parents=True,exist_ok=True)
    protocol=dict(backbone=args.backbone,layout=LAYOUT,n_crops=14,signals=SIGNALS,
        reference='median of fixed 80-concept bank per crop; no candidate pool',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        calibration='existing CC3M calibration split; sigmoid threshold and external SD ratio; no MCQ fitting',
        reflection='c_global + (sd_global/sd_signal)*min(c_signal - evidence_signal)',
        labels='OWL-ViT pseudo labels; not verified visual absence',
        hybrid='no correction, or saved legacy correction replayed without new tuning')
    (out/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
    fits,external_paths=external(args.backbone,model,prep,concepts,out,args.workers)
    protocol['signals']=list(fits)
    protocol['encoder_audit']='ENCODER_AUDIT.json; global retains legacy threshold for baseline, recalibrated_global isolates any encoder-calibration mismatch'
    (out/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
    results=[];cis=[]
    for ds in ['coco','voc']:
        src=pcf.ISSUE/f'outputs/poolfree_research/{args.backbone}_scratch/inputs/{ds}_inputs.pt'
        first=torch.load(src,map_location='cpu',weights_only=False)
        relpaths=sorted(set(first['image_paths']));lookup={p:i for i,p in enumerate(relpaths)}
        physical=[resolve(p,str(pcf.NEAT/'raw_data/images/val2017' if ds=='coco' else pcf.NEAT)) for p in relpaths]
        assert all(Path(p).is_file() for p in physical),'Missing MCQ image'
        assert not external_paths & {str(Path(p).resolve()) for p in physical}
        bank=image_evidence(physical,model,prep,concepts,out/f'{ds}_evidence.pt',args.backbone,args.workers)
        for tag in ['scratch','berttiny']:
            cache=pcf.ISSUE/f'outputs/poolfree_research/{args.backbone}_{tag}/inputs/{ds}_inputs.pt'
            d=torch.load(cache,map_location='cpu',weights_only=False)
            qi=np.array([lookup[p] for p in d['image_paths']]);gt=d['gt'];types=d['types'];kinds=d['kinds'];neg=d['neg']
            np.testing.assert_allclose(bank['global'][qi],d['objects'],atol=2e-5,rtol=1e-5)
            # Keep exact legacy global evidence for baseline replay; audit above checks the new encoder path.
            evidence={signal:(d['objects'] if signal in ['global','recalibrated_global'] else bank[signal][qi]) for signal in fits}
            assert abs(fits['global']['threshold']-d['boundary'])<1e-12
            folder=out/tag;folder.mkdir(exist_ok=True);predictions={};scores={}
            for control,views in [('no_hybrid_correction',d['native']),('legacy_fixed_hybrid',legacy_hybrid(d,args.backbone,tag,ds))]:
                baseline=None
                for signal in fits:
                    final=reflect(views,kinds,neg,evidence[signal],d['boundary'],fits[signal])
                    nonbare=kinds!='pure_negative'
                    np.testing.assert_array_equal(final.transpose(0,2,1)[nonbare],views.transpose(0,2,1)[nonbare])
                    pred=rank_predict(final);key=control+'_'+signal;predictions[key]=pred;scores[key]=final
                    if signal=='global':baseline=pred
                    if signal=='global' and control=='legacy_fixed_hybrid':
                        old=pd.read_csv(pcf.ISSUE/f'outputs/mcq_full_stack/{args.backbone}_{tag}/{ds}_standalone_correction_post_predictions.csv')
                        np.testing.assert_array_equal(pred,old.prediction.to_numpy())
                    row=dict(backbone=args.backbone,checkpoint=tag,dataset=ds,control=control,signal=signal,
                        overall=100*np.mean(pred==gt),rescues=int(((pred==gt)&(baseline!=gt)).sum()),harms=int(((pred!=gt)&(baseline==gt)).sum()))
                    for t in ['positive','negative','hybrid']:
                        mask=types==t;row[t]=100*np.mean(pred[mask]==gt[mask])
                        row[t+'_rescues']=int((mask&(pred==gt)&(baseline!=gt)).sum())
                        row[t+'_harms']=int((mask&(pred!=gt)&(baseline==gt)).sum())
                    results.append(row);print(row,flush=True)
                    if signal!='global':
                        for t in ['all','positive']:
                            mask=np.ones(len(gt),bool) if t=='all' else types==t
                            delta=(pred[mask]==gt[mask]).astype(float)-(baseline[mask]==gt[mask]).astype(float)
                            lo,hi=interval(delta,np.asarray(d['image_paths'])[mask])
                            cis.append(dict(backbone=args.backbone,checkpoint=tag,dataset=ds,control=control,
                                signal=signal,template=t,delta_pp=100*delta.mean(),ci_low=lo,ci_high=hi))
            pd.DataFrame(dict(question_index=np.arange(len(gt)),image_path=d['image_paths'],gt=gt,template=types,**predictions)).to_csv(folder/f'{ds}_predictions.csv',index=False)
            np.savez_compressed(folder/f'{ds}_scores.npz',gt=gt,kinds=kinds,**scores)
            # Persist partial results as each dataset/checkpoint completes.
            pd.DataFrame(results).to_csv(out/'mcq_results.csv',index=False)
            pd.DataFrame(cis).to_csv(out/'paired_intervals.csv',index=False)
    (out/'COMPLETE').write_text('All external/MCQ evidence and invariance checks passed; no MCQ fitting.\n')


if __name__=='__main__':main()
