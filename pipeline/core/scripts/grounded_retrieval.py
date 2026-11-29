"""Frozen standalone grounded retrieval transfer: paired original R / augmented R-Neg.

No gallery captions, target indices, or retrieval labels enter feature/scoring code.
Video extension: ground each of four frames, then normalize their mean. Image
CC3M sigmoid parameters transfer unchanged; no video-calibration claim is made.
"""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import contextual_step1_eval as b
from naes_review_controls import encode
from localized_reflection import crops
from presence_calibration_factorial import NEAT
from research_next import load
from research_next_features import OUT as RESEARCH
from laion2b_mcq_ensemble import texts_for
from mcq_hybrid_pool_backbones import ROUTE
from negsplit import load_negsplit, parse_captions
sys.path.insert(0, str(b.ROOT/'retrieval'))
from msrvtt_clip_baseline import extract_frames, resolve_video

OUT = b.ISSUE/'outputs/grounded_retrieval'
VERSION = 'crop14_fp16_perframe_grounding_mean4_v1'
METHODS = ['plain_clip', 'flip_clip', 'global_k2', 'global_localized_reflection',
           'grounded_k2', 'grounded_localized_reflection']


def paired_data(dataset):
    stem = 'COCO' if dataset == 'coco' else 'MSRvtt'
    neg = pd.read_csv(b.ROOT/f'retrieval/{stem}.csv')
    orig = pd.read_csv(b.ROOT/f'retrieval/{stem}-original.csv')
    assert neg.image_id.tolist() == orig.image_id.tolist()
    assert neg.image_id.is_unique
    ids = sorted(neg.image_id.astype(int)) if dataset == 'coco' else neg.image_id.tolist()
    lookup = {v:i for i,v in enumerate(ids)}
    captions = {'R': [], 'R-Neg': []}; targets = []; groups = []
    for i in range(len(neg)):
        nc, oc = ast.literal_eval(neg.captions.iloc[i]), ast.literal_eval(orig.captions.iloc[i])
        assert len(nc) == len(oc)
        iid = int(neg.image_id.iloc[i]) if dataset == 'coco' else neg.image_id.iloc[i]
        captions['R'].extend(map(str, oc)); captions['R-Neg'].extend(map(str, nc))
        targets.extend([lookup[iid]]*len(nc)); groups.extend([str(iid)]*len(nc))
    if dataset == 'coco':
        paths = [str((NEAT/'raw_data/images/val2017'/f'{i:012d}.jpg').resolve()) for i in ids]
    else:
        paths = [str(Path(resolve_video(str(p), str(NEAT/'raw_data/videos/TestVideo'))).resolve()) for p in neg.filepath]
    assert all(Path(p).is_file() for p in paths)
    return captions, np.asarray(targets), np.asarray(groups), ids, paths


class Gallery(Dataset):
    def __init__(self, paths, prep, video): self.paths, self.prep, self.video = paths, prep, video
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        if self.video:
            frames, failed = extract_frames(self.paths[i], 4)
            assert not failed and len(frames) == 4, f'Video decoding failed: {self.paths[i]}'
        else:
            with Image.open(self.paths[i]) as im: frames = [im.convert('RGB')]
        return torch.stack([torch.stack([self.prep(c) for c in crops(im)+[ImageOps.mirror(im)]]) for im in frames])


def extract_gallery(dataset, paths, backbone, model, prep, workers):
    dest = OUT/backbone/f'{dataset}_features.pt'
    fp = hashlib.sha256(json.dumps(dict(paths=paths, backbone=backbone, version=VERSION)).encode()).hexdigest()
    if dest.exists():
        saved = torch.load(dest, weights_only=False, map_location='cpu')
        assert saved['fingerprint'] == fp
        return saved
    # Reuse the identical image vectors already measured in the MCQ study.
    reused = {}; prior_path = RESEARCH/backbone/'coco_features.pt'
    prior = torch.load(prior_path, weights_only=False, map_location='cpu') if dataset == 'coco' else None
    if prior:
        reused = {p:i for i,p in enumerate(prior['paths'])}
    missing = [i for i,p in enumerate(paths) if p not in reused]
    nf = 4 if dataset == 'msrvtt' else 1
    original = torch.empty(len(paths),512); flip = torch.empty_like(original)
    cv = torch.empty(len(paths),nf,14,512,dtype=torch.float16)
    for i,p in enumerate(paths):
        if p in reused:
            j = reused[p]; original[i] = prior['original'][j]; flip[i] = prior['flip'][j]; cv[i,0] = prior['crops'][j]
    del prior
    loader = DataLoader(Gallery([paths[i] for i in missing],prep,nf==4),batch_size=2 if nf==4 else 8,
                        num_workers=workers,pin_memory=True)
    done = 0; start = time.monotonic()
    with torch.inference_mode():
        for pixels in loader:
            n = len(pixels); pixels = pixels.flatten(0,1)
            # Fixed eight-frame feature batches match the existing image study.
            actual = len(pixels)
            if actual < 8: pixels = torch.cat([pixels,pixels[-1:].expand(8-actual,-1,-1,-1,-1)])
            pixels = pixels.cuda(non_blocking=True)
            whole = F.normalize(model.encode_image(pixels[:,0]).float(),dim=-1)
            rest = []; flat = pixels[:,1:].flatten(0,1)
            for s in range(0,len(flat),64): rest.append(F.normalize(model.encode_image(flat[s:s+64]).float(),dim=-1))
            rest = torch.cat(rest).reshape(len(pixels),14,-1)
            crop = torch.cat([whole[:,None],rest[:,:13]],1)[:actual].reshape(n,nf,14,-1)
            orig = whole[:actual].reshape(n,nf,-1)
            mirrored = F.normalize(whole+rest[:,13],dim=-1)[:actual].reshape(n,nf,-1)
            ii = missing[done:done+n]
            original[ii] = F.normalize(orig.mean(1),dim=-1).cpu()
            flip[ii] = F.normalize(mirrored.mean(1),dim=-1).cpu()
            cv[ii] = crop.half().cpu(); done += n
            if done % 100 == 0 or done == len(missing):
                print(backbone,dataset,'new features',done,'/',len(missing),'seconds',round(time.monotonic()-start,1),flush=True)
    saved = dict(paths=paths,original=original,flip=flip,crops=cv,fingerprint=fp,version=VERSION,
                 reused_images=len(paths)-len(missing),new_images=len(missing),frames=nf)
    torch.save(saved,dest)
    return saved


def object_bank(features, concepts, scale):
    """Cache object-wise grounded frame vectors and centered presence evidence."""
    vectors = []; evidence = []; concepts = concepts.cuda()
    with torch.inference_mode():
        for s in range(0,len(features['crops']),64):
            local = features['crops'][s:s+64].float().cuda() # images,frames,crops,dim
            sim = local@concepts.T
            weights = (scale*sim).softmax(2)
            framevec = F.normalize(torch.einsum('nfro,nfrd->nfod',weights,local),dim=-1)
            # Retain each frame's unquantized per-object vector: P pooling happens BEFORE temporal pooling.
            vectors.append(framevec.cpu())
            centered = sim-sim.median(dim=-1,keepdim=True).values
            # NumPy median averages the two central values for the fixed even bank (80).
            sorted_sim = sim.sort(-1).values
            centered = sim-(sorted_sim[...,39:40]+sorted_sim[...,40:41])/2
            evidence.append(centered.amax(dim=(1,2)).cpu())
    return torch.cat(vectors), torch.cat(evidence)


def pooled_for_objects(object_vectors, fallback, positive, device='cuda'):
    if not positive: return fallback.to(device)
    # Same as grounded_vectors on images; per-frame object pooling then temporal mean for video.
    frame = F.normalize(object_vectors[:,:,:, :][:,:,list(positive)].sum(2).to(device),dim=-1)
    return F.normalize(frame.mean(1),dim=-1)


def midranks(scores):
    """Average rank within exact score ties; no gallery index preference."""
    order = torch.argsort(scores,dim=-1,descending=True,stable=True)
    sorted_scores = scores.gather(-1,order)
    positions = torch.arange(scores.shape[-1],device=scores.device).expand_as(scores)
    begin = torch.ones_like(sorted_scores,dtype=torch.bool); begin[:,1:] = sorted_scores[:,1:] != sorted_scores[:,:-1]
    end = torch.ones_like(begin); end[:,:-1] = begin[:,1:]
    lo = torch.where(begin,positions,0).cummax(-1).values
    hi = torch.where(end,positions,scores.shape[-1]-1).flip(-1).cummin(-1).values.flip(-1)
    rank = torch.empty_like(scores)
    rank.scatter_(-1,order,(lo+hi).float()/2)
    return rank


def target_stats(fused_rank, targets):
    target = fused_rank.gather(-1,targets[:,None])
    above = (fused_rank < target).sum(-1).cpu().numpy()
    ties = (fused_rank == target).sum(-1).cpu().numpy()
    return above, ties


def expected_recall(above, ties, k):
    return np.clip((k-np.asarray(above))/np.asarray(ties),0,1)


def score_queries(text_features, positive, negative, kinds, original, flip, objects,
                  raw_evidence, source_fit, reference_fit, grounded_fit, device='cuda'):
    """Only query content and gallery vectors enter this function; no targets."""
    n = len(positive); gallery_n = len(flip)
    matrices = {m:torch.empty(n,gallery_n) for m in METHODS}
    plain, views = text_features
    with torch.inference_mode():
        for s in range(0,n,128):
            e = min(s+128,n)
            matrices['plain_clip'][s:e] = midranks(plain[s:e].to(device)@original.to(device).T).cpu()
            matrices['flip_clip'][s:e] = midranks(plain[s:e].to(device)@flip.to(device).T).cpu()
        grouped = defaultdict(list)
        for i,p in enumerate(positive): grouped[tuple(p)].append(i)
        for group_no,(p,indices) in enumerate(grouped.items()):
            grounded = pooled_for_objects(objects,flip,p,device)
            global_vec = flip.to(device)
            for start in range(0,len(indices),128):
                ids = indices[start:start+128]
                text = views[ids].to(device)
                global_scores = torch.einsum('qvd,gd->qvg',text,global_vec)
                grounded_scores = torch.einsum('qvd,gd->qvg',text,grounded)
                for m,sim,ref,reflection in [
                    ('global_k2',global_scores,reference_fit,False),
                    ('global_localized_reflection',global_scores,reference_fit,True),
                    ('grounded_k2',grounded_scores,grounded_fit,False),
                    ('grounded_localized_reflection',grounded_scores,grounded_fit,True)]:
                    values = sim.clone()
                    if reflection:
                        slope = ref['sd']*source_fit['slope']/(ref['slope']*source_fit['sd'])
                        for j,i in enumerate(ids):
                            if kinds[i] == 'pure_negative' and negative[i]:
                                denied = raw_evidence[:,list(negative[i])].amax(-1).to(device)
                                absence = ref['threshold']+slope*(source_fit['threshold']-denied)
                                values[j] = absence[None]
                    fused = midranks(values[:,0])+midranks(values[:,1])
                    matrices[m][ids] = fused.cpu()/2
            if group_no % 100 == 0:
                print('scoring grounded concept sets',group_no,'/',len(grouped),flush=True)
    assert all(torch.isfinite(v).all() for v in matrices.values())
    return matrices


def bootstrap_delta(a, z, groups):
    unique,inv = np.unique(groups,return_inverse=True)
    sums = np.bincount(inv,weights=a-z); counts = np.bincount(inv)
    rng = np.random.default_rng(20261026); values = []
    for _ in range(2000):
        ii = rng.integers(len(unique),size=len(unique)); values.append(sums[ii].sum()/counts[ii].sum())
    lo,hi = np.quantile(values,[.025,.975])*100
    return float(lo),float(hi)


def smoke():
    s = torch.tensor([[3.,3.,1.,0.],[2.,2.,2.,2.],[1.,3.,2.,2.]])
    expected = torch.tensor([[.5,.5,2.,3.],[1.5,1.5,1.5,1.5],[3.,0.,1.5,1.5]])
    torch.testing.assert_close(midranks(s),expected)
    perm = torch.tensor([3,1,0,2]); torch.testing.assert_close(midranks(s[:,perm]),expected[:,perm])
    a,t = target_stats(midranks(s),torch.tensor([0,0,2]))
    np.testing.assert_allclose(expected_recall(a,t,1),[.5,.25,0.])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--backbone',choices=['laion','openai'],required=True)
    ap.add_argument('--datasets',nargs='+',default=['coco','msrvtt']); ap.add_argument('--workers',type=int,default=4)
    args = ap.parse_args(); smoke()
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    out = OUT/args.backbone; out.mkdir(parents=True,exist_ok=True)
    model,prep,tok = load(args.backbone); scale = float(model.logit_scale.exp())
    concepts = torch.load(RESEARCH/args.backbone/'concepts.pt',weights_only=False,map_location='cpu')['concepts']
    fits = json.loads((RESEARCH/args.backbone/'calibrators.json').read_text())
    grounded_fit = json.loads((RESEARCH/args.backbone/'grounded_reference/calibrators.json').read_text())['crops']
    (out/'calibrators.json').write_text(json.dumps(dict(source=fits['crop_centered'],global_reference=fits['global_flip'],
        grounded_reference=grounded_fit,refit=False),indent=2))
    records = []; coverage = []; ci = []
    for dataset in args.datasets:
        captions,targets,groups,gallery_ids,paths = paired_data(dataset)
        feature = extract_gallery(dataset,paths,args.backbone,model,prep,args.workers)
        objects,raw = object_bank(feature,concepts,scale)
        # Validate exact image formula against the existing research helper, independently.
        if dataset == 'coco':
            from research_next_features import grounded_vectors
            pp = [(0,),(1,2),(),(4,)]
            selected = dict(crops=feature['crops'][:,0],flip=feature['flip'])
            reference = grounded_vectors(selected,np.arange(4),pp,concepts,scale,'crops')
            direct = torch.stack([pooled_for_objects(objects[i:i+1],feature['flip'][i:i+1],p)[0].cpu() for i,p in enumerate(pp)])
            torch.testing.assert_close(direct,reference,atol=2e-6,rtol=2e-5)
        np.savez_compressed(out/f'{dataset}_localized_evidence.npz',evidence=raw.numpy())
        (out/f'{dataset}_gallery.json').write_text(json.dumps(dict(ids=gallery_ids,paths=paths,frames=feature['frames']),indent=2))
        for tag in ['scratch','berttiny']:
            checkpoint = b.ROOT/f'negsplit/checkpoints/negsplit-{tag}'
            ns,nt = load_negsplit(str(checkpoint),device='cuda')
            dest = out/tag; dest.mkdir(exist_ok=True)
            for protocol,caps in captions.items():
                key = protocol.replace('-','_'); print(args.backbone,dataset,tag,protocol,'queries',len(caps),flush=True)
                parsed_path = dest/f'{dataset}_{key}_parsed.json'
                if parsed_path.exists(): parsed = json.loads(parsed_path.read_text()); assert len(parsed)==len(caps)
                else:
                    parsed = parse_captions(caps,ns,nt,device='cuda'); parsed_path.write_text(json.dumps(parsed))
                rows = [dict(caption=c,negsplit=p,caption_type=ROUTE[p['route']]) for c,p in zip(caps,parsed)]
                kinds = [r['caption_type'] for r in rows]
                positive = [b.categories(p['affirmed']) if k!='pure_negative' else () for p,k in zip(parsed,kinds)]
                negative = [b.categories(p['negated']) if k!='positive_only' else () for p,k in zip(parsed,kinds)]
                coverage.append(dict(backbone=args.backbone,dataset=dataset,checkpoint=tag,protocol=protocol,n=len(caps),
                    **dict(Counter(kinds)),affirmed_resolved=sum(bool(p) for p in positive),denied_resolved=sum(bool(p) for p in negative),
                    bare_resolved=sum(k=='pure_negative' and bool(v) for k,v in zip(kinds,negative))))
                text = (encode(caps,model,tok,'cuda'),encode(texts_for(rows,2,'positive'),model,tok,'cuda').reshape(len(caps),2,-1))
                matrices = score_queries(text,positive,negative,kinds,feature['original'],feature['flip'],objects,raw,
                                        fits['crop_centered'],fits['global_flip'],grounded_fit)
                perquery = dict(query=np.arange(len(caps)),target=targets,group=groups,caption=caps,route=kinds,
                                affirmed_resolved=[bool(p) for p in positive],denied_resolved=[bool(p) for p in negative])
                for method,matrix in matrices.items():
                    above,ties = target_stats(matrix,torch.tensor(targets)); perquery[method+'_above']=above; perquery[method+'_ties']=ties
                    rec = {f'R{k}':float(100*expected_recall(above,ties,k).mean()) for k in [1,5,10]}
                    records.append(dict(backbone=args.backbone,dataset=dataset,checkpoint=tag,protocol=protocol,method=method,n=len(caps),
                        gallery=len(gallery_ids),**rec,mean_rank=float((above+(ties+1)/2).mean()),target_tie_fraction=float((ties>1).mean())))
                    print(records[-1],flush=True)
                qdf = pd.DataFrame(perquery); qdf.to_csv(dest/f'{dataset}_{key}_queries.csv',index=False)
                for baseline in ['plain_clip','global_localized_reflection']:
                    for k in [1,5,10]:
                        a=expected_recall(qdf.grounded_localized_reflection_above,qdf.grounded_localized_reflection_ties,k)
                        z=expected_recall(qdf[baseline+'_above'],qdf[baseline+'_ties'],k)
                        lo,hi=bootstrap_delta(a,z,groups)
                        ci.append(dict(backbone=args.backbone,dataset=dataset,checkpoint=tag,protocol=protocol,k=k,
                            comparison='grounded_localized_reflection_vs_'+baseline,delta=100*float((a-z).mean()),ci_low=lo,ci_high=hi))
                pd.DataFrame(records).to_csv(out/'results.csv',index=False)
                pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
                pd.DataFrame(ci).to_csv(out/'paired_intervals.csv',index=False)
                del matrices,text
            del ns,nt
        del feature,objects,raw
    (out/'COMPLETE').write_text('Paired R and R-Neg, both frozen decomposers, all controls, exact tie expectations and bootstrap intervals completed.\n')


if __name__ == '__main__': main()
