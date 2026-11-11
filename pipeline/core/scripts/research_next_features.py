"""Frozen global/flip, crop and CSA features with explicit reusable provenance.

CSA follows SCLIP's published QQ+KK attention computation adapted to OpenCLIP.
This is a fixed-resolution feature control, not a segmentation reproduction.
"""
import hashlib,json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
import contextual_step1_eval as b
from localized_reflection import crops

OUT=b.ISSUE/'outputs/research_next'
VERSION='native14_flip_csa_qqkk_sum_fp16_local_cudnn_fp32_v2'


class Images(Dataset):
    def __init__(self,paths,prep):self.paths=paths;self.prep=prep
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):
        with Image.open(self.paths[i]) as raw:
            im=raw.convert('RGB');views=crops(im)+[ImageOps.mirror(im)]
            return torch.stack([self.prep(x) for x in views])


def dense_forward(model,pixels):
    v=model.visual
    assert v.transformer.batch_first and v.attn_pool is None
    x=v._embeds(pixels)
    for block in v.transformer.resblocks[:-1]:x=block(x)
    last=v.transformer.resblocks[-1]
    original=last(x);pooled,_=v._pool(original)
    original=F.normalize((pooled@v.proj).float(),dim=-1)
    q,k,z=F.linear(last.ln_1(x),last.attn.in_proj_weight,last.attn.in_proj_bias).chunk(3,-1)
    n,length,width=q.shape;heads=last.attn.num_heads;hd=width//heads
    q=q.reshape(n,length,heads,hd).transpose(1,2)
    k=k.reshape(n,length,heads,hd).transpose(1,2)
    z=z.reshape(n,length,heads,hd).transpose(1,2)
    weights=(q@q.transpose(-1,-2)*hd**-.5).softmax(-1)+(k@k.transpose(-1,-2)*hd**-.5).softmax(-1)
    attn=(weights@z).transpose(1,2).reshape(n,length,width)
    attn=F.linear(attn,last.attn.out_proj.weight,last.attn.out_proj.bias)
    altered=x+last.ls_1(attn);altered=altered+last.ls_2(last.mlp(last.ln_2(altered)))
    tokens=F.normalize((v.ln_post(altered[:,1:])@v.proj).float(),dim=-1)
    return original,tokens


def extract(paths,model,prep,backbone,label,workers=4):
    paths=[str(Path(p).resolve()) for p in paths]
    fingerprint=hashlib.sha256(json.dumps(dict(paths=paths,backbone=backbone,version=VERSION)).encode()).hexdigest()
    dest=OUT/backbone/f'{label}_features.pt';dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        saved=torch.load(dest,weights_only=False,map_location='cpu')
        if saved['fingerprint']==fingerprint:return saved
        assert saved.get('version')=='native14_flip_csa_qqkk_sum_fp16_local_v1','Unexpected feature protocol mismatch'
        archive=dest.with_name(dest.stem+'_tf32_v1.pt')
        assert not archive.exists(),'Refusing to overwrite archived precision-control cache'
        dest.rename(archive);del saved
    loader=DataLoader(Images(paths,prep),batch_size=8,num_workers=workers,pin_memory=True)
    originals=[];flips=[];cropvec=[];dense=[];maximum_error=0.;start=time.monotonic();done=0
    with torch.inference_mode():
        for pixels in loader:
            n=len(pixels)
            if n<8:pixels=torch.cat([pixels,pixels[-1:].expand(8-n,-1,-1,-1,-1)],dim=0)
            pixels=pixels.cuda(non_blocking=True)
            original,patch=dense_forward(model,pixels[:,0])
            if done==0:
                reference=F.normalize(model.encode_image(pixels[:,0]).float(),dim=-1)
                torch.testing.assert_close(original,reference,atol=2e-5,rtol=1e-5)
                maximum_error=float((original-reference).abs().max())
            rest=[];flat=pixels[:,1:].flatten(0,1)
            for i in range(0,len(flat),64):rest.append(F.normalize(model.encode_image(flat[i:i+64]).float(),dim=-1))
            rest=torch.cat(rest).reshape(len(pixels),14,-1)
            cv=torch.cat([original[:,None],rest[:,:13]],dim=1)
            originals.append(original[:n].cpu());flips.append(F.normalize(original+rest[:,13],dim=-1)[:n].cpu())
            # All later calibration and MCQ computations use these same quantized local vectors.
            cropvec.append(cv[:n].half().cpu());dense.append(patch[:n].half().cpu())
            done+=n
            if done%400==0 or done==len(paths):print(backbone,label,'features',done,'/',len(paths),'seconds',round(time.monotonic()-start,1),flush=True)
    saved=dict(paths=paths,fingerprint=fingerprint,version=VERSION,
        original=torch.cat(originals),flip=torch.cat(flips),crops=torch.cat(cropvec),csa=torch.cat(dense),
        original_replay_max_abs_error=maximum_error,seconds=time.monotonic()-start)
    torch.save(saved,dest)
    return saved


def evidence(features,concepts):
    concepts=np.asarray(concepts,dtype=np.float32);n=len(features['flip'])
    similarities=concepts@concepts.T;np.fill_diagonal(similarities,-np.inf)
    neighbors=np.argsort(-similarities,axis=1,kind='stable')[:,:3]
    assert not np.any(neighbors==np.arange(len(concepts))[:,None])
    out={name:[] for name in ['global_flip','crop_centered','csa_centered','csa_margin','csa_support']}
    locations={name:[] for name in ['crop_centered','csa_centered','csa_margin','csa_support']}
    for start in range(0,n,128):
        out['global_flip'].append(features['flip'][start:start+128].numpy()@concepts.T)
        crop=features['crops'][start:start+128].float().numpy()@concepts.T
        patch=features['csa'][start:start+128].float().numpy()@concepts.T
        centered_crop=crop-np.median(crop,axis=-1,keepdims=True)
        centered_patch=patch-np.median(patch,axis=-1,keepdims=True)
        margin=patch-np.take(patch,neighbors,axis=-1).max(-1)
        side=round(np.sqrt(margin.shape[1]));assert side*side==margin.shape[1]
        grid=margin.reshape(-1,side,side,len(concepts))
        padded=np.pad(grid,((0,0),(1,1),(1,1),(0,0)),constant_values=-np.inf)
        adjacent=np.stack([padded[:,0:side,1:side+1],padded[:,2:side+2,1:side+1],padded[:,1:side+1,0:side],padded[:,1:side+1,2:side+2]],axis=-1)
        top=np.sort(adjacent,axis=-1)[...,-2:]
        support=((grid+top.sum(-1))/3).reshape(margin.shape)
        for name,values in [('crop_centered',centered_crop),('csa_centered',centered_patch),('csa_margin',margin),('csa_support',support)]:
            out[name].append(values.max(1));locations[name].append(values.argmax(1))
    return {k:np.concatenate(v) for k,v in out.items()},{k:np.concatenate(v) for k,v in locations.items()},neighbors


def grounded_vectors(features,image_indices,positive,concepts,scale,source,device='cuda'):
    """One image and one caption's P; object-wise attention, no sibling access."""
    bank=features[source];concepts=concepts.to(device);results=[]
    with torch.inference_mode():
        for start in range(0,len(image_indices),128):
            ids=image_indices[start:start+128]
            tokens=bank[ids].float().to(device);sim=tokens@concepts.T
            attn=(scale*sim).softmax(1)
            objects=F.normalize(torch.einsum('npo,npd->nod',attn,tokens),dim=-1)
            mask=torch.zeros((len(ids),len(concepts)),device=device)
            for i,p in enumerate(positive[start:start+128]):
                if p:mask[i,list(p)]=1
            pooled=F.normalize((objects*mask[:,:,None]).sum(1),dim=-1)
            fallback=features['flip'][ids].to(device)
            pooled=torch.where(mask.sum(1,keepdim=True)>0,pooled,fallback)
            results.append(pooled.cpu())
    return torch.cat(results)
