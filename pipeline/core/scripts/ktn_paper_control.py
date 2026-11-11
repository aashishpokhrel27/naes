"""Explicit paper-formula KTN control; not author-code or exact reproduction.

Eq 11-14 and App B of https://arxiv.org/html/2610.17440v1 .
Bare/multiple-concept and projection/strip multi-view details are underspecified.
"""
import re
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import contextual_step1_eval as b
from ecpr_review_controls import encode

CUES={'no','not','without','nothing','nowhere','none','never','absent','missing','free of'}
GENERIC={'image','photo','picture','sight','absence'}


def parse_spacy(captions):
    import spacy
    base=b.ISSUE/'outputs/research_next/vendor/spacy_sm/en_core_web_sm'
    path=next(base.glob('en_core_web_sm-*'));nlp=spacy.load(path,disable=['ner'])
    parsed=[]
    for doc in nlp.pipe(captions,batch_size=128):
        chunks=list(doc.noun_chunks);cues=[t for t in doc if t.dep_=='neg' or t.lemma_.lower() in CUES]
        denied=[];excluded=set()
        for cue in cues:
            nouns=[t for t in cue.subtree if t.pos_ in {'NOUN','PROPN'} and t.lemma_.lower() not in GENERIC]
            if not nouns and cue.head.pos_ in {'NOUN','PROPN'}:nouns=[cue.head]
            if not nouns:
                nouns=[t for t in cue.head.subtree if t.dep_ in {'nsubj','dobj','pobj'} and t.pos_ in {'NOUN','PROPN'} and t.lemma_.lower() not in GENERIC]
            if not nouns:continue
            head=nouns[0]
            chunk=next((ch for ch in chunks if ch.start<=head.i<ch.end),None)
            tokens=list(chunk) if chunk is not None else [head]
            phrase=' '.join(t.text for t in tokens if t.pos_ not in {'DET','PRON'} and t.lemma_.lower() not in CUES).strip()
            if phrase:denied.append(phrase);excluded.update(t.i for t in tokens)
        affirmed=[]
        for chunk in chunks:
            if chunk.root.lemma_.lower() in GENERIC or any(t.i in excluded for t in chunk):continue
            phrase=' '.join(t.text for t in chunk if t.pos_ not in {'DET','PRON'}).strip()
            if phrase:affirmed.append(phrase)
        parsed.append(dict(positive=sorted(set(affirmed)),negative=sorted(set(denied))))
    return parsed


def concept_features(names,model,tok,device):
    prompts=['a photo of a {}','a picture of a {}','an image showing a {}','a {} in a photo']
    vectors=encode([p.format(name) for name in names for p in prompts],model,tok,device)
    return F.normalize(vectors.reshape(len(names),4,-1).mean(1),dim=-1)


def evaluate(captions,parsed,images,model,tok,reference_concepts):
    names=sorted({p for row in parsed for p in row['positive']+row['negative']});index={p:i for i,p in enumerate(names)}
    concepts=concept_features(names,model,tok,'cuda') if names else torch.empty((0,images.shape[-1]))
    full=encode(captions,model,tok,'cuda');changed=full.clone();penalties=np.zeros(len(captions));fallbacks=0
    img=images.float();sims=(img@concepts.T).numpy();reference=(img@reference_concepts.T).mean(1).numpy()
    for i,row in enumerate(parsed):
        neg=[index[p] for p in row['negative']];pos=[index[p] for p in row['positive']]
        if not neg:continue
        # Orthogonal removal of the span of multiple denied directions, single direction in the stated paper case.
        basis=torch.linalg.qr(concepts[neg].T,mode='reduced')[0]
        residual=full[i]-basis@(basis.T@full[i])
        if residual.norm()>1e-6:changed[i]=F.normalize(residual,dim=0)
        tau=float(sims[i,pos].mean()) if pos else float(reference[i])
        fallbacks+=int(not pos)
        sigmoid=lambda x:1/(1+np.exp(-np.clip(50*x,-50,50)))
        positive=float(sigmoid(sims[i,pos]-tau).mean()) if pos else 0.
        penalties[i]=float(np.max(sigmoid(sims[i,neg]-tau)))-.5*positive
    scores=(changed*img).sum(-1).numpy()-.5*penalties
    return scores,dict(bare_reference_fallbacks=fallbacks,phrases=len(names),
        caveat='Paper-formula control only: empty P uses fixed 80-concept image mean; multi-N uses QR projection plus max rejection; full-caption single-view Eq12; no undocumented strip-view averaging.')
