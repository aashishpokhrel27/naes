"""Load and validate the matched OpenAI/scratch fixed-.3 MCQ score pipeline."""
import json
import os
from pathlib import Path
import numpy as np
import torch
import contextual_step1_eval as b
from naes_review_controls import score as naes_score
from fixed_lambda_post_naes import fixed_after_naes
from research_next import calibrated_evidence

ISSUE=b.ISSUE
RESEARCH=ISSUE/'outputs/research_next/openai'
SOURCE=ISSUE/'outputs/poolfree_research/openai_scratch/inputs'
REF=RESEARCH/'grounded_reference'
FIXED=Path(os.environ.get('NEGATION_FIXED03_MCQ_OUT',ISSUE/'outputs/mcq_fixed_lambda_03'))
PRIOR=ISSUE/'outputs/mcq_paper_hybrid_grounded/openai'

def load_matched(ds):
    inp=torch.load(SOURCE/f'{ds}_inputs.pt',map_location='cpu',weights_only=False)
    n=len(inp['gt']);paths=sorted(set(inp['image_paths']));path_to_i={p:i for i,p in enumerate(paths)}
    qi=np.asarray([path_to_i[p] for p in inp['image_paths']],dtype=int)
    raw=np.load(RESEARCH/f'{ds}_evidence.npz')['crop_centered']
    features=torch.load(RESEARCH/f'{ds}_features.pt',map_location='cpu',weights_only=False)
    if [Path(p).stem for p in paths] != [Path(p).stem for p in features['paths']]:
        raise AssertionError((ds,'per-image crop evidence order does not match feature cache'))
    stems={Path(p).stem:i for i,p in enumerate(features['paths'])}
    try:feature_qi=np.asarray([stems[Path(paths[i]).stem] for i in qi],dtype=int)
    except KeyError as exc:raise AssertionError(f'{ds}: image path missing from feature cache: {exc}') from exc
    if len(paths)!=len(raw) or len(paths)!=len(features['paths']):
        raise AssertionError((ds,'image/evidence/feature cardinality mismatch',len(paths),len(raw),len(features['paths'])))
    fits=json.loads((RESEARCH/'calibrators.json').read_text())
    refs=json.loads((REF/'calibrators.json').read_text())['crops']
    objects=calibrated_evidence(raw[qi],fits['crop_centered'],refs)
    native=np.load(RESEARCH/f'scratch/{ds}_scores.npz')['affirm_crops_native']
    stand_base=np.load(REF/f'scratch_{ds}_scores.npz')['crops_embedding_matched']
    pool_base=np.load(REF/f'scratch_{ds}_pool.npz')['scores']
    kinds=np.asarray(inp['kinds']);pos,neg=inp['pos'],inp['neg'];c=float(inp['boundary'])
    if os.environ.get('NEGATION_OPENAI_GLOBAL_C'):
        c=float(os.environ['NEGATION_OPENAI_GLOBAL_C'])
    stand_replay=naes_score(native,kinds,pos,neg,objects,refs['threshold'],'standalone')
    pool_replay=naes_score(native,kinds,pos,neg,objects,refs['threshold'],'current')
    err_stand=float(np.max(np.abs(stand_replay-stand_base)))
    err_pool=float(np.max(np.abs(pool_replay-pool_base)))
    if max(err_stand,err_pool)>3e-6:
        raise AssertionError((ds,'NAES baseline replay mismatch',err_stand,err_pool))
    fold=np.load(PRIOR/f'scratch_{ds}_scores.npz')['fold']
    stand=fixed_after_naes(stand_base,inp['denied_evidence'],fold,ds,'standalone',c)
    pool=fixed_after_naes(pool_base,inp['denied_evidence'],fold,ds,'pool',c)
    expected_stand=np.load(FIXED/f'openai_scratch_{ds}_standalone.npz')['scores']
    expected_pool=np.load(FIXED/f'openai_scratch_{ds}_pool.npz')['scores']
    err_fixed_stand=float(np.max(np.abs(stand-expected_stand)))
    err_fixed_pool=float(np.max(np.abs(pool-expected_pool)))
    if max(err_fixed_stand,err_fixed_pool)>2e-7:
        raise AssertionError((ds,'fixed-.3 endpoint replay mismatch',err_fixed_stand,err_fixed_pool))
    return dict(inp=inp,n=n,paths=paths,qi=qi,feature_qi=feature_qi,features=features,
        objects=objects,native=native,stand_base=stand_base,pool_base=pool_base,
        kinds=kinds,pos=pos,neg=neg,fold=fold,c=c,stand=stand,pool=pool,
        endpoint_audit=dict(standalone_base_max_error=err_stand,candidate_base_max_error=err_pool,
          standalone_fixed03_max_error=err_fixed_stand,candidate_fixed03_max_error=err_fixed_pool))
