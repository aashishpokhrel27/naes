"""Frozen local-checkpoint CLIP loader (NegCLIP and similar fine-tuned ViT-B/32 weights), for the backbone-swap
experiments. Both local checkpoints the project already has are fine-tuned FROM OpenAI's CLIP ViT-B/32, which uses
QuickGELU -- fine-tuning does not change the activation function, so the loaded model must request QuickGELU
explicitly (the same gotcha found and fixed for LAION-400M: open_clip only WARNS on an activation mismatch, it does
not raise, and loads anyway with the wrong nonlinearity and no missing/unexpected keys to flag it).

Select the checkpoint with the NEGCLIP_CKPT environment variable:
  negclip          retrieval/NegCLIP.pth            (Yuksekgonul et al. 2023, compositionality hard-negative FT)
  negclip_negfull  retrieval/NegCLIP NegFull.pt      (NegBench's negation-augmented FT, the paper's cited FT baseline)
"""
import os
from pathlib import Path

import open_clip
import torch

ROOT = Path(__file__).resolve().parents[3]
CKPTS = {'negclip': ROOT / 'retrieval/NegCLIP.pth', 'negclip_negfull': ROOT / 'retrieval/NegCLIP NegFull.pt'}
SELECTED = os.environ.get('NEGCLIP_CKPT', 'negclip_negfull')
OUT_ROOT = SELECTED
ARCH = 'ViT-B-32'


def clip_model(device):
    path = CKPTS[SELECTED]
    model, _, prep = open_clip.create_model_and_transforms(ARCH, pretrained=None, force_quick_gelu=True)
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    state = ckpt
    if isinstance(ckpt, dict):
        for key in ('state_dict', 'model', 'model_state_dict'):
            if key in ckpt and isinstance(ckpt[key], dict):
                state = ckpt[key]
                break
    if not isinstance(state, dict):
        raise SystemExit(f'no state_dict found in {path}; top-level keys: {list(ckpt.keys())}')
    if any(k.startswith('module.') for k in state):
        state = {k[len('module.'):]: v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    n_model = len(model.state_dict())
    print(f'[{SELECTED}] loaded {path.name}  params={n_model}  missing={len(missing)}  unexpected={len(unexpected)}', flush=True)
    if len(missing) > 0 or len(unexpected) > 0:
        raise SystemExit(f'{SELECTED}: {len(missing)} missing / {len(unexpected)} unexpected keys -- wrong arch or '
                         f'checkpoint format; refusing to score with a partially-loaded model '
                         f'(missing e.g. {missing[:5]}, unexpected e.g. {unexpected[:5]})')
    model = model.float().eval().to(device)
    return model, prep, open_clip.get_tokenizer(ARCH)
