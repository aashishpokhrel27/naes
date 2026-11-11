"""Frozen LAION OpenCLIP ViT-B/32 loader for the backbone-swap experiments.

The default is the LAION-2B release (laion2b_s34b_b79k), which uses standard GELU (open_clip's plain 'ViT-B-32' config),
unlike the OpenAI weights used everywhere else in the paper, which need QuickGELU. Select another release with the
LAION_TAG environment variable, e.g. laion400m_e31 or laion400m_e32; the LAION-400M ViT-B/32 weights are QuickGELU
models (open_clip marks them quick_gelu=True), so the activation is checked against the tag, not assumed.

OUT_ROOT names the folder under outputs/ that holds every tag-specific artifact (boundary fit, image-feature caches,
results). The default LAION-2B tag keeps the historical folder 'laion2b', so earlier results are untouched; any other
tag gets its own folder, which prevents one backbone's cached features or boundary from being read for another.
"""
import os

import open_clip

TAG = os.environ.get('LAION_TAG', 'laion2b_s34b_b79k')
OUT_ROOT = 'laion2b' if TAG == 'laion2b_s34b_b79k' else TAG
EXPECT_QUICKGELU = TAG.startswith('laion400m')


def clip_model(device):
    # open_clip only warns when a QuickGELU-trained tag meets the plain config, so request QuickGELU explicitly
    model, _, prep = open_clip.create_model_and_transforms('ViT-B-32', pretrained=TAG, device=device,
                                                           force_quick_gelu=EXPECT_QUICKGELU)
    model = model.float().eval()
    quick = 'QuickGELU' in str(model.visual.transformer.resblocks[0].mlp)
    assert quick == EXPECT_QUICKGELU, f'{TAG}: expected QuickGELU={EXPECT_QUICKGELU} but the loaded model has QuickGELU={quick}'
    return model, prep, open_clip.get_tokenizer('ViT-B-32')
