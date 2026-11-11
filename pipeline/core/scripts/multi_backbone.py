"""OpenCLIP loaders used for the from-scratch backbone transfer runs."""
import open_clip
import torch
import torch.nn as nn

VARIANTS = {
    # Keep exact architecture/pretrained tags and distinct cache IDs.
    # The old short names remain aliases for the initial pilot outputs.
    'vitb32_laion2b': ('ViT-B-32', 'laion2b_s34b_b79k'),
    'vitl14': ('ViT-L-14', 'openai'),
    'vitl14_openai': ('ViT-L-14', 'openai'),
    'vitl14_laion2b': ('ViT-L-14', 'laion2b_s32b_b82k'),
    'vith14_laion2b': ('ViT-H-14', 'laion2b_s32b_b79k'),
    'siglip': ('ViT-B-16-SigLIP', 'webli'),
    'siglip_vitb16': ('ViT-B-16-SigLIP', 'webli'),
    'siglip2': ('ViT-B-16-SigLIP2-256', 'webli'),
    'siglip2_vitb32': ('ViT-B-32-SigLIP2-256', 'webli'),
    'siglip2_vitl16': ('ViT-L-16-SigLIP2-256', 'webli'),
}


class _EncodeOnly(nn.Module):
    def __init__(self, model, modality):
        super().__init__()
        self.model = model
        self.modality = modality

    def forward(self, x):
        if self.modality == 'image':
            return self.model.encode_image(x)
        return self.model.encode_text(x)


class MultiGPUEncoder:
    """Expose CLIP encode methods while scattering batches over visible GPUs."""
    def __init__(self, model, device_ids):
        self._model = model
        self._image = nn.DataParallel(_EncodeOnly(model, 'image'), device_ids=device_ids)
        self._text = nn.DataParallel(_EncodeOnly(model, 'text'), device_ids=device_ids)

    def encode_image(self, x): return self._image(x)
    def encode_text(self, x): return self._text(x)
    def parameters(self, *args, **kwargs): return self._model.parameters(*args, **kwargs)
    def __getattr__(self, name): return getattr(self._model, name)


def use_visible_gpus(model):
    count = torch.cuda.device_count()
    names = [torch.cuda.get_device_name(i) for i in range(count)]
    print(f'Visible GPUs: {count}; ' + ', '.join(names), flush=True)
    if count > 1:
        print(f'Using DataParallel across CUDA devices 0..{count-1}', flush=True)
        return MultiGPUEncoder(model, list(range(count)))
    print('Using the single visible GPU', flush=True)
    return model


def load_variant(variant, device='cuda'):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown variant {variant}; choose from {sorted(VARIANTS)}')
    name, pretrained = VARIANTS[variant]
    model, _, preprocess = open_clip.create_model_and_transforms(
        name, pretrained=pretrained, device=device,
        force_quick_gelu=(pretrained == 'openai'))
    model.float().eval()
    if str(device).startswith('cuda') and torch.cuda.is_available():
        model = use_visible_gpus(model)
    tokenizer = open_clip.get_tokenizer(name)
    return model, preprocess, tokenizer, name, pretrained
