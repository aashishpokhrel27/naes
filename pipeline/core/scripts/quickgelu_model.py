"""Canonical frozen OpenAI ViT-B/32 QuickGELU loader for matched controls/timing."""
from pathlib import Path
import open_clip

def clip_model(device):
 model=open_clip.load_openai_model(str(Path.home()/'.cache/clip/ViT-B-32.pt'),device=device).float().eval()
 prep=open_clip.image_transform(model.visual.image_size,is_train=False,mean=open_clip.constants.OPENAI_DATASET_MEAN,std=open_clip.constants.OPENAI_DATASET_STD)
 return model,prep,open_clip.get_tokenizer('ViT-B-32')
