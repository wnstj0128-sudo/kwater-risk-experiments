import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')

import numpy as np
from PIL import Image, ImageOps
from safetensors import safe_open
import torch
from transformers import Qwen2VLImageProcessorFast
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

from visual_features import LONG_EDGE_PIXELS, SHORT_EDGE_PIXELS, pooled_image_features


WORK = Path(__file__).resolve().parent
KWATER_INPUTS = Path(os.getenv("KWATER_INPUT_DIR", str(Path.home() / "Kwater")))
TRAIN_DIR = Path(os.getenv("KWATER_TRAIN_DIR", str(KWATER_INPUTS / "kwater-train")))
MODEL_DIR = Path(os.getenv("KWATER_MODEL_DIR", str(KWATER_INPUTS / "kwater-baseline" / "base_model")))
PREFIX = 'model.visual.'


def load_visual(model_dir, device, dtype):
    config = Qwen3VLVisionConfig(**json.loads((model_dir / 'config.json').read_text(encoding='utf-8'))['vision_config'])
    config._attn_implementation = 'sdpa'
    with torch.device("meta"):
        visual = Qwen3VLVisionModel(config)
    rotary = type(visual.rotary_pos_emb)
    visual.rotary_pos_emb = rotary(config.hidden_size // config.num_heads // 2)
    weight_map = json.loads((model_dir / 'model.safetensors.index.json').read_text(encoding='utf-8'))['weight_map']
    states = {}
    for shard in sorted({path for key, path in weight_map.items() if key.startswith(PREFIX)}):
        with safe_open(model_dir / shard, framework='pt', device='cpu') as weights:
            for name in weights.keys():
                if name.startswith(PREFIX):
                    states[name.removeprefix(PREFIX)] = weights.get_tensor(name)
    visual.load_state_dict(states, strict=True, assign=True)
    del states
    visual.eval().to(device=device, dtype=dtype)
    processor = Qwen2VLImageProcessorFast.from_pretrained(model_dir, local_files_only=True)
    return visual, processor


def read_images(rows):
    result = []
    for row in rows:
        with Image.open(TRAIN_DIR / row['image']) as source:
            result.append(ImageOps.exif_transpose(source).convert('RGB'))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['auto', 'cpu', 'xpu'], default='auto')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--name', default='visual-224')
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error('--batch must be positive')
    torch.set_num_threads(6)
    device = args.device
    if device == 'auto':
        device = 'xpu' if torch.xpu.is_available() else 'cpu'
    dtype = torch.float16 if device == 'xpu' else torch.float32
    print(f'device={device}, dtype={dtype}, batch={args.batch}, torch={torch.__version__}', flush=True)
    split_bytes = (WORK / 'split.json').read_bytes()
    rows = json.loads(split_bytes)
    limit = min(len(rows), args.limit) if args.limit is not None else len(rows)
    cache = WORK / f'{args.name}.npy'
    marker = WORK / f'{args.name}.progress.json'
    state = {'split_sha256': sha256(split_bytes).hexdigest(), 'short_edge': SHORT_EDGE_PIXELS,
             'long_edge': LONG_EDGE_PIXELS, 'dtype': str(dtype), 'done': 0}
    if marker.exists():
        previous = json.loads(marker.read_text(encoding='utf-8'))
        if any(previous[key] != state[key] for key in state if key != 'done'):
            raise RuntimeError('Cache settings changed. Choose a new cache name.')
        state['done'] = previous['done']
    if state['done'] >= limit:
        print(f'Cached {state["done"]}/{len(rows)} feature rows', flush=True)
        return
    visual, processor = load_visual(MODEL_DIR, device, dtype)
    features = np.lib.format.open_memmap(cache, 'r+' if state['done'] else 'w+', dtype=np.float32,
                                        shape=(len(rows), visual.config.out_hidden_size))
    started = time.perf_counter()
    old = state['done']
    remaining = limit - old
    for offset in range(old, limit, args.batch):
        end = min(limit, offset + args.batch)
        batch_started = time.perf_counter()
        result = pooled_image_features(visual, processor, read_images(rows[offset:end])).cpu().numpy()
        if not np.isfinite(result).all():
            raise RuntimeError(f'Non-finite features in rows {offset}:{end}')
        features[offset:end] = result
        features.flush()
        state['done'] = end
        temp = marker.with_suffix('.tmp')
        temp.write_text(json.dumps(state), encoding='utf-8')
        temp.replace(marker)
        if offset == old or end == limit or (end - old) % (args.batch * 4) == 0:
            elapsed = time.perf_counter() - started
            rate = (end - old) / elapsed
            print(f'{end}/{len(rows)} rows, batch {time.perf_counter()-batch_started:.2f}s, '
                  f'{rate:.2f} images/s, remaining {(remaining - (end - old)) / rate:.0f}s', flush=True)


if __name__ == '__main__':
    main()
