from __future__ import annotations

import torch


SHORT_EDGE_PIXELS = 128 * 128
LONG_EDGE_PIXELS = 224 * 224


@torch.inference_mode()
def pooled_image_features(visual, processor, images):
    batch = processor(
        images=images, return_tensors='pt',
        size={'shortest_edge': SHORT_EDGE_PIXELS, 'longest_edge': LONG_EDGE_PIXELS},
    )
    patch_weights = visual.patch_embed.proj.weight
    pixels = batch['pixel_values'].to(device=patch_weights.device, dtype=patch_weights.dtype)
    grid = batch['image_grid_thw'].to(device=patch_weights.device)
    visual_tokens, _ = visual(pixels, grid_thw=grid)
    merge_area = visual.config.spatial_merge_size ** 2
    lengths = (batch['image_grid_thw'].prod(dim=1) // merge_area).tolist()
    return torch.stack([part.float().mean(dim=0) for part in visual_tokens.split(lengths)])
