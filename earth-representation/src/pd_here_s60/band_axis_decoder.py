"""A variable band axis through spatial restoration, spectral attention and pixel readout."""
import torch
from torch.nn import functional as F

from .mae_token_mask import padded


def enable(model):
    model.band_axis_decoder = True
    model.score_queries_only = True
    del model.merge_gain
    for name in ('spec', 'spatial', 'spec_relation', 'spatial_relation', 'joint', 'scale'):
        delattr(model.v4_descriptor, name)


@torch.no_grad()
def enable_large_patch(model):
    model.set_token_contrast('patch16-width256')
    device=model.mask_token.device
    final=torch.nn.Linear(256,256*256,device=device)
    final.weight.zero_()
    final.bias.copy_(model.stem.weight.flatten())
    model.patch_gain[-1]=final
    model.band_patch_bias=torch.nn.Linear(192,256,device=device)
    model.band_patch_bias.weight.zero_()
    model.band_patch_bias.bias.copy_(model.stem.bias)
    model.stem.register_parameter('weight',None)
    model.stem.register_parameter('bias',None)
    model.enable_summed_pixel_head(6)


def embedding_weights(model, scenes, device, *, downsample=False):
    layouts = [s.band_specs for s in scenes]
    bands = tuple(dict.fromkeys(b for layout in layouts for b in layout))
    lookup = {b: i for i, b in enumerate(bands)}
    indices = torch.tensor([[lookup[b] for b in layout] for layout in layouts], device=device)
    with torch.autocast(device.type, enabled=False):
        fields = torch.cat(model.v4_descriptor.field_features(bands), -1)
        shape = (192,16) if hasattr(model,'swin_depth') else (64,16) if hasattr(model,'sub_spatial') else (model.band_patch_bias.out_features,model.stem.kernel_size[0]**2)
        weights = model.patch_gain(fields).unflatten(-1,shape)
        stem = weights[indices], model.band_patch_bias(fields)[indices]
        if not downsample:
            return stem
        down = model.down_kernel(fields)[indices]
        if hasattr(model,'deep_kernel'):
            down = down, model.deep_kernel(fields)[indices]
        return *stem, down


def spatial_queries(block, x, ids):
    """Compute only the requested rows of a spatial block with all its original keys and values."""
    n, bands, _, width = x.shape
    rows = torch.arange(n, device=x.device)[:, None]
    positions = x.transpose(1, 2)
    residual = positions[rows, ids].transpose(1, 2)
    normalized = block.norm1(x)
    query_input = normalized.transpose(1, 2)[rows, ids].transpose(1, 2)
    attn = block.attention
    wq, wkv = attn.in_proj_weight.split((width, 2*width))
    bq, bkv = attn.in_proj_bias.split((width, 2*width))
    q = F.linear(query_input, wq, bq)
    k, v = F.linear(normalized, wkv, bkv).chunk(2, dim=-1)
    def heads(t):
        return t.reshape(n*bands, -1, attn.num_heads, attn.head_dim).transpose(1, 2)
    result = F.scaled_dot_product_attention(heads(q), heads(k), heads(v))
    result = result.transpose(1, 2).reshape_as(residual)
    updated = residual + attn.out_proj(result)
    return updated + block.mlp(block.norm2(updated))


def decode(model, encoded, keep, draws, physics, source_slots, score_only, output_slots=None):
    # encoded [parent, visible location, observed band, width]. Slots index the union
    # of observed and requested bands. A missing band gets a mask token everywhere.
    _, _, observed, width = encoded.shape
    length = model.decoder_positions.shape[-2]
    mask = model.mask_token.reshape(1, 1, width)
    planted = torch.stack([mask.expand(length, observed, width).index_copy(
        0, keep[i, :len(k)], encoded[i, :len(k)].to(mask.dtype)) for i, (k, _) in enumerate(draws)])
    return decode_grid(model, planted, draws, physics, source_slots, score_only, output_slots)


def decode_grid(model, planted, draws, physics, source_slots, score_only, output_slots):
    n, length, observed, width = planted.shape
    bands = physics.shape[1]
    mask = model.mask_token.reshape(1, 1, width)
    if source_slots is not None:
        if len(source_slots)!=observed or len(set(source_slots))!=observed or any(j<0 or j>=bands for j in source_slots):
            raise ValueError('Source bands must map to distinct decoder slots')
        slots = torch.as_tensor(source_slots, device=planted.device)
        planted = mask.expand(n, length, bands, width).index_copy(2, slots, planted.to(mask.dtype))
    elif observed != bands:
        raise ValueError('Provide source slots when the decoder band list differs')
    condition = model.target_weight(physics)
    x = planted.transpose(1, 2) + model.decoder_positions + condition[:, :, None]
    if score_only:
        ids, _ = padded([h for _, h in draws], planted.device)
        x = spatial_queries(model.decoder[0], x, ids)
    else:
        x = model.decoder[0](x.reshape(n*bands, length, width)).reshape(n, bands, length, width)
    rows = x.shape[2]
    x = model.decoder[1](x.transpose(1, 2).reshape(n*rows, bands, width))
    decoded = model.decoder[2](x).reshape(n, rows, bands, width)
    pixels = model.pixel_head(decoded * condition[:, None]).float().unflatten(-1, (-1, model.stem.kernel_size[0]**2)).sum(-2)
    if output_slots is not None:
        if len(output_slots)==0 or any(j<0 or j>=bands for j in output_slots):
            raise ValueError('Requested output must refer to a decoder band')
        pixels = pixels[:, :, output_slots]
        bands = len(output_slots)
    if score_only:
        return torch.stack([pixels.new_zeros(length, bands, pixels.shape[-1]).index_copy(
            0, ids[i, :len(h)], pixels[i, :len(h)]) for i, (_, h) in enumerate(draws)])
    return pixels

