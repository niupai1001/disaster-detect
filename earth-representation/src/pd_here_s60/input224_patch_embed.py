"""Shared non-overlapping ViT patch embedding applied separately to each band."""
from functools import lru_cache
from math import log

import torch
from torch import nn
from torch.nn import functional as F

from .input224_mae import Input224MAEViT


class LinearPhysicalFields(nn.Module):
    """Fixed field features. A linear point encoder followed by pooling is a weighted mean."""
    from encoder_v4.model import Descriptor
    names, states = Descriptor.names, Descriptor.states

    @staticmethod
    @lru_cache(maxsize=1024)
    def features(spec):
        output = []
        for name in LinearPhysicalFields.names:
            a = getattr(spec,name)
            summary = list(a.summary)
            if name in ('bandwidth','gsd'):
                summary = [log(v) for v in summary]
            output.extend(summary + [0.]*(3-len(summary)))
            output.extend(float(a.status==state) for state in LinearPhysicalFields.states)
            output.extend((float(bool(a.samples)),float(bool(a.summary))))
            if name in ('srf','psf','mtf'):
                total = sum(p[3] for p in a.samples)
                output.extend(sum(p[j]*p[3] for p in a.samples)/total if total else 0. for j in range(3))
        return tuple(output)


class LearnedPatchPosition(nn.Module):
    """Add an independently learned vector for each encoder grid position."""
    def __init__(self, geographic):
        super().__init__()
        self.geographic = geographic
        self.table = nn.Parameter(geographic.weight.new_zeros(28, 28, geographic.out_features))

    def forward(self, coordinates):
        geographic = self.geographic(coordinates)
        return geographic + self.table.to(geographic.dtype)


BAND_PATCH_HEADS = ('band192-linear','band192-hidden256')


class Input224PatchEmbedViT(Input224MAEViT):
    def __init__(self, grid='pixel8', init='random'):
        super().__init__(grid, init)
        del self.expand, self.depthwise, self.contract, self.native_condition, self.patch_projection
        self.stem = nn.Conv2d(2, 64, kernel_size=8, stride=8)

    def enable_patch_contrast(self, mode):
        from pd_here_geotoken_dualvit_r3.model import Block
        if self.grid != 'pixel8' or self.stem.in_channels != 1:
            raise ValueError('Patch contrasts require the pixel8 value-only stem')
        if mode not in ('learned-position','alternating','position-alternating'):
            raise ValueError(mode)
        if mode in ('learned-position','position-alternating'):
            self.position = LearnedPatchPosition(self.position)
        if mode in ('alternating','position-alternating'):
            self.second_spectral = Block(384, 6).to(self.stem.weight.device)

    def widen_eight_head_model(self):
        from pd_here_geotoken_dualvit_r3.model import Block, grid_position
        from .scene_global_native import SpatialBlock

        device = self.stem.weight.device
        self.stem = nn.Conv2d(1,128,8,stride=8)
        self.band_condition = nn.Linear(15,128)
        self.position = LearnedPatchPosition(nn.Linear(4,128))
        self.spectral = Block(128,8)
        self.to_spatial = nn.Linear(128,512)
        self.blocks = nn.ModuleList([SpatialBlock(512,8) for _ in range(2)])
        self.second_spectral = Block(512,8)
        self.spatial_norm = nn.LayerNorm(512,eps=1e-6)
        self.source_weight = nn.Linear(15,512)
        self.target_weight = nn.Linear(15,512)
        nn.init.xavier_uniform_(self.target_weight.weight,gain=512**-.5)
        nn.init.zeros_(self.target_weight.bias)
        self.mask_token = nn.Parameter(torch.empty(1,1,512))
        nn.init.normal_(self.mask_token,std=.02)
        self.decoder_positions = grid_position((28,28),512)
        self.decoder = nn.Sequential(Block(512,8),Block(512,8),nn.LayerNorm(512))
        self.pixel_head = nn.Linear(512,64)
        self.to(device)

    def set_token_contrast(self, contrast):
        if contrast=='heads8':
            for layer in (self.spectral.attention,self.second_spectral.attention):
                layer.num_heads = 8
                layer.head_dim = layer.embed_dim//8
        elif contrast=='heads8-wide':
            self.widen_eight_head_model()
        elif contrast=='patch-direct':
            self.enable_v4_modulation('patch-direct')
        elif contrast in ('patch16','patch16-width256'):
            from pd_here_geotoken_dualvit_r3.model import grid_position
            device = self.pixel_head.weight.device
            self.stem = nn.Conv2d(1,64,16,stride=16,device='cpu').to(device)
            self.pixel_head = nn.Linear(384,256,device='cpu').to(device)
            self.position.table = nn.Parameter(self.position.table.new_zeros(14,14,64))
            self.decoder_positions = grid_position((14,14),384).to(device)
            if contrast=='patch16-width256':
                # Create the common 16px decoder head above from the same RNG state as patch16.
                from pd_here_geotoken_dualvit_r3.model import Block
                self.stem = nn.Conv2d(1,256,16,stride=16).to(device)
                self.band_condition = nn.Linear(15,256).to(device)
                self.position.geographic = nn.Linear(4,256).to(device)
                self.position.table = nn.Parameter(self.position.table.new_zeros(14,14,256))
                self.spectral = Block(256,4).to(device)
                self.to_spatial = nn.Linear(256,384).to(device)
        else:
            raise ValueError(contrast)

    def grid_edges(self,groups):
        bounds = super().grid_edges(groups)
        return tuple(a[::2] for a in bounds) if self.stem.kernel_size==(16,16) else bounds

    @torch.no_grad()
    def enable_v4_modulation(self, mode="multiply"):
        from encoder_v4.model import Descriptor
        device = self.stem.weight.device
        if mode not in ('multiply','additive','direct','linear-fields','patch-direct',*BAND_PATCH_HEADS):
            raise ValueError(mode)
        self.gain_mode = mode
        self.v4_descriptor = LinearPhysicalFields() if mode=='linear-fields' else Descriptor().to(device)
        width = 69 if mode=='linear-fields' else 64
        self.patch_gain = nn.Linear(width, 64*64, device=device)
        self.merge_gain = nn.Linear(width, 384, device=device)
        for head in (self.patch_gain, self.merge_gain):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        if mode=='patch-direct':
            self.patch_gain.bias.copy_(self.stem.weight.flatten())
            self.stem.register_parameter('weight',None)
            del self.merge_gain
        elif mode=='direct' or mode in BAND_PATCH_HEADS:
            self.patch_gain.bias.copy_(self.stem.weight.flatten())
            self.merge_gain.bias.copy_(self.source_weight.bias)
            self.stem.register_parameter('weight',None)
            del self.source_weight

        if mode in BAND_PATCH_HEADS:
            initial_matrix = self.patch_gain.bias.detach()
            self.band_patch_bias = nn.Linear(192,64,device=device)
            nn.init.zeros_(self.band_patch_bias.weight)
            self.band_patch_bias.bias.copy_(self.stem.bias)
            self.stem.register_parameter('bias',None)
            if mode=='band192-hidden256':
                final = nn.Linear(256,4096,device=device)
                self.patch_gain = nn.Sequential(nn.Linear(192,256,device=device),nn.GELU(),final)
            else:
                final = nn.Linear(192,4096,device=device)
                self.patch_gain = final
            nn.init.zeros_(final.weight)
            final.bias.copy_(initial_matrix)

    def enable_descriptor_trial(self,trial):
        if self.gain_mode!='band192-hidden256':
            raise ValueError('Descriptor trials start from the independent-band baseline')
        if trial in ('frozen-dinov2','frozen-dinov2-both-axes','frozen-dinov2-merge-before-space2'):
            self.load_dinov2_spatial_blocks()
            self.blocks.requires_grad_(False)
            self.merge_before_space2=trial=='frozen-dinov2-merge-before-space2'
            if trial=='frozen-dinov2-both-axes':
                self.band_lift=self.to_spatial
                self.to_spatial=nn.Identity()
                self.spectral=self.blocks[0]
                self.second_spectral=self.blocks[1]
            return
        if trial!='patch384':
            raise ValueError(trial)
        from pd_here_geotoken_dualvit_r3.model import Block
        device=self.pixel_head.weight.device
        # Initialize the generated affine map as a shared 8x8 patch projection.
        stem=nn.Conv2d(1,384,8,stride=8,device=device)
        output=nn.Linear(256,384*64,device=device)
        bias=nn.Linear(192,384,device=device)
        with torch.no_grad():
            output.weight.zero_()
            output.bias.copy_(stem.weight.flatten())
            bias.weight.zero_()
            bias.bias.copy_(stem.bias)
        stem.register_parameter('weight',None)
        stem.register_parameter('bias',None)
        self.stem=stem
        self.patch_gain[-1]=output
        self.band_patch_bias=bias
        self.position=LearnedPatchPosition(nn.Linear(4,384,device=device))
        self.band_condition=nn.Linear(15,384,device=device)
        self.spectral=Block(384,4).to(device)
        self.to_spatial=nn.Identity()

    def attention(self,block,value,keys,queries):
        if hasattr(self,'band_lift') and (block is self.spectral or block is self.second_spectral):
            if block is self.spectral:
                value=self.band_lift(value)
            if getattr(self,'compact_spatial',False) and bool(keys.all()):
                return torch.where(queries[...,None],block(value,None),0.)
            output=block(value,keys)
            return torch.where((queries & keys.any(-1,keepdim=True))[...,None],output,0.)
        return super().attention(block,value,keys,queries)

    def batched_band_weights(self, scenes, *, downsample=False):
        descriptor = self.v4_descriptor
        layouts = [scene.band_specs for scene in scenes]
        unique = tuple(dict.fromkeys(layouts))
        device = descriptor.scale.weight.device
        bands = tuple(dict.fromkeys(band for layout in unique for band in layout))
        band_id = {band: i for i, band in enumerate(bands)}
        indices = torch.tensor([[band_id[b] for b in layout] for layout in unique], device=device)
        fields = descriptor.field_features(bands)
        spec, spatial = descriptor.encode(bands, fields)
        joined = torch.cat(fields, -1)
        kernels = self.patch_gain(joined).unflatten(-1, (self.stem.out_channels, 64))
        biases = self.band_patch_bias(joined)
        spec = spec[indices]
        spec = spec + descriptor.spec_relation(spec)

        # Spatial attention sees one representative per distinct physical footprint in each layout.
        routes = [descriptor.spatial_groups(layout) for layout in unique]
        group_counts = [len(ids) for ids, _ in routes]
        max_count = max(group_counts)
        reps = [ids + [0] * (max_count - len(ids)) for ids, _ in routes]
        rows = torch.arange(len(unique), device=device)[:, None]
        group = spatial[indices[rows, torch.tensor(reps, device=device)]]
        counts = torch.tensor(group_counts, device=device)[:, None]
        valid = torch.arange(max_count, device=device) < counts
        group = group + descriptor.spatial_relation(group, valid=valid)
        spatial = group[rows, torch.tensor([route for _, route in routes], device=device)]
        joint = descriptor.joint(torch.cat((spec, spatial), -1))
        scale = descriptor.scale(group.masked_fill(~valid[..., None], 0.).sum(1) / counts)
        merge = self.merge_gain(joint + scale[:, None])
        layout_ids = {layout: i for i, layout in enumerate(unique)}
        order = torch.tensor([layout_ids[layout] for layout in layouts], device=device)
        ordered_merge=merge[order]
        if downsample and hasattr(self,'coarse_merge'):
            ordered_merge=(ordered_merge,self.coarse_merge(joint+scale[:,None])[order])
        if downsample and hasattr(self,'deep_merge'):
            ordered_merge+= (self.deep_merge(joint+scale[:,None])[order],)
        weights = kernels[indices[order]], biases[indices[order]], ordered_merge
        if downsample:
            down=self.down_kernel(joined)[indices[order]]
            if hasattr(self,'deep_kernel'):
                down=(down,self.deep_kernel(joined)[indices[order]])
            return *weights, down
        return weights

    def patch_embedding_weights(self,scenes,physics):
        if self.gain_mode not in BAND_PATCH_HEADS:
            kernel,merge = self.modulated_weights(scenes,physics)
            return kernel,self.stem.bias.expand(*physics.shape[:2],-1),merge
        descriptor = self.v4_descriptor
        with torch.autocast(device_type=physics.device.type,enabled=False):
            if getattr(self, 'fast_joint_inputs', False):
                return self.batched_band_weights(scenes)
            weights = {}
            for specs in dict.fromkeys(scene.band_specs for scene in scenes):
                fields = descriptor.field_features(specs)
                spectral,spatial = descriptor.encode(specs,fields)
                _,_,joint,scale = descriptor.related_bands(specs,(spectral,spatial))
                fields = torch.cat(fields,-1)
                weights[specs] = (self.patch_gain(fields).unflatten(-1,(self.stem.out_channels,64)),
                                  self.band_patch_bias(fields),self.merge_gain(joint + scale))
            return tuple(torch.stack(parts) for parts in zip(*(weights[s.band_specs] for s in scenes)))

    def modulated_weights(self, scenes, physics):
        if self.gain_mode in BAND_PATCH_HEADS:
            kernel,_,merge = self.patch_embedding_weights(scenes,physics)
            return kernel,merge
        # Only immutable metadata is shared. Each distinct band set gets its own attention.
        codes = {}
        with torch.autocast(device_type=physics.device.type, enabled=False):
            for scene in scenes:
                specs = scene.band_specs
                if len(specs) != physics.shape[1]:
                    raise ValueError('Expected ordered V4 physical metadata for every band')
                if self.gain_mode=='linear-fields' and specs not in codes:
                    codes[specs] = physics.new_tensor([self.v4_descriptor.features(b) for b in specs])
                if specs not in codes:
                    _, _, joint, scale = self.v4_descriptor.related_bands(specs)
                    codes[specs] = joint + scale
            code = torch.stack([codes[scene.band_specs] for scene in scenes])
            gain = self.patch_gain(code).unflatten(-1, (64, 64))
            if self.gain_mode!='patch-direct':
                merge_gain = self.merge_gain(code)
            if self.gain_mode=='direct':
                return gain, merge_gain
            if self.gain_mode!='patch-direct':
                base = self.stem.weight.flatten(1)
                kernel = base + gain if self.gain_mode=='additive' else base * (1 + gain)
        source = self.source_weight(physics)
        if self.gain_mode=='patch-direct':
            return gain, source
        delta = merge_gain.to(source.dtype)
        merge = source + delta if self.gain_mode=='additive' else source * (1 + delta)
        return kernel, merge

    @torch.no_grad()
    def enable_dense_band_projection(self):
        """Initially reproduce the diagonal merge; all matrix entries can then train."""
        old = self.source_weight
        width = old.out_features
        generator = nn.Linear(old.in_features, width*width, device=old.weight.device, dtype=old.weight.dtype)
        generator.weight.zero_()
        generator.bias.zero_()
        diagonal = torch.arange(width,device=old.weight.device)*(width+1)
        generator.weight.index_copy_(0,diagonal,old.weight)
        generator.bias.index_copy_(0,diagonal,old.bias)
        self.band_matrix = generator
        del self.source_weight

    def joint_content(self,states,active,physics,views):
        if not hasattr(self,'band_matrix'):
            return super().joint_content(states,active,physics,views)
        n,y,x,bands,width = states.shape
        if any(v.task != 'A' for v in views):
            raise ValueError('The dense band projection experiment uses A-only views')
        # physics[...,0] encodes log2(center wavelength); use the same order for matrix and inputs.
        order = physics[...,0].argsort(dim=1,stable=True)
        batch = torch.arange(n,device=states.device)[:,None]
        weights = self.band_matrix(physics[batch,order]).reshape(n,bands*width,width)
        ordered = states.permute(0,3,1,2,4)[batch,order].permute(0,2,3,1,4)
        return torch.bmm(ordered.reshape(n,y*x,bands*width),weights).reshape(n,y,x,width)

    def encode_bands(self, token, has, active, *, early_merge=None):
        if not hasattr(self, 'second_spectral'):
            return self.spatial_tokens(token, has)
        from .scene_adaptive_packed import axis_attention
        n, y, x, bands, width = token.shape
        per_band = token.permute(0, 3, 1, 2, 4).reshape(n*bands, y*x, width)
        keys = None if has is None else has.permute(0, 3, 1, 2).reshape(n*bands, y*x)
        first = self.blocks[0](self.to_spatial(per_band), keys)
        grid = first.reshape(n, bands, y, x, first.shape[-1]).permute(0, 2, 3, 1, 4)
        updated = axis_attention(self, self.second_spectral, grid, active)
        if early_merge is not None:
            joint=(updated * early_merge[:,None,None]).sum(dim=3).reshape(n,y*x,-1)
            spatial_keys=None if has is None else active.any(-1).reshape(n,y*x)
            return self.spatial_norm(self.blocks[1](joint,spatial_keys))
        per_band = updated.permute(0, 3, 1, 2, 4).reshape(n*bands, y*x, updated.shape[-1])
        return self.spatial_norm(self.blocks[1](per_band, keys))

    def project_native(self, views, physics, ny, nx):
        parents, bands = physics.shape[:2]
        features, support = [None] * bands, [None] * bands
        inputs = self.to_input_grid(views, physics)
        for gi, groups in enumerate(zip(*(v.groups for v in inputs), strict=True)):
            ids = groups[0].bands
            values = torch.cat([g.values for g in groups])
            seen = torch.cat([v.masks[gi] for v in inputs])
            raw = self.stem_input(values,seen)
            encoded = self.stem(raw).reshape(parents, len(ids), self.stem.out_channels, ny, nx)
            active = F.max_pool2d(seen[:,None].to(values.dtype), self.stem.kernel_size, self.stem.stride).reshape(parents, len(ids), ny, nx) > 0
            for i, band in enumerate(ids):
                features[band] = encoded[:, i].permute(0, 2, 3, 1)
                support[band] = active[:, i]
        return torch.stack(features, dim=-2), torch.stack(support, dim=-1)
