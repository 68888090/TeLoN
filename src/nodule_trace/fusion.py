"""Current-visit + temporal evidence + text fusion during scale recurrence.

This module contains no image backbone or GRU. A future integrated model calls
its existing shared GRU, applies these blocks at scales 1/3/5, and passes the
returned conditioned history to the next scale. No Decoder is text-conditioned.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .losses import grouped_st


def masked_pool(tokens, valid):
    weight = valid.to(tokens.dtype).unsqueeze(-1)
    return (tokens*weight).sum(1)/weight.sum(1).clamp_min(1)


class BudgetedSpatialTokenizer(nn.Module):
    """Compress only a fusion branch before channel projection and attention.

    Grid size follows the actual D/H/W, capped per axis; never upsamples.
    The paired-local tokens must first be restored to their known source grid.
    Coordinates describe pooling-cell centers in a shared crop extent [-1,1].
    This is resolution-adaptive pooling, not query/GT-dependent token selection.
    """
    def __init__(self, in_channels, max_axis, dim=128):
        super().__init__()
        if not isinstance(max_axis, int) or max_axis < 1:
            raise ValueError('max_axis must be a positive integer')
        self.in_channels, self.max_axis = in_channels, max_axis
        self.feature_projection = nn.Linear(in_channels, dim)
        self.position_projection = nn.Linear(3, dim, bias=False)

    def forward(self, feature):
        if feature.ndim != 5 or feature.shape[1] != self.in_channels:
            raise ValueError('Expected [B,C,D,H,W] feature with configured channels')
        source_shape = tuple(feature.shape[-3:])
        if min(source_shape) < 1:
            raise ValueError('Empty spatial input')
        target_shape = tuple(min(size, self.max_axis) for size in source_shape)
        # Pool before projection so the 128-channel sequence is never expanded
        # to the original fine-resolution voxel count.
        pooled = F.adaptive_avg_pool3d(feature, target_shape)
        axes = []
        for size, target in zip(source_shape, target_shape):
            index = torch.arange(target, device=feature.device, dtype=torch.float32)
            start = torch.floor(index * size / target)
            end = torch.ceil((index+1) * size / target)
            axes.append((start+end)/size-1)
        coords = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1).reshape(-1,3)
        coords = coords.to(feature.dtype)
        tokens = self.feature_projection(pooled.flatten(2).transpose(1,2))
        tokens = tokens + self.position_projection(coords)[None]
        return dict(tokens=tokens, spatial_shape=target_shape,
                    positions=coords, max_tokens=self.max_axis**3)


class TriStreamFusionBlock(nn.Module):
    def __init__(self, dim=128, hidden=256, heads=4, dropout=.1, feedback_initial=.01):
        super().__init__()
        self.dim, self.hidden = dim, hidden
        self.types = nn.Embedding(3, dim)  # Current, temporal-local, history.
        self.history_in = nn.Linear(hidden, dim)
        self.visual_norm = nn.LayerNorm(dim)
        self.text_norm = nn.LayerNorm(dim)
        self.visual_reads_text = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.text_reads_visual = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        def ffn():
            return nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,dim*4),nn.SiLU(),
                                 nn.Dropout(dropout),nn.Linear(dim*4,dim))
        self.visual_ffn, self.text_ffn = ffn(), ffn()
        self.history_delta = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,hidden),nn.Tanh())
        self.feedback_logit = nn.Parameter(torch.tensor(math.log(feedback_initial/(1-feedback_initial))))

    def forward(self, current, text, text_valid, history=None, temporal=None,
                current_valid=None, temporal_valid=None, has_previous=None):
        if current.ndim!=3 or text.ndim!=3 or current.shape[-1]!=self.dim or text.shape[-1]!=self.dim:
            raise ValueError('Expected [B,N,128] current and text tokens')
        batch, n_current, _ = current.shape
        if text.shape[0]!=batch or text_valid.shape!=text.shape[:2]:
            raise ValueError('Text mask or batch mismatch')
        current_valid = (torch.ones(current.shape[:2],dtype=torch.bool,device=current.device)
                         if current_valid is None else current_valid.bool())
        text_valid = text_valid.bool()
        if not current_valid.any(1).all() or not text_valid.any(1).all():
            raise ValueError('Every case needs a valid current image token and text token')
        has_previous = (torch.full((batch,),history is not None,dtype=torch.bool,device=current.device)
                        if has_previous is None else has_previous.bool())
        if has_previous.shape!=(batch,): raise ValueError('Invalid previous-visit presence mask')
        if history is None:
            if has_previous.any(): raise ValueError('Previous visit declared without temporal history')
            history = current.new_zeros(batch,self.hidden)
        if history.shape!=(batch,self.hidden): raise ValueError('Invalid GRU history shape')
        if temporal is None:
            if has_previous.any(): raise ValueError('Previous visit declared without local paired evidence')
            temporal = current.new_zeros(batch,0,self.dim)
        if temporal.ndim!=3 or temporal.shape[0]!=batch or temporal.shape[-1]!=self.dim:
            raise ValueError('Invalid paired local token shape')
        temporal_valid = (torch.ones(temporal.shape[:2],dtype=torch.bool,device=current.device)
                          if temporal_valid is None else temporal_valid.bool())
        temporal_valid = temporal_valid & has_previous[:,None]
        history_valid = has_previous[:,None]
        # All concat dimensions here are sequence/token dimensions, never a
        # replacement of spatial evidence by image prediction probabilities.
        memory = torch.cat((current+self.types.weight[0],
                            temporal+self.types.weight[1],
                            self.history_in(history)[:,None]+self.types.weight[2]),1)
        valid = torch.cat((current_valid,temporal_valid,history_valid),1)
        memory = memory.masked_fill(~valid[:,:,None],0)
        # Zero PAD inputs before projections, not just when pooling, so PAD
        # content cannot affect keys/values or parameter gradients.
        text = text.masked_fill(~text_valid[:,:,None],0)
        v,t = self.visual_norm(memory),self.text_norm(text)
        delta_v = self.visual_reads_text(v,t,t,key_padding_mask=~text_valid,need_weights=False)[0]
        delta_t = self.text_reads_visual(t,v,v,key_padding_mask=~valid,need_weights=False)[0]
        visual, language = memory+delta_v, text+delta_t
        visual = (visual+self.visual_ffn(visual)).masked_fill(~valid[:,:,None],0)
        language = (language+self.text_ffn(language)).masked_fill(~text_valid[:,:,None],0)
        single_summary = masked_pool(visual[:,:n_current],current_valid)
        temporal_summary = masked_pool(visual[:,n_current:],valid[:,n_current:])
        # One conditioned state is fed into the SAME image GRU at the next scale.
        conditioned_history = history+self.feedback_logit.sigmoid()*self.history_delta(temporal_summary)*has_previous[:,None]
        # A truly single-visit case has no fabricated temporal state.
        conditioned_history = torch.where(has_previous[:,None],conditioned_history,torch.zeros_like(conditioned_history))
        text_summary = masked_pool(language,text_valid)
        return dict(text_tokens=language,visual_tokens=visual,visual_valid=valid,
                    current_summary=single_summary,temporal_summary=temporal_summary,
                    history=conditioned_history,text_summary=text_summary,
                    latent_input=torch.cat((single_summary,conditioned_history,text_summary),-1))


class SharedQueryStateHead(nn.Module):
    """A single posterior/readout shared by scales and query combinations."""
    def __init__(self, dropout=.1):
        super().__init__()
        self.posterior = nn.Sequential(nn.LayerNorm(512),nn.Linear(512,512),nn.SiLU(),nn.Linear(512,512))
        self.context = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,128))
        self.match = nn.Sequential(nn.LayerNorm(640),nn.Linear(640,256),nn.SiLU(),
                                   nn.Dropout(dropout),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,1))

    def forward(self, fused, deterministic=False):
        logits = self.posterior(fused['latent_input']).reshape(-1,32,16)
        z, probability = grouped_st(logits,deterministic=deterministic)
        c = self.context(fused['text_summary'])
        state = torch.cat((c,z.flatten(-2)),-1)
        return dict(state=state,z=z,categorical_probability=probability,
                    match_logit=self.match(state).squeeze(-1))
