"""Image branch for the frozen B/E7 model."""
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F
from monai.networks.nets import SwinUNETR

CHANNELS = (384, 192, 96, 48, 48)
BANKS = ("mass", "solid", "identity", "morphology")
TOKEN_GRIDS = (4, 4, 8, 8, 16)


class ChannelAttention3D(nn.Module):
    """Mask 引导通道注意力 (Mask-SE): Masked Average Pooling + 残差软引导.

    标准 cSE 用 GAP, 在 3D 肺结节 (结节占比<0.4%) 上会被背景淹没.
    改用 Mask 加权平均池化: 仅在 Mask 覆盖的 ROI 区域统计通道响应.

    z_c = sum(X * M) / (sum(M) + eps)  # Mask 加权池化
    w_c = sigmoid(MLP(z))
    输出 = x * (1 + alpha * w_c)  # 残差软引导, 无清零风险
    """

    def __init__(self, channels: int, reduction: int = 4, alpha_init: float = 0.5,
                 use_mask_prior: bool = True):
        super().__init__()
        self.use_mask_prior = use_mask_prior
        hidden = max(channels // reduction, 4)
        # MLP: 通道统计 → 权重
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()
        # 可学习残差权重 alpha
        self.alpha = nn.Parameter(torch.tensor(alpha_init))

    def forward(self, x, mask_prior: Optional[torch.Tensor] = None):
        """
        Args:
            x: (B, C, D, H, W)
            mask_prior: (B, 1, D, H, W) or None, 已下采样到 x 尺寸
        Returns:
            (B, C, D, H, W) 残差软引导后的特征
        """
        b, c = x.shape[:2]
        if self.use_mask_prior and mask_prior is not None:
            # Mask 加权平均池化 (Masked Average Pooling)
            # 仅在 Mask 覆盖区域统计通道响应, 避免背景淹没
            mask_sum = mask_prior.sum(dim=[2, 3, 4], keepdim=True) + 1e-5  # (B, 1, 1, 1, 1)
            z = (x * mask_prior).sum(dim=[2, 3, 4], keepdim=True) / mask_sum  # (B, C, 1, 1, 1)
        else:
            # fallback: 标准 GAP
            z = x.mean(dim=[2, 3, 4], keepdim=True)  # (B, C, 1, 1, 1)
        z = z.view(b, c)
        w = self.sigmoid(self.fc(z)).view(b, c, 1, 1, 1)
        # 残差软引导: x * (1 + alpha * w), 无 mask 区特征 100% 通过
        return x * (1.0 + self.alpha * w)

class SpatialAttention3D(nn.Module):
    """空间注意力 (sSE): CT-Mask 联合校准 + 残差软引导.

    不直接用原始粗 mask, 而是 cat[CT_feat_pool, mask] → conv → 动态注意力.
    结合 CT 灰度梯度修正 mask 误差 (mask=0 但 CT 有边缘 → 卷积自动提升权重).
    用残差软引导: x * (1 + alpha * w_s), 无清零风险.
    """

    def __init__(self, kernel_size: int = 3, use_mask_prior: bool = True, alpha_init: float = 0.5):
        super().__init__()
        self.use_mask_prior = use_mask_prior
        padding = kernel_size // 2
        # CT 特征 channel pool (avg+max) → 2ch
        # 若用 mask prior: cat[2ch_ct_pool, 1ch_mask] = 3ch → conv → 1ch
        # 若不用: 2ch → conv → 1ch
        in_ch = 3 if use_mask_prior else 2
        self.conv = nn.Conv3d(in_ch, 1, kernel_size=kernel_size, padding=padding, bias=False)
        # mask 软化 (高斯模糊, 边界过渡带)
        if use_mask_prior:
            # 用 depthwise conv 模拟 3D 高斯模糊 (kernel=5, sigma~1)
            self.mask_blur = nn.Conv3d(1, 1, kernel_size=5, padding=2, bias=False)
            # 初始化为近似高斯核
            with torch.no_grad():
                k = torch.zeros(5, 5, 5)
                c = 2
                for i in range(5):
                    for j in range(5):
                        for l in range(5):
                            k[i, j, l] = torch.exp(torch.tensor(-((i-c)**2 + (j-c)**2 + (l-c)**2) / 2.0))
                k = k / k.sum()
                self.mask_blur.weight.data = k.view(1, 1, 5, 5, 5)
        self.sigmoid = nn.Sigmoid()
        # 可学习残差权重 alpha
        self.alpha = nn.Parameter(torch.tensor(alpha_init))

    def forward(self, x, mask_prior: Optional[torch.Tensor] = None):
        # x: (B, C, D, H, W)
        avg_pool = x.mean(dim=1, keepdim=True)  # (B, 1, D, H, W)
        max_pool = x.max(dim=1, keepdim=True)[0]  # (B, 1, D, H, W)
        if self.use_mask_prior and mask_prior is not None:
            # mask 软化 (高斯模糊, 形成过渡缓冲区)
            mask_soft = self.mask_blur(mask_prior)
            cat = torch.cat([avg_pool, max_pool, mask_soft], dim=1)  # (B, 3, D, H, W)
        else:
            cat = torch.cat([avg_pool, max_pool], dim=1)  # (B, 2, D, H, W)
        w = self.conv(cat)  # (B, 1, D, H, W)
        w = self.sigmoid(w)
        # 残差软引导: x * (1 + alpha * w), 无 mask 区特征 100% 通过
        return x * (1.0 + self.alpha * w)

class scSE3D(nn.Module):
    """scSE 模块: 并行通道注意力 + 空间注意力 (可含 mask 先验).

    残差软引导版本 (无硬相乘清零风险):
      cSE: x * (1 + alpha_c * w_c)
      sSE: x * (1 + alpha_s * w_s)
      输出 = cSE(x) + sSE(x) - x  (去重 x, 避免重复加)
    或简化: 输出 = x + alpha_c * x*w_c + alpha_s * x*w_s
    """

    def __init__(self, channels: int, use_mask_prior: bool = True, alpha_init: float = 0.5):
        super().__init__()
        self.cSE = ChannelAttention3D(channels, alpha_init=alpha_init,
                                       use_mask_prior=use_mask_prior)
        self.sSE = SpatialAttention3D(use_mask_prior=use_mask_prior, alpha_init=alpha_init)

    def forward(self, x, mask_prior: Optional[torch.Tensor] = None):
        """
        Args:
            x: (B, C, D, H, W)
            mask_prior: (B, 1, D, H, W) or None, 已下采样到 x 尺寸
        Returns:
            filtered: (B, C, D, H, W)
        """
        # cSE 和 sSE 都用 mask_prior (cSE 做 Masked Pooling, sSE 做 CT-Mask 联合校准)
        f_c = self.cSE(x, mask_prior)  # x * (1 + alpha_c * w_c)
        f_s = self.sSE(x, mask_prior)  # x * (1 + alpha_s * w_s)
        # 去重: x + alpha_c*x*w_c + alpha_s*x*w_s
        return f_c + f_s - x

def symlog(x):
    # Use where for the correct derivative at zero (sign(x)*log1p(abs(x))
    # as written naively has a zero autograd derivative exactly at zero).
    return torch.where(x >= 0, x.clamp_min(0).log1p(), -(-x).clamp_min(0).log1p())

class SymexpTwoHot(nn.Module):
    def __init__(self, bin_values):
        super().__init__()
        values = torch.as_tensor(bin_values, dtype=torch.float32)
        if values.ndim != 1 or len(values) < 3 or not torch.isfinite(values).all() or not (values.diff() > 0).all():
            raise ValueError('Provide the finalized, finite, strictly increasing MASS_BIN_SPEC values')
        self.register_buffer('bins', values.clone())

    def target(self, mass):
        x = mass.detach().float()
        if not torch.isfinite(x).all():
            raise ValueError('Mask unknown mass labels before encoding')
        if ((x < self.bins[0]) | (x > self.bins[-1])).any():
            raise ValueError('Mass target outside configured support; refit support on TRAINING endpoints')
        upper = torch.searchsorted(self.bins, x.contiguous()).clamp(1, len(self.bins) - 1)
        lower = upper - 1
        weight = (x - self.bins[lower]) / (self.bins[upper] - self.bins[lower])
        y = torch.zeros((*x.shape, len(self.bins)), dtype=torch.float32, device=x.device)
        y.scatter_add_(-1, lower.unsqueeze(-1), (1 - weight).unsqueeze(-1))
        y.scatter_add_(-1, upper.unsqueeze(-1), weight.unsqueeze(-1))
        return y

    def loss(self, logits, mass):
        return -(self.target(mass) * F.log_softmax(logits.float(), dim=-1)).sum(-1)

    def predict(self, logits):
        p = logits.float().softmax(-1)
        # Float64 accumulation is tiny (B x511) and handles asymmetric signed
        # support without the cancellation assumptions of symmetric-bin code.
        return (p.double() * self.bins.double()).sum(-1).float()

    def context(self, logits):
        # A bounded transformed-space statistic for temporal conditioning;
        # physical mass output still uses predict(), not inverse(mean(symlog)).
        return (logits.float().softmax(-1) * symlog(self.bins)).sum(-1) / symlog(self.bins).abs().max()

def mask_pool(feat, mask):
    w = F.adaptive_avg_pool3d(mask.float(), feat.shape[2:])
    return (feat.float() * w).sum((2, 3, 4)) / w.sum((2, 3, 4)).clamp_min(1e-6)

class MassHead(nn.Module):
    def __init__(self, channels, bins, dim=128, physical_scale=12.):
        super().__init__()
        self.physical_scale = physical_scale
        self.mlp = nn.Sequential(nn.LayerNorm(2 * channels + 4),
                                  nn.Linear(2 * channels + 4, dim), nn.SiLU(), nn.Linear(dim, bins))

    def forward(self, feat, mask_logits, hu):
        prob = mask_logits.float().sigmoid()
        volume = prob.sum((1, 2, 3, 4))
        mass = (prob * (hu / 1000 + 1)).sum((1, 2, 3, 4))
        mean_hu = (prob * hu).sum((1, 2, 3, 4)) / volume.clamp_min(1e-6)
        mean2 = (prob * hu.square()).sum((1, 2, 3, 4)) / volume.clamp_min(1e-6)
        std = (mean2 - mean_hu.square()).clamp_min(1e-6).sqrt()
        physics = torch.stack((volume.log1p() / 10, symlog(mass) / self.physical_scale,
                               mean_hu / 1000, std / 1000), dim=1)
        vector = torch.cat((feat.float().mean((2, 3, 4)), mask_pool(feat, prob), physics), dim=1)
        return self.mlp(vector), mass

def weighted_pool(f, w):
    w=F.adaptive_avg_pool3d(w.float(),f.shape[2:])
    return (f.float()*w).sum((2,3,4))/w.sum((2,3,4)).clamp_min(1e-6)

def dilation(prob,radius):
    # Separable cuboid max pooling is exact and avoids a 17^3 kernel.
    for axis in range(3):
        kernel=[1,1,1];padding=[0,0,0]
        kernel[axis]=2*radius+1;padding[axis]=radius
        prob=F.max_pool3d(prob,tuple(kernel),1,tuple(padding))
    return prob

class ScaleTaskFeatures(nn.Module):
    def __init__(self, channels, token_dim=128, dim=256, morphology=True):
        super().__init__()
        self.names=BANKS if morphology else BANKS[:-1]
        self.proj=nn.Linear(channels,token_dim)
        axis=torch.linspace(-1,1,4)
        self.register_buffer('position',torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),-1).reshape(64,3))
        self.position_proj=nn.Linear(3,token_dim,bias=False)
        self.adapters=nn.ModuleDict({k:nn.Sequential(nn.LayerNorm(token_dim),nn.Linear(token_dim,32),nn.SiLU(),nn.Linear(32,token_dim)) for k in self.names})
        self.queries=nn.ParameterDict({k:nn.Parameter(torch.randn(4,token_dim)*.02) for k in self.names})
        self.vector=nn.ModuleDict({k:nn.Sequential(nn.LayerNorm(4*channels+4*token_dim+8),
                    nn.Linear(4*channels+4*token_dim+8,dim),nn.SiLU(),nn.LayerNorm(dim)) for k in self.names})

    def forward(self,f,prob,hu,mass):
        tokens=self.proj(F.adaptive_avg_pool3d(f,4).flatten(2).transpose(1,2))+self.position_proj(self.position)
        dilated=dilation(prob,3)
        erosion=1-dilation(1-prob,1)
        boundary=(dilated-erosion).clamp_min(0)
        context=(dilation(prob,8)-dilated).clamp_min(0)
        volume=prob.sum((1,2,3,4)).clamp_min(1e-6)
        mean=(prob*hu).sum((1,2,3,4))/volume
        std=((prob*hu.square()).sum((1,2,3,4))/volume-mean.square()).clamp_min(1e-6).sqrt()
        dense1=(prob*((hu+300)/50).sigmoid()).sum((1,2,3,4))/volume
        dense2=(prob*((hu+100)/50).sigmoid()).sum((1,2,3,4))/volume
        confidence=(prob.square()).sum((1,2,3,4))/volume
        physics=torch.stack((volume.log1p()/10,mean/1000,std/1000,dense1,dense2,
                             symlog(mass)/12,confidence,(prob*(hu/1000+1)).sum((1,2,3,4)).abs().log1p()/12),-1)
        # Weighted summaries use the original decoder resolution. Fine boundary
        # features are not restricted to the coarse 4^3 temporal token grid.
        full=f.float()
        pooled=torch.cat((weighted_pool(full,prob),weighted_pool(full,boundary),weighted_pool(full,context),full.mean((2,3,4))),1)
        bank,vector={},{}
        lesion_weights=F.adaptive_avg_pool3d(prob,4).flatten(2).transpose(1,2)
        for name in self.names:
            t=tokens+self.adapters[name](tokens)
            scores=torch.einsum('qd,bnd->bqn',self.queries[name],t)/t.shape[-1]**.5
            if name in ('mass','solid'):
                scores=scores+lesion_weights.squeeze(-1).clamp_min(1e-4).log()[:,None,:]
            summary=torch.einsum('bqn,bnd->bqd',scores.float().softmax(-1).to(t.dtype),t).flatten(1)
            # Identity receives no mass/HU delta shortcut, but keeps appearance
            # and surrounding anatomical context through its image features.
            phys=physics if name!='identity' else torch.zeros_like(physics)
            vector[name]=self.vector[name](torch.cat((pooled,summary,phys),1))
            bank[name]=t
        return bank,vector

class VisitTokens(nn.Module):
    def __init__(self, channels, grid, dim=128):
        super().__init__()
        self.grid = grid
        self.project = nn.Linear(channels, dim)
        axis = torch.linspace(-1, 1, grid)
        xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1)
        self.register_buffer('position', xyz.reshape(-1, 3))
        self.position_project = nn.Linear(3, dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, features):
        spatial = F.adaptive_avg_pool3d(features, self.grid)
        tokens = self.project(spatial.flatten(2).transpose(1, 2))
        return self.norm(tokens.float() + self.position_project(self.position).float())

class CommonPairScale(nn.Module):
    """Late-anchored local change evidence with soft early correspondence."""
    def __init__(self, grid, token_dim=128, hidden_dim=256):
        super().__init__()
        self.grid = grid
        self.norm = nn.LayerNorm(token_dim)
        self.early_to_late = nn.MultiheadAttention(token_dim, 4, batch_first=True)
        self.local_mix = nn.Sequential(nn.LayerNorm(5*token_dim),
            nn.Linear(5*token_dim, token_dim), nn.SiLU(), nn.LayerNorm(token_dim))
        self.pool_query = nn.Parameter(torch.randn(token_dim)*.02)
        # Four continuous measurements per phase, signed/absolute deltas,
        # and relative mass. All are predictions, never clinical targets.
        self.evidence = nn.Sequential(nn.LayerNorm(token_dim+17),
            nn.Linear(token_dim+17, hidden_dim), nn.SiLU(), nn.LayerNorm(hidden_dim))

    def forward(self, early, late, context):
        a, b = self.norm(early.float()), self.norm(late.float())
        # Keep fine late-grid evidence; a coarse memory bounds attention cost.
        small = F.adaptive_avg_pool3d(
            a.transpose(1, 2).reshape(len(a), a.shape[-1], self.grid, self.grid, self.grid), 4)
        memory = small.flatten(2).transpose(1, 2)
        aligned = self.early_to_late(b, memory, memory, need_weights=False)[0]
        delta = b-aligned
        local = self.local_mix(torch.cat((b, aligned, delta, delta.abs(), b*aligned), -1))
        scores = (local*self.pool_query).sum(-1)/local.shape[-1]**.5
        pooled = (scores.float().softmax(-1).unsqueeze(-1)*local.float()).sum(1)
        evidence = self.evidence(torch.cat((pooled, context.float()), -1))
        return local, evidence

def grouped_presence_logit(density_logits):
    if density_logits.shape[-1] != 3:
        raise ValueError('Expected logits in GGN, PSN, solid order')
    logits = density_logits.float()
    return torch.logsumexp(logits[..., 1:], dim=-1)-logits[..., 0]


class ImageBranch(nn.Module):
    """Construct the checkpoint topology without reading ancestral datasets."""
    def __init__(self, mass_bins):
        super().__init__()
        self.dim = 256
        self.use_mask_prior = True
        self.swin = SwinUNETR(
            img_size=(64, 64, 64), in_channels=1, out_channels=1,
            feature_size=48, use_checkpoint=False,
        )
        self.scSE = nn.ModuleList(scSE3D(ch, use_mask_prior=True) for ch in (48, 48, 96, 192))
        self.seg_aux = nn.ModuleList(nn.Conv3d(ch, 1, 1) for ch in CHANNELS[:-1])
        self.mass_distribution = SymexpTwoHot(mass_bins)
        self.mass_heads = nn.ModuleList(MassHead(ch, len(mass_bins)) for ch in CHANNELS)
        self.task_features = nn.ModuleList(
            ScaleTaskFeatures(ch, morphology=i >= 2) for i, ch in enumerate(CHANNELS)
        )
        for module in self.task_features:
            module.names = tuple(name for name in module.names if name != 'identity')
            for values in (module.adapters, module.queries, module.vector):
                del values['identity']
        self.mass_residual = nn.ModuleList(nn.Linear(256, len(mass_bins)) for _ in CHANNELS)
        self.density_heads = nn.ModuleList(nn.Linear(256, 3) for _ in CHANNELS)
        self.sign_heads = nn.ModuleList(nn.Linear(256, 3) for _ in range(3))
        self.sign_scale_logits = nn.Parameter(torch.zeros(3))
        self.sign_final = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 3))
        self.visit_tokens = nn.ModuleList(VisitTokens(ch, g) for ch, g in zip(CHANNELS, TOKEN_GRIDS))
        self.common_interactions = nn.ModuleList(CommonPairScale(g) for g in TOKEN_GRIDS)
        self.shared_temporal_gru = nn.GRUCell(256, 256)
        self.change_heads = nn.ModuleDict({
            name: nn.ModuleList(
                nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1))
                for _ in CHANNELS
            ) for name in ('growth', 'solid_change')
        })
        self.pair_readout = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1))

    def forward_single(self, x):
        if x.ndim != 5 or x.shape[1:] != (2, 64, 64, 64):
            raise ValueError('Expected unchanged CT/prior 1mm64cube input')
        ct, prior = x[:, :1], x[:, 1:2]
        if not torch.isfinite(x).all() or ct.min() < -1e-6 or ct.max() > 1+1e-6:
            raise ValueError('Invalid frozen input normalization')
        hidden = self.swin.swinViT(ct, self.swin.normalize)
        enc = [self.swin.encoder1(ct), self.swin.encoder2(hidden[0]),
               self.swin.encoder3(hidden[1]), self.swin.encoder4(hidden[2])]
        skips = []
        for e, attention in zip(enc, self.scSE):
            mask = F.adaptive_avg_pool3d(prior, e.shape[2:])
            skips.append(attention(e, mask) if self.use_mask_prior else attention(e))
        bottleneck = self.swin.encoder10(hidden[4])
        z = self.swin.decoder5(bottleneck, hidden[3]); feats = [z]
        for decoder, skip in zip((self.swin.decoder4, self.swin.decoder3, self.swin.decoder2, self.swin.decoder1), reversed(skips)):
            z = decoder(z, skip); feats.append(z)
        logits = [head(f) for head, f in zip(self.seg_aux, feats[:-1])] + [self.swin.out(feats[-1])]
        masks = [F.interpolate(v, (64, 64, 64), mode='trilinear', align_corners=False)
                 if v.shape[2:] != (64, 64, 64) else v for v in logits]
        hu = (ct.float()*1844-1024).clamp(-1024, 600)
        mass_logits, integral = zip(*(head(f, mask, hu) for head, f, mask in zip(self.mass_heads, feats, masks)))
        out = dict(features=feats, seg_logits=masks, mass_logits=list(mass_logits),
                   mass=[self.mass_distribution.predict(v) for v in mass_logits],
                   mask_integrated_soft_mass=list(integral), bottleneck=bottleneck)
        vectors = {k: [] for k in BANKS}
        density, presence, context = [], [], []
        for i, (f, mask, module) in enumerate(zip(feats, masks, self.task_features)):
            _, values = module(f, mask.float().sigmoid(), hu, out['mass'][i])
            for k in BANKS: vectors[k].append(values.get(k))
            out['mass_logits'][i] = out['mass_logits'][i] + self.mass_residual[i](values['mass'])
            out['mass'][i] = self.mass_distribution.predict(out['mass_logits'][i])
            density.append(self.density_heads[i](values['solid']))
            presence.append(grouped_presence_logit(density[-1]))
            p = presence[-1].sigmoid()
            probs = out['mass_logits'][i].float().softmax(-1)
            std = ((probs.double()*self.mass_distribution.bins.double().square()).sum(-1)
                   -out['mass'][i].double().square()).clamp_min(0).sqrt().float()
            # Preserve the interface width while removing dependence on the
            # now-untrained fraction/diameter heads. Fourth channel is the
            # Bernoulli uncertainty, not a solid diameter or clinical label.
            context.append(torch.stack((symlog(out['mass'][i])/12, symlog(std)/12,
                                        p, p*(1-p), out['mass'][i]), -1))
        aux = [h(v) for h, v in zip(self.sign_heads, vectors['morphology'][2:])]
        sign_vector = sum(w*v for w, v in zip(self.sign_scale_logits.float().softmax(0), vectors['morphology'][2:]))
        out.update(density_logits=density, solid_presence_logits=presence,
                   sign_aux_logits=aux, sign_logits=self.sign_final(sign_vector),
                   temporal_context=context,
                   shared_visit_tokens=[module(f) for module, f in zip(self.visit_tokens, feats)])
        return out

    def cached_visit(self, out):
        return dict(tokens=out['shared_visit_tokens'],context=out['temporal_context'],bottleneck=out['bottleneck'])

    @staticmethod
    def common_context(a,b):
        x,y=a[:,:4],b[:,:4];delta=y-x
        good=a[:,4].abs()>1e-3
        denominator=torch.where(good,a[:,4],torch.ones_like(a[:,4]))
        relative=torch.where(good,(b[:,4]-a[:,4])/denominator,torch.zeros_like(denominator)).clamp(-3,3)/3
        return torch.cat((x,y,delta,delta.abs(),relative[:,None]),-1)

    def pair_from_cache(self,a,b):
        state=a['bottleneck'].new_zeros((len(a['bottleneck']),self.dim))
        histories=[];local_tokens=[];outputs={k:[] for k in ('growth','solid_change')}
        for i,module in enumerate(self.common_interactions):
            local,evidence=module(a['tokens'][i],b['tokens'][i],self.common_context(a['context'][i],b['context'][i]))
            state=self.shared_temporal_gru(evidence,state)
            histories.append(state);local_tokens.append(local)
            for task in outputs:outputs[task].append(self.change_heads[task][i](state).squeeze(-1))
        outputs['pair']=[self.pair_readout(state).squeeze(-1)]
        return dict(logits=outputs,shared_temporal_states=histories,shared_temporal_local_tokens=local_tokens)
