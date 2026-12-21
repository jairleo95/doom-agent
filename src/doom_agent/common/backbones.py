"""
Shared visual and sequence backbones for modern ViZDoom RL algorithms:
- RunningMeanStd: online observation/vector normalization
- VSimBaBlock: simplicity-bias residual block with LayerNorm (SimBa / V-SimBa)
- ImpalaConvEncoder: IMPALA ResNet visual encoder with optional multimodal vector fusion
- SelectiveSSMBlock / SelectiveSSMStack: pure-PyTorch Mamba-style gated diagonal SSM
  supporting episode-aware sequence rollouts and O(1) recurrent stepping.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RunningMeanStd(nn.Module):
    """Online running mean and variance normalizer stored in module buffers."""

    def __init__(self, shape: Tuple[int, ...], eps: float = 1e-4):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(eps, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.detach().float().reshape(-1, *self.mean.shape)
        if flat.shape[0] == 0:
            return
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        batch_count = float(flat.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * self.count * batch_count / tot_count

        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot_count, min=self.eps))
        self.count.copy_(tot_count)

    def normalize(self, x: torch.Tensor, clip: float = 10.0) -> torch.Tensor:
        normed = (x.float() - self.mean) / torch.sqrt(self.var + self.eps)
        return torch.clamp(normed, -clip, clip)


class VSimBaBlock(nn.Module):
    """
    Simplicity-bias residual MLP block (SimBa / V-SimBa):
    Pre-LayerNorm -> Inverted Bottleneck MLP -> Orthogonal Init + Residual Skip.
    """

    def __init__(self, dim: int, hidden_mult: int = 2):
        super().__init__()
        hidden_dim = dim * hidden_mult
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.orthogonal_(self.fc1.weight, gain=1.0)
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=0.1)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(self.fc1(h))
        return x + self.fc2(h)


class ImpalaResBlock(nn.Module):
    """Residual convolutional block from IMPALA architecture."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(x)
        h = F.relu(self.conv1(h))
        h = self.conv2(h)
        return x + h


class ImpalaConvEncoder(nn.Module):
    """
    IMPALA ResNet visual encoder stabilized with V-SimBa blocks and LayerNorm.
    Accepts images of shape `(B, H, W, C)` or `(B, T, H, W, C)` plus optional
    internal game telemetry vectors `(..., vector_dim)`.
    """

    def __init__(
        self,
        obs_shape: Tuple[int, int, int] = (64, 64, 3),
        embed_dim: int = 256,
        channels: Tuple[int, ...] = (32, 64, 64),
        vector_dim: int = 0,
        simba_blocks: int = 2,
    ):
        super().__init__()
        self.obs_shape = tuple(obs_shape)
        self.embed_dim = int(embed_dim)
        self.vector_dim = int(vector_dim)
        in_channels = self.obs_shape[-1]

        stages = []
        c_in = in_channels
        for c_out in channels:
            stages.append(
                nn.Sequential(
                    nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                    nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
                    ImpalaResBlock(c_out),
                    ImpalaResBlock(c_out),
                )
            )
            c_in = c_out
        self.conv_stages = nn.Sequential(*stages)

        # Infer flattened CNN output dimension dynamically for any resolution (64x64, 96x96, 128x128)
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, self.obs_shape[0], self.obs_shape[1])
            flat_dim = self.conv_stages(dummy).reshape(1, -1).shape[1]

        self.img_proj = nn.Sequential(
            nn.Linear(flat_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.SiLU(),
        )

        if self.vector_dim > 0:
            self.vec_rms = RunningMeanStd((self.vector_dim,))
            self.vec_proj = nn.Sequential(
                nn.Linear(self.vector_dim, self.embed_dim // 2),
                nn.LayerNorm(self.embed_dim // 2),
                nn.SiLU(),
            )
            self.fuse_proj = nn.Linear(self.embed_dim + self.embed_dim // 2, self.embed_dim)
        else:
            self.vec_rms = None
            self.vec_proj = None
            self.fuse_proj = None

        self.simba = nn.Sequential(*[VSimBaBlock(self.embed_dim) for _ in range(simba_blocks)])
        self.out_norm = nn.LayerNorm(self.embed_dim)

    def _encode_images(self, images: torch.Tensor) -> torch.Tensor:
        x = images.float()
        if x.max() > 1.5:
            x = x / 255.0
        # (N, H, W, C) -> (N, C, H, W)
        x = x.permute(0, 3, 1, 2).contiguous()
        feat = F.relu(self.conv_stages(x)).reshape(x.shape[0], -1)
        return self.img_proj(feat)

    def forward(
        self,
        images: torch.Tensor,
        vector: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        is_seq = images.ndim == 5
        if is_seq:
            b, t, h, w, c = images.shape
            flat_imgs = images.reshape(b * t, h, w, c)
        else:
            b, t = images.shape[0], 1
            flat_imgs = images

        feat = self._encode_images(flat_imgs)

        if self.vector_dim > 0:
            if vector is None:
                flat_vec = torch.zeros((feat.shape[0], self.vector_dim), device=feat.device, dtype=torch.float32)
            else:
                flat_vec = vector.reshape(feat.shape[0], self.vector_dim).float()
                if self.training:
                    self.vec_rms.update(flat_vec)
                flat_vec = self.vec_rms.normalize(flat_vec)
            vec_feat = self.vec_proj(flat_vec)
            feat = self.fuse_proj(torch.cat([feat, vec_feat], dim=-1))

        feat = self.out_norm(self.simba(feat))
        if is_seq:
            return feat.reshape(b, t, self.embed_dim)
        return feat


class SelectiveSSMBlock(nn.Module):
    """
    Pure-PyTorch Mamba-style gated diagonal Selective State-Space block.

    Maintains a diagonal latent memory state `h` of shape `(B, d_inner, d_state)`
    with input-dependent discretization step `delta`, input projection `B`,
    output projection `C`, and multiplicative SiLU gate `z`.
    """

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2):
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_inner = int(d_model * expand)

        self.norm = nn.LayerNorm(self.d_model)
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner)
        self.b_proj = nn.Linear(self.d_inner, self.d_state)
        self.c_proj = nn.Linear(self.d_inner, self.d_state)

        # Log-spaced negative diagonal decay rates (S4D / Mamba initialization)
        a_init = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.log_a = nn.Parameter(torch.log(a_init))
        self.skip_d = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, self.d_model)

    def initial_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((batch_size, self.d_inner, self.d_state), device=device, dtype=torch.float32)

    def step(
        self,
        x_t: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        reset: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-step O(1) recurrent transition for inference or latent imagination."""
        b = x_t.shape[0]
        if state is None:
            state = self.initial_state(b, x_t.device)
        if reset is not None:
            mask = (1.0 - reset.float()).view(b, 1, 1)
            state = state * mask

        h = self.norm(x_t)
        u, z = self.in_proj(h).chunk(2, dim=-1)
        u = F.silu(u)

        delta = F.softplus(self.dt_proj(u))                          # (B, d_inner)
        a_neg = -torch.exp(self.log_a)                               # (d_inner, d_state)
        a_bar = torch.exp(delta.unsqueeze(-1) * a_neg.unsqueeze(0))  # (B, d_inner, d_state)
        b_t = self.b_proj(u)                                         # (B, d_state)
        c_t = self.c_proj(u)                                         # (B, d_state)

        b_bar_u = (delta * u).unsqueeze(-1) * b_t.unsqueeze(1)       # (B, d_inner, d_state)
        next_state = a_bar * state + b_bar_u
        y = (next_state * c_t.unsqueeze(1)).sum(dim=-1) + self.skip_d * u
        out = x_t + self.out_proj(y * F.silu(z))
        return out, next_state

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        resets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Process sequence `(B, T, d_model)` with episode resets `(B, T)`."""
        b, t, _ = x.shape
        if state is None:
            state = self.initial_state(b, x.device)

        outputs = []
        curr_state = state
        for step_idx in range(t):
            r_t = resets[:, step_idx] if resets is not None else None
            out_t, curr_state = self.step(x[:, step_idx], curr_state, reset=r_t)
            outputs.append(out_t)
        return torch.stack(outputs, dim=1), curr_state


class SelectiveSSMStack(nn.Module):
    """Multi-layer Selective SSM stack managing per-layer recurrent states."""

    def __init__(self, d_model: int, n_layers: int = 2, d_state: int = 16, expand: int = 2):
        super().__init__()
        self.layers = nn.ModuleList(
            [SelectiveSSMBlock(d_model, d_state=d_state, expand=expand) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

    def initial_state(self, batch_size: int, device: torch.device) -> List[torch.Tensor]:
        return [layer.initial_state(batch_size, device) for layer in self.layers]

    def step(
        self,
        x_t: torch.Tensor,
        states: Optional[List[torch.Tensor]] = None,
        reset: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if states is None:
            states = self.initial_state(x_t.shape[0], x_t.device)
        next_states = []
        h = x_t
        for layer, s in zip(self.layers, states):
            h, ns = layer.step(h, s, reset=reset)
            next_states.append(ns)
        return self.final_norm(h), next_states

    def forward(
        self,
        x: torch.Tensor,
        states: Optional[List[torch.Tensor]] = None,
        resets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if states is None:
            states = self.initial_state(x.shape[0], x.device)
        next_states = []
        h = x
        for layer, s in zip(self.layers, states):
            h, ns = layer(h, s, resets=resets)
            next_states.append(ns)
        return self.final_norm(h), next_states
