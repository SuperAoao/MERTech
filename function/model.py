import torch.nn.functional as F
import sys
sys.path.append('../fun')
import torch
from typing import Optional
from transformers import AutoModel
from torch import nn
import config

class TemporalPyramidTransformer(nn.Module):
    """
    Option A: produce x_fused with same shape as input x: [B, T, D].

    - Build a temporal pyramid by strided conv downsampling over time.
    - Apply Transformer encoder at each level (cheaper at coarse levels).
    - Fuse coarse->fine via upsample + residual add.
    """

    def __init__(
        self,
        d_model: int,
        num_levels: int = 3,
        num_layers_per_level: int = 1,
        nhead: int = 8,
        dropout: float = 0.1,
        res_gate_mode: Optional[str] = None,
        res_gate_value: Optional[float] = None,
    ):
        super().__init__()
        if num_levels < 1:
            raise ValueError("num_levels must be >= 1")
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")

        self.d_model = d_model
        self.num_levels = num_levels
        mode = (res_gate_mode or getattr(config, "FPT_RES_GATE_MODE", "learnable")).lower()
        if mode not in ("learnable", "fixed"):
            raise ValueError(f"res_gate_mode must be learnable|fixed, got {mode!r}")
        self.res_gate_mode = mode
        self.res_gate_value = float(
            res_gate_value
            if res_gate_value is not None
            else getattr(config, "FPT_RES_GATE_VALUE", 1.0)
        )

        # Downsample along time (T) while keeping channel dim (D).
        # Operates on [B, D, T] for Conv1d.
        self.down = nn.ModuleList(
            [
                nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)
                for _ in range(num_levels - 1)
            ]
        )

        # Per-level Transformer encoders over [B, T_level, D].
        self.encoders = nn.ModuleList()
        for _ in range(num_levels):
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=4 * d_model,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            self.encoders.append(nn.TransformerEncoder(layer, num_layers=num_layers_per_level))

        # Light normalization + residual gating for stability.
        self.norm_in = nn.LayerNorm(d_model)
        self.norm_out = nn.LayerNorm(d_model)
        if self.res_gate_mode == "learnable":
            self.res_gate = nn.Parameter(torch.tensor(0.0))
        else:
            # Ablation A: fixed multiplier (1.0 => x + fused), no learnable gate.
            self.register_buffer(
                "res_gate", torch.tensor(self.res_gate_value), persistent=False
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, D] -> x_fused: [B, T, D]
        """
        if x.dim() != 3:
            raise ValueError(f"Expected x to be [B, T, D], got shape {tuple(x.shape)}")

        x0 = self.norm_in(x)
        feats = [x0]

        # Build pyramid
        h = x0.transpose(1, 2)  # [B, D, T]
        for down in self.down:
            h = down(h)  # [B, D, T/2]
            feats.append(h.transpose(1, 2))  # [B, T_level, D]

        # Intra-level encoding
        feats = [enc(f) for enc, f in zip(self.encoders, feats)]

        # Top-down fusion (coarse -> fine)
        fused = feats[-1]
        for lvl in range(self.num_levels - 2, -1, -1):
            target_len = feats[lvl].shape[1]
            # Upsample coarse sequence to match fine length.
            up = F.interpolate(
                fused.transpose(1, 2), size=target_len, mode="linear", align_corners=False
            ).transpose(1, 2)
            fused = feats[lvl] + up

        # Residual: keep original x accessible; gate controls how much FPT changes x.
        fused = self.norm_out(fused)
        if self.res_gate_mode == "learnable":
            # init 0 => identity; learnable scale in (-1, 1) via tanh
            scale = torch.tanh(self.res_gate)
        else:
            scale = self.res_gate  # fixed scalar, typically 1.0
        x_fused = x + scale * fused
        return x_fused


class TemporalUNetTransformer(nn.Module):
    """
    U-Net style variant of TemporalPyramidTransformer: x [B, T, D] -> [B, T, D].

    Differences from the FPN-style pyramid above:
    - Sequential encoder: level l+1 is downsampled from the *encoded* level l
      (Enc_0 -> down -> Enc_1 -> down -> ...), so coarse levels see processed
      features instead of the raw input.
    - Learned upsampling: linear resize to the skip length + Conv1d(k=3).
    - Skip fusion by concatenation [skip, up] -> 1x1 projection, then a
      residual local Conv1d(k=3) refinement block at every decoder level, so
      the fine level can repair boundaries blurred by the coarse context.
    - Same input/output norms and residual gate as the FPN variant.

    num_levels=1 reduces to norm -> Enc_0 -> norm -> gated residual (no decoder).
    """

    def __init__(
        self,
        d_model: int,
        num_levels: int = 3,
        num_layers_per_level: int = 1,
        nhead: int = 8,
        dropout: float = 0.1,
        res_gate_mode: Optional[str] = None,
        res_gate_value: Optional[float] = None,
    ):
        super().__init__()
        if num_levels < 1:
            raise ValueError("num_levels must be >= 1")
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")

        self.d_model = d_model
        self.num_levels = num_levels
        mode = (res_gate_mode or getattr(config, "FPT_RES_GATE_MODE", "learnable")).lower()
        if mode not in ("learnable", "fixed"):
            raise ValueError(f"res_gate_mode must be learnable|fixed, got {mode!r}")
        self.res_gate_mode = mode
        self.res_gate_value = float(
            res_gate_value
            if res_gate_value is not None
            else getattr(config, "FPT_RES_GATE_VALUE", 1.0)
        )

        def make_encoder() -> nn.TransformerEncoder:
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=4 * d_model,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            return nn.TransformerEncoder(layer, num_layers=num_layers_per_level)

        n_up = num_levels - 1
        self.encoders = nn.ModuleList([make_encoder() for _ in range(num_levels)])
        self.down = nn.ModuleList(
            [nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1) for _ in range(n_up)]
        )
        # Decoder modules, index i fuses into level i (i = 0 .. L-2).
        self.up = nn.ModuleList(
            [nn.Conv1d(d_model, d_model, kernel_size=3, padding=1) for _ in range(n_up)]
        )
        self.fuse = nn.ModuleList([nn.Linear(2 * d_model, d_model) for _ in range(n_up)])
        self.refine_norm = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_up)])
        self.refine = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in range(n_up)
            ]
        )

        self.norm_in = nn.LayerNorm(d_model)
        self.norm_out = nn.LayerNorm(d_model)
        if self.res_gate_mode == "learnable":
            self.res_gate = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_buffer(
                "res_gate", torch.tensor(self.res_gate_value), persistent=False
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, D] -> x_fused: [B, T, D]
        """
        if x.dim() != 3:
            raise ValueError(f"Expected x to be [B, T, D], got shape {tuple(x.shape)}")

        h = self.encoders[0](self.norm_in(x))
        skips = [h]
        for lvl in range(1, self.num_levels):
            h = self.down[lvl - 1](h.transpose(1, 2)).transpose(1, 2)  # [B, T/2, D]
            h = self.encoders[lvl](h)
            skips.append(h)

        d = skips[-1]
        for lvl in range(self.num_levels - 2, -1, -1):
            skip = skips[lvl]
            up = F.interpolate(
                d.transpose(1, 2), size=skip.shape[1], mode="linear", align_corners=False
            )
            up = self.up[lvl](up).transpose(1, 2)  # [B, T_lvl, D]
            d = self.fuse[lvl](torch.cat([skip, up], dim=-1))
            r = self.refine_norm[lvl](d).transpose(1, 2)
            d = d + self.refine[lvl](r).transpose(1, 2)

        fused = self.norm_out(d)
        if self.res_gate_mode == "learnable":
            scale = torch.tanh(self.res_gate)
        else:
            scale = self.res_gate
        return x + scale * fused


def note_segments_from_onset(onset_bin: torch.Tensor) -> torch.Tensor:
    """Note segments from a binary onset map.

    onset_bin: [B, T] bool/0-1. A note starts at each rising edge and ends at the
    next rising edge (or the chunk end). Frames before the first onset of a
    chunk belong to no segment.
    Returns LongTensor [S, 3] of (batch, start, end) with end exclusive.
    """
    b_size, t_len = onset_bin.shape
    on = onset_bin.to(torch.int8)
    prev = torch.zeros_like(on)
    prev[:, 1:] = on[:, :-1]
    starts = (on == 1) & (prev == 0)
    segs = []
    for b in range(b_size):
        s = torch.nonzero(starts[b], as_tuple=False).flatten().tolist()
        for i, a in enumerate(s):
            e = s[i + 1] if i + 1 < len(s) else t_len
            segs.append((b, a, e))
    if not segs:
        return torch.zeros((0, 3), dtype=torch.long, device=onset_bin.device)
    return torch.tensor(segs, dtype=torch.long, device=onset_bin.device)


def gather_segments(x: torch.Tensor, segs: torch.Tensor):
    """x: [B, T, C], segs: [S, 3] -> (padded [S, L, C], mask [S, L] bool)."""
    b_size, t_len, ch = x.shape
    lens = segs[:, 2] - segs[:, 1]
    l_max = int(lens.max().item())
    ar = torch.arange(l_max, device=x.device)
    mask = ar[None, :] < lens[:, None]
    pos = (segs[:, 1:2] + ar[None, :]).clamp(max=t_len - 1)
    flat_idx = segs[:, 0:1] * t_len + pos  # [S, L]
    out = x.reshape(b_size * t_len, ch)[flat_idx.reshape(-1)].reshape(segs.shape[0], l_max, ch)
    return out, mask


PITCH_TRAJ_POINTS = 16
PITCH_FEAT_DIM = 2 * PITCH_TRAJ_POINTS + 6


def pitch_note_features(pitch_logits: torch.Tensor, segs: torch.Tensor) -> torch.Tensor:
    """Pitch-trajectory features per note from the pitch head (no gradient into the pitch head).

    Per frame: expected pitch bin E and confidence (max bin probability). Per note: E and the
    confidence resampled to PITCH_TRAJ_POINTS points (E relative to the note's confidence-weighted
    mean, /6 semitones), then slope (last vs first quarter), range, std, oscillation (sign changes of
    the detrended curve), and the pitch step to the previous / next note of the same chunk.
    Returns [S, PITCH_FEAT_DIM].
    """
    q = torch.sigmoid(pitch_logits.float())  # [B, P, T]
    bins = torch.arange(q.shape[1], device=q.device, dtype=q.dtype).view(1, -1, 1)
    e = (q * bins).sum(1) / (q.sum(1) + 1e-6)  # [B, T]
    conf = q.max(1).values  # [B, T]
    ec, mask = gather_segments(torch.stack([e, conf], -1), segs)  # [S, L, 2]
    E, C = ec[..., 0], ec[..., 1]
    mf = mask.to(E.dtype)
    w = C * mf + 1e-6 * mf
    mean = (E * w).sum(1) / w.sum(1).clamp(min=1e-6)  # [S]
    lens = mask.sum(1).clamp(min=1)  # [S]
    k = torch.arange(PITCH_TRAJ_POINTS, device=E.device, dtype=E.dtype)
    pos = ((lens - 1).to(E.dtype).unsqueeze(1) * k / (PITCH_TRAJ_POINTS - 1)).round().long()  # [S, K]
    e16 = E.gather(1, pos)
    c16 = C.gather(1, pos)
    rel = ((e16 - mean.unsqueeze(1)) / 6.0).clamp(-1, 1)
    q4 = PITCH_TRAJ_POINTS // 4
    slope = (e16[:, -q4:].mean(1) - e16[:, :q4].mean(1)) / 6.0
    big = torch.finfo(E.dtype).max
    rng = (E.masked_fill(~mask, -big).max(1).values - E.masked_fill(~mask, big).min(1).values) / 12.0
    std = torch.sqrt(((E - mean.unsqueeze(1)) ** 2 * mf).sum(1) / lens.to(E.dtype)) / 6.0
    trend = e16[:, :1] + (e16[:, -1:] - e16[:, :1]) * k / (PITCH_TRAJ_POINTS - 1)
    d = e16 - trend
    osc = ((d[:, 1:] * d[:, :-1]) < 0).to(E.dtype).mean(1)
    same_prev = torch.zeros_like(mean, dtype=torch.bool)
    same_prev[1:] = segs[1:, 0] == segs[:-1, 0]
    prev_mean = torch.cat([mean[:1], mean[:-1]])
    next_mean = torch.cat([mean[1:], mean[-1:]])
    same_next = torch.zeros_like(same_prev)
    same_next[:-1] = same_prev[1:]
    dprev = torch.where(same_prev, mean - prev_mean, torch.zeros_like(mean)) / 12.0
    dnext = torch.where(same_next, next_mean - mean, torch.zeros_like(mean)) / 12.0
    scal = torch.stack([slope, rng, std, osc, dprev, dnext], 1).clamp(-2, 2)
    return torch.cat([rel, c16, scal], 1)


def notes_bigru(gru: nn.GRU, z: torch.Tensor, seg_batch: torch.Tensor, b_size: int) -> torch.Tensor:
    """Run a BiGRU over the notes of each chunk (segments are ordered by chunk, then time)."""
    counts = torch.bincount(seg_batch, minlength=b_size)
    n_max = int(counts.max().item())
    pos = torch.cat([torch.arange(int(n), device=z.device) for n in counts])
    pad = z.new_zeros(b_size, n_max, z.shape[-1])
    pad[seg_batch, pos] = z
    lengths = counts.clamp(min=1).cpu()
    packed = nn.utils.rnn.pack_padded_sequence(pad, lengths, batch_first=True, enforce_sorted=False)
    out, _ = gru(packed)
    out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=n_max)
    return out[seg_batch, pos]


class NoteHead(nn.Module):
    """
    Note-level IPT classifier. Pools frame features inside each note segment
    (attention pooling + masked mean + masked max + log duration), predicts one
    multi-label IPT logit vector per note, and broadcasts it back to frames.

    The frame-level IPT logits are then fused as
        frame_logit + tanh(gate_c) * note_logit_broadcast   (gate init 0 -> identity).

    Segments come from onset rising edges: ground-truth onsets during training
    when an override is set by the trainer, otherwise the model's own onset
    prediction thresholded at onset_th.
    """

    def __init__(
        self,
        d_model: int,
        num_classes: int,
        hidden: int = 256,
        dropout: float = 0.1,
        broadcast: str = "segment",
        onset_span: int = 4,
        pitch: bool = False,
        ctx: bool = False,
    ):
        super().__init__()
        self.use_pitch = bool(pitch)
        self.use_ctx = bool(ctx)
        if broadcast not in ("segment", "onset"):
            raise ValueError(f"note head broadcast must be segment|onset, got {broadcast!r}")
        self.broadcast = broadcast
        self.onset_span = int(onset_span)
        self.num_classes = num_classes
        self.proj = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout))
        self.att_w = nn.Linear(hidden, hidden)
        self.att_v = nn.Linear(hidden, 1, bias=False)
        d_in = 3 * hidden + 1
        if self.use_pitch:
            self.pitch_proj = nn.Sequential(nn.Linear(PITCH_FEAT_DIM, hidden), nn.GELU(), nn.Dropout(dropout))
            d_in += hidden
        if self.use_ctx:
            self.ctx = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )
        self.gate = nn.Parameter(torch.zeros(num_classes))

    def forward(self, x: torch.Tensor, segs: torch.Tensor, pitch_logits: torch.Tensor = None):
        """
        x: [B, T, D] frame features; segs: [S, 3]; pitch_logits: [B, P, T] (used when pitch=True).
        Returns (note_logits [S, C], frame_note_logits [B, C, T], att [S, L] or None).
        """
        b_size, t_len, _ = x.shape
        c = self.num_classes
        if segs.shape[0] == 0:
            return x.new_zeros((0, c)), x.new_zeros((b_size, c, t_len)), None
        h = self.proj(x)  # [B, T, H]
        hs, mask = gather_segments(h, segs)  # [S, L, H], [S, L]
        score = self.att_v(torch.tanh(self.att_w(hs))).squeeze(-1)  # [S, L]
        score = score.masked_fill(~mask, float("-inf"))
        att = torch.softmax(score, dim=1)
        pooled_att = (att.unsqueeze(-1) * hs).sum(1)
        m = mask.unsqueeze(-1).to(hs.dtype)
        lens = mask.sum(1, keepdim=True).clamp(min=1).to(hs.dtype)
        pooled_mean = (hs * m).sum(1) / lens
        pooled_max = hs.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
        parts = [pooled_att, pooled_mean, pooled_max, torch.log(lens)]
        if self.use_pitch:
            parts.append(self.pitch_proj(pitch_note_features(pitch_logits.detach(), segs)))
        feat = torch.cat(parts, dim=-1)
        z = self.classifier[2](self.classifier[1](self.classifier[0](feat)))  # [S, H]
        if self.use_ctx:
            z = z + notes_bigru(self.ctx, z, segs[:, 0], b_size)
        note_logits = self.classifier[3](z)  # [S, C]

        # Broadcast: frame -> segment index (or S = "no segment" -> zero row).
        seg_of_frame = torch.full((b_size * t_len,), segs.shape[0], dtype=torch.long, device=x.device)
        for i in range(segs.shape[0]):
            b, s, e = (int(v) for v in segs[i])
            if self.broadcast == "onset":
                e = min(e, s + self.onset_span)
            seg_of_frame[b * t_len + s: b * t_len + e] = i
        table = torch.cat([note_logits, note_logits.new_zeros((1, c))], dim=0)
        frame_note = table[seg_of_frame].reshape(b_size, t_len, c).transpose(1, 2)
        return note_logits, frame_note, att

    def fuse(self, frame_logits: torch.Tensor, frame_note: torch.Tensor) -> torch.Tensor:
        """frame_logits, frame_note: [B, C, T]."""
        return frame_logits + torch.tanh(self.gate).view(1, -1, 1) * frame_note


class PNHead(nn.Module):
    """
    Dedicated PN (dianyin) frame classifier with local temporal context and
    optional pluck/onset conditioning. Output logits [B, T].
    """

    def __init__(
        self,
        d_model: int,
        context: int = 5,
        hidden: int = 256,
        dropout: float = 0.2,
        use_pluck_gate: bool = True,
        use_onset_gate: bool = False,
    ):
        super().__init__()
        self.use_pluck_gate = use_pluck_gate
        self.use_onset_gate = use_onset_gate
        kernel = 2 * context + 1
        self.ctx_conv = nn.Conv1d(d_model, d_model, kernel_size=kernel, padding=context)
        if use_pluck_gate:
            self.pluck_gate = nn.Linear(1, d_model)
        if use_onset_gate:
            self.onset_gate = nn.Linear(1, d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        pluck_prob: Optional[torch.Tensor] = None,
        onset_prob: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: [B, T, D]
        h = self.ctx_conv(x.transpose(1, 2)).transpose(1, 2)
        if self.use_pluck_gate and pluck_prob is not None:
            if pluck_prob.dim() == 3:
                pluck_prob = pluck_prob.squeeze(-1)
            h = h + self.pluck_gate(pluck_prob.unsqueeze(-1))
        if self.use_onset_gate and onset_prob is not None:
            if onset_prob.dim() == 3:
                onset_prob = onset_prob.squeeze(-1)
            h = h + self.onset_gate(onset_prob.unsqueeze(-1))
        return self.classifier(h).squeeze(-1)


class SSLNet(nn.Module):
    def __init__(self,
                 url,
                 class_num,
                 weight_sum=False,
                 freeze_all=False
                 ):
        super().__init__()
        self.num_classes = class_num
        self.url = url
        encode_size = 24 if "330M" in self.url else 12
        self.frontend = HuggingfaceFrontend(url=self.url, use_last=(1-weight_sum), encoder_size=encode_size, freeze_all=freeze_all)

        # Optional Feature Pyramid Transformer (Option A): x -> x_fused (same shape)
        feature_dim = 1024 if encode_size == 24 else 768
        self.fpt = None
        if config.USE_FPT:
            fpt_style = getattr(config, "FPT_STYLE", "fpn")
            if fpt_style == "fpn":
                fpt_cls = TemporalPyramidTransformer
            elif fpt_style == "unet":
                fpt_cls = TemporalUNetTransformer
            else:
                raise ValueError(f"FPT_STYLE must be fpn|unet, got {fpt_style!r}")
            self.fpt = fpt_cls(
                d_model=feature_dim,
                num_levels=config.FPT_LEVELS,
                num_layers_per_level=config.FPT_NUM_LAYERS,
                nhead=config.FPT_NUM_HEADS,
                dropout=config.FPT_DROPOUT,
                res_gate_mode=getattr(config, "FPT_RES_GATE_MODE", "learnable"),
                res_gate_value=getattr(config, "FPT_RES_GATE_VALUE", 1.0),
            )

        self.backend = Backend(class_num, encoder_size=encode_size)
        self.backend_onset = Backend(1, encoder_size=encode_size)
        self.backend_attnet_IPT =Backend_Attnet(config.NUM_LABELS,config.NUM_LABELS+1)
        self.backend_attnet_pitch = Backend_Attnet(config.MAX_MIDI-config.MIN_MIDI+1,config.MAX_MIDI-config.MIN_MIDI+1+1)

        self.pn_head = None
        if config.USE_PN_HEAD:
            self.pn_head = PNHead(
                d_model=feature_dim,
                context=config.PN_HEAD_CONTEXT,
                hidden=config.PN_HEAD_HIDDEN,
                dropout=config.PN_HEAD_DROPOUT,
                use_pluck_gate=config.PN_HEAD_USE_PLUCK_GATE,
                use_onset_gate=config.PN_HEAD_USE_ONSET_GATE,
            )
        self._pn_aux_logit = None
        self._pn_ipt_logit = None

        self.note_head = None
        if getattr(config, "USE_NOTE_HEAD", False):
            self.note_head = NoteHead(
                d_model=feature_dim,
                num_classes=config.NUM_LABELS,
                hidden=config.NOTE_HEAD_HIDDEN,
                dropout=config.NOTE_HEAD_DROPOUT,
                broadcast=config.NOTE_HEAD_BROADCAST,
                pitch=getattr(config, "NOTE_HEAD_PITCH", False),
                ctx=getattr(config, "NOTE_HEAD_CTX", False),
            )
        # Set by the trainer to the ground-truth onset label [B, 1, T] for one
        # forward pass (note_head_train_segments: gt); None -> predicted onsets.
        self._note_onset_override = None
        self._note_logits = None
        self._note_segments = None
        self._note_att = None

    def forward(self, x):
        x = x.squeeze(dim=1)
        x_mert = self.frontend(x)  # [B, T_mert, D]
        x_task = x_mert
        if self.fpt is not None:
            x_task = self.fpt(x_mert)  # [B, T_mert, D] IPT / pitch / PN head features

        out, feature = self.backend(x_task) #[batch, time, class_num]
        sizes = out.size()
        out = out.view(sizes[0], sizes[1], config.NUM_LABELS, config.MAX_MIDI - config.MIN_MIDI + 1)
        IPT_pred =  torch.sum(out, dim=3)  # [batch, time, IPT]
        pitch_pred = torch.sum(out, dim=2) # [batch, time, pitch]

        use_onset_bypass = (
            self.fpt is not None and config.USE_FPT_ONSET_BYPASS
        )
        use_pn_head_bypass = (
            self.fpt is not None and config.USE_PN_HEAD_BYPASS
        )
        x_onset = x_mert if use_onset_bypass else x_task
        onset_pred, _ = self.backend_onset(x_onset) #[batch, time, class_num]
        onset_pred_deta = onset_pred.detach()

        IPT_onset_cat = torch.cat((IPT_pred, onset_pred_deta), 2)
        pitch_onset_cat = torch.cat((pitch_pred, onset_pred_deta), 2)

        IPT_pred_out = self.backend_attnet_IPT(IPT_onset_cat).transpose(-1,-2)
        pitch_pred_out = self.backend_attnet_pitch(pitch_onset_cat).transpose(-1,-2)
        onset_pred_out = onset_pred.transpose(-1,-2)

        self._pn_aux_logit = None
        self._pn_ipt_logit = None
        if self.pn_head is not None:
            pluck_prob = torch.sigmoid(IPT_pred[:, :, config.PLUCKS_IDX].detach())
            onset_prob = None
            if config.PN_HEAD_USE_ONSET_GATE:
                onset_prob = torch.sigmoid(onset_pred_deta.squeeze(-1))
            x_pn = x_mert if use_pn_head_bypass else x_task
            pn_aux = self.pn_head(x_pn, pluck_prob, onset_prob)
            self._pn_aux_logit = pn_aux
            self._pn_ipt_logit = IPT_pred_out[:, config.PN_IDX, :]
            fused_pn = (
                config.PN_FUSION_ALPHA * pn_aux
                + (1.0 - config.PN_FUSION_ALPHA) * self._pn_ipt_logit
            )
            IPT_pred_out = IPT_pred_out.clone()
            IPT_pred_out[:, config.PN_IDX, :] = fused_pn

        self._note_logits = None
        self._note_segments = None
        self._note_att = None
        if self.note_head is not None:
            t_len = IPT_pred_out.shape[-1]
            if self._note_onset_override is not None:
                onset_bin = self._note_onset_override[:, 0, :t_len] >= 0.5
            else:
                onset_bin = torch.sigmoid(onset_pred_deta.squeeze(-1)) >= config.EVAL_ONSET_THRESHOLD
            segs = note_segments_from_onset(onset_bin)
            note_logits, frame_note, att = self.note_head(x_task, segs, pitch_pred_out)
            self._note_logits = note_logits
            self._note_segments = segs
            self._note_att = att
            IPT_pred_out = self.note_head.fuse(IPT_pred_out, frame_note)
            if not self.training and getattr(config, "NOTE_HEAD_DECISION", "add") == "onset_replace":
                # The note decides the event label: its logit replaces the fused output on the
                # note's first onset_span frames (where post-processing reads the event class).
                IPT_pred_out = IPT_pred_out.clone()
                span = self.note_head.onset_span
                for i in range(segs.shape[0]):
                    b, s0, e0 = (int(v) for v in segs[i])
                    IPT_pred_out[b, :, s0:min(e0, s0 + span)] = note_logits[i].unsqueeze(-1)

        return IPT_pred_out,pitch_pred_out,onset_pred_out


class HuggingfaceFrontend(nn.Module):
    def __init__(self, url, use_last=False, encoder_size=12, freeze_all=False):
        super().__init__()
        print("url is：",url)
        self.model = AutoModel.from_pretrained(config.URL, trust_remote_code=True)
        if freeze_all:
            for param in self.model.parameters():
                param.requires_grad = False
        else:
            self.model.feature_extractor._freeze_parameters()

        self.use_last = use_last
        if encoder_size == 12:
            self.layer_weights = torch.nn.parameter.Parameter(data=torch.ones(13), requires_grad=True)
        elif encoder_size == 24:
            self.layer_weights = torch.nn.parameter.Parameter(data=torch.ones(25), requires_grad=True)

    def forward(self,x):
        x = self.model(x, output_hidden_states=True)
        if self.use_last:
            h = x["last_hidden_state"]
            pad_width = (0, 0, 0, 1)
            h = F.pad(h, pad_width, mode='reflect')
        else:
            h = x["hidden_states"]
            h = torch.stack(h, dim=3)
            pad_width = (0, 0, 0, 0, 0, 1)
            h = F.pad(h, pad_width, mode='reflect')
        if not self.use_last:
            weights = torch.softmax(self.layer_weights,dim=0)
            h = torch.matmul(h, weights)
        return h

class Backend(nn.Module):
    def __init__(self, class_size, encoder_size=12, frame=True) -> None:
        super().__init__()
        assert encoder_size == 12 or encoder_size == 24
        if encoder_size == 12:
            self.feature_dim = 768
        elif encoder_size == 24:
            self.feature_dim = 1024
        else:
            raise NotImplementedError
        self.hidden_dim = 512
        self.proj = nn.Linear(self.feature_dim, self.hidden_dim)
        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()
        self.classifier = nn.Linear(self.hidden_dim, class_size)
        self.frame = frame

    def forward(self, x):
        x = self.proj(x)
        if not self.frame:
            x = x.mean(1, False)
        feature = x
        x = self.dropout(x)
        x = self.relu(x)
        x = self.classifier(x)
        return x, feature

class self_attn(nn.Module):
    def __init__(self, embeded_dim, num_heads):
        super(self_attn, self).__init__()
        self.att = nn.MultiheadAttention(embeded_dim, num_heads, batch_first=True)

    def forward(self, x):
        x1 = x #[batch, T/9, FRE*3]
        res_branch, attn_wei = self.att(x1, x1, x1)
        res = torch.add(res_branch, x)
        return res

class Backend_Attnet(nn.Module):
    def __init__(self, class_size, feature_dim):
        super().__init__()
        self.Attn = self_attn(feature_dim, 1)
        self.proj = nn.Linear(feature_dim, class_size)

    def forward(self, x):
        x = self.Attn(x)
        x = self.proj(x)
        return x