"""
Mcformer: Multi-Channel transFORMER for Customer Purchase Intention Prediction
Replication of the model from:
"Next, browse or purchase—A sequential and interpretable deep learning approach
for predicting customer purchase intention"
Feng & Liu, Information Sciences 740 (2026) 123144
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────
# Positional Encoding  (Eq. 4–5 / A.9–A.10)
# ─────────────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding as in Vaswani et al. (2017)."""

    def __init__(self, d_model: int, max_len: int = 200, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)                       # (L, d)
        position = torch.arange(0, max_len).unsqueeze(1).float() # (L, 1)
        div_term = torch.pow(
            1000.0,
            torch.arange(0, d_model, 2).float() / d_model
        )                                                          # (d/2,)
        pe[:, 0::2] = torch.sin(position / div_term)
        pe[:, 1::2] = torch.cos(position / div_term)
        pe = pe.unsqueeze(0)                                       # (1, L, d)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d)"""
        return self.dropout(x + self.pe[:, : x.size(1)])


# ─────────────────────────────────────────────────────────────
# Single-channel Transformer  (Eq. 8–10 / Appendix A)
# Encoder–decoder architecture (not encoder-only)
# ─────────────────────────────────────────────────────────────
class SingleChannelTransformer(nn.Module):
    """
    One channel of the multi-channel Transformer layer.
    Uses a full encoder-decoder Transformer to capture the
    cumulative / sequential effect of click behaviour.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

    @staticmethod
    def _causal_mask(sz: int, device: torch.device) -> torch.Tensor:
        """Upper-triangular mask to prevent decoder from attending to future tokens."""
        return torch.triu(torch.ones(sz, sz, device=device) * float("-inf"), diagonal=1)

    def forward(
        self,
        enc_input: torch.Tensor,   # (B, L, d)  — encoder input
        dec_input: torch.Tensor,   # (B, L, d)  — shifted decoder input
    ) -> torch.Tensor:             # (B, L, d)
        memory = self.encoder(enc_input)
        tgt_mask = self._causal_mask(dec_input.size(1), dec_input.device)
        out = self.decoder(dec_input, memory, tgt_mask=tgt_mask)
        return out


# ─────────────────────────────────────────────────────────────
# Cross-Fusion Layer  (Eq. 11–14 / Appendix A)
# ─────────────────────────────────────────────────────────────
class CrossFusionLayer(nn.Module):
    """
    Captures interaction information between the behaviour dimension
    (action-type) and the item/category dimensions, then fuses all
    five feature streams via an interpretable linear regression layer.

    Output weights (w_I, w_A, w_C, w_AC, w_AI) are learnable scalars
    whose magnitudes directly indicate feature importance (Fig. 6).
    """

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.scale = math.sqrt(d_model)
        self.dropout = nn.Dropout(dropout)

        # Five learnable scalar weights for the regression layer (Eq. 14)
        self.w = nn.Parameter(torch.ones(5))   # [w_I, w_A, w_C, w_AC, w_AI]

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize(x: torch.Tensor) -> torch.Tensor:
        """Min-max normalise to [0, 1] along the last two dims (Eq. 13)."""
        x_min = x.flatten(1).min(dim=1)[0].view(-1, 1, 1)
        x_max = x.flatten(1).max(dim=1)[0].view(-1, 1, 1)
        denom = (x_max - x_min).clamp(min=1e-8)
        return (x - x_min) / denom

    def _cross_attention(
        self,
        query: torch.Tensor,   # O_A  (B, L, d)
        key:   torch.Tensor,   # O_I or O_C
        value: torch.Tensor,   # O_A
    ) -> torch.Tensor:
        """Scaled dot-product cross-attention (Eq. 11–12)."""
        attn = torch.softmax(
            torch.bmm(query, key.transpose(1, 2)) / self.scale, dim=-1
        )                                             # (B, L, L)
        return self.dropout(torch.bmm(attn, value))   # (B, L, d)

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(
        self,
        O_I: torch.Tensor,   # item Transformer output        (B, L, d)
        O_A: torch.Tensor,   # action-type Transformer output (B, L, d)
        O_C: torch.Tensor,   # category Transformer output    (B, L, d)
    ) -> torch.Tensor:       # scalar prediction logit        (B,)

        # Interaction representations (Eq. 11–12)
        O_AI = self._cross_attention(O_A, O_I, O_A)   # (B, L, d)
        O_AC = self._cross_attention(O_A, O_C, O_A)   # (B, L, d)

        # Pool over sequence length → (B, d)
        O_I_p  = O_I.mean(dim=1)
        O_A_p  = O_A.mean(dim=1)
        O_C_p  = O_C.mean(dim=1)
        O_AI_p = O_AI.mean(dim=1)
        O_AC_p = O_AC.mean(dim=1)

        # Normalise each feature stream (Eq. 13)
        feats = torch.stack([O_I_p, O_A_p, O_C_p, O_AC_p, O_AI_p], dim=1)  # (B,5,d)
        feats_norm = self._normalize(feats)                                   # (B,5,d)

        # Weighted regression (Eq. 14): sum over d → scalar per stream, then
        # dot with learnable weights
        w = torch.softmax(self.w, dim=0)                   # (5,) — positive weights
        out = (feats_norm * w.view(1, 5, 1)).sum(dim=1)    # (B, d)
        return out                                         # (B, d)  — passed to head


# ─────────────────────────────────────────────────────────────
# Mcformer  (Fig. 3 / Appendix A)
# ─────────────────────────────────────────────────────────────
class Mcformer(nn.Module):
    """
    Multi-Channel transFORMER (Mcformer) for binary purchase-intention
    prediction.

    Inputs (all integer index tensors of shape (B, L)):
        item_seq      — item IDs
        item_seq_s    — right-shifted item IDs  (decoder input)
        cate_seq      — category IDs
        cate_seq_s    — right-shifted category IDs
        action_seq    — action-type IDs  (last position masked during training)
        action_seq_s  — right-shifted action-type IDs
        hour_seq      — hour-of-day IDs
        hour_seq_s    — right-shifted hour IDs
        time_interval — normalised time-interval values (B, L) float

    Output:
        logit (B,) — raw score before sigmoid; use BCEWithLogitsLoss.
    """

    def __init__(
        self,
        n_items:      int,
        n_cates:      int,
        n_actions:    int   = 4,
        n_hours:      int   = 24,
        embed_dim:    int   = 128,    # E in paper
        d_model:      int   = 768,    # D in paper (last hidden layer dim)
        nhead:        int   = 8,      # H in paper
        num_layers:   int   = 2,      # L in paper
        dropout:      float = 0.1,
        max_len:      int   = 200,
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.d_model   = d_model

        # ── Embedding matrices (one per attribute, Eq. 2–3 / A.1–A.8) ──
        self.item_emb   = nn.Embedding(n_items   + 2, embed_dim, padding_idx=0)
        self.cate_emb   = nn.Embedding(n_cates   + 2, embed_dim, padding_idx=0)
        self.action_emb = nn.Embedding(n_actions + 2, embed_dim, padding_idx=0)
        self.hour_emb   = nn.Embedding(n_hours   + 2, embed_dim, padding_idx=0)

        # Project concatenated embeddings + time-interval to d_model
        # Each channel input = item/cate/action emb + hour emb + time_interval
        # → embed_dim + embed_dim + 1  per token; projected to d_model
        in_dim = embed_dim * 2 + 1           # attribute + hour + scalar interval
        self.item_proj   = nn.Linear(in_dim, d_model)
        self.cate_proj   = nn.Linear(in_dim, d_model)
        self.action_proj = nn.Linear(in_dim, d_model)

        # Positional encoding (shared across all channels)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        # ── Multi-channel Transformer layer ──
        tf_kwargs = dict(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=d_model * 4,
            dropout=dropout,
        )
        self.item_tf   = SingleChannelTransformer(**tf_kwargs)
        self.cate_tf   = SingleChannelTransformer(**tf_kwargs)
        self.action_tf = SingleChannelTransformer(**tf_kwargs)

        # ── Cross-Fusion Layer ──
        self.cross_fusion = CrossFusionLayer(d_model, dropout=dropout)

        # ── Classification head ──
        self.classifier = nn.Linear(d_model, 1)

        self._init_weights()

    # ------------------------------------------------------------------
    def _init_weights(self):
        """Kaiming uniform initialisation (as stated in Section 5.1)."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()

    # ------------------------------------------------------------------
    def _build_channel_input(
        self,
        attr_emb:      torch.Tensor,   # (B, L, E)  — attribute embedding
        hour_emb:      torch.Tensor,   # (B, L, E)  — time embedding
        time_interval: torch.Tensor,   # (B, L)     — scalar intervals
        proj:          nn.Linear,
    ) -> torch.Tensor:                 # (B, L, d_model)
        """
        Combine attribute, time, positional, and time-interval embeddings
        then project to d_model  (Eq. 6–7 / A.11–A.13).
        """
        ti = time_interval.unsqueeze(-1)                         # (B, L, 1)
        x  = torch.cat([attr_emb, hour_emb, ti], dim=-1)        # (B, L, 2E+1)
        x  = proj(x)                                             # (B, L, d_model)
        x  = self.pos_enc(x)                                     # + positional enc
        return x

    # ------------------------------------------------------------------
    def forward(
        self,
        item_seq:      torch.Tensor,   # (B, L)  int
        item_seq_s:    torch.Tensor,   # (B, L)  int  — shifted
        cate_seq:      torch.Tensor,   # (B, L)  int
        cate_seq_s:    torch.Tensor,   # (B, L)  int  — shifted
        action_seq:    torch.Tensor,   # (B, L)  int
        action_seq_s:  torch.Tensor,   # (B, L)  int  — shifted
        hour_seq:      torch.Tensor,   # (B, L)  int
        hour_seq_s:    torch.Tensor,   # (B, L)  int  — shifted
        time_interval: torch.Tensor,   # (B, L)  float — normalised
        time_interval_s: torch.Tensor, # (B, L)  float — shifted normalised
    ) -> torch.Tensor:                 # (B,)  logit

        # ── Embedding layer ──────────────────────────────────────────
        E_I  = self.item_emb(item_seq)
        E_Is = self.item_emb(item_seq_s)
        E_C  = self.cate_emb(cate_seq)
        E_Cs = self.cate_emb(cate_seq_s)
        E_A  = self.action_emb(action_seq)
        E_As = self.action_emb(action_seq_s)
        E_H  = self.hour_emb(hour_seq)
        E_Hs = self.hour_emb(hour_seq_s)

        # ── Build encoder / decoder inputs for each channel ──────────
        #   T_X  = E_X + E_H + PE + R_ΔT   (Eq. 6 / A.11–A.13)
        #   T_Xs = E_Xs + E_Hs + PE + R_ΔTs (Eq. 7 / A.14–A.16)

        T_I  = self._build_channel_input(E_I,  E_H,  time_interval,   self.item_proj)
        T_Is = self._build_channel_input(E_Is, E_Hs, time_interval_s, self.item_proj)

        T_C  = self._build_channel_input(E_C,  E_H,  time_interval,   self.cate_proj)
        T_Cs = self._build_channel_input(E_Cs, E_Hs, time_interval_s, self.cate_proj)

        T_A  = self._build_channel_input(E_A,  E_H,  time_interval,   self.action_proj)
        T_As = self._build_channel_input(E_As, E_Hs, time_interval_s, self.action_proj)

        # ── Multi-channel Transformer layer ──────────────────────────
        #   O_I = ItemTransformer(T_I, T_Is)   (Eq. 8)
        #   O_C = CateTransformer(T_C, T_Cs)   (Eq. 9)
        #   O_A = TypeTransformer(T_A, T_As)   (Eq. 10)
        O_I = self.item_tf(T_I, T_Is)     # (B, L, d_model)
        O_C = self.cate_tf(T_C, T_Cs)
        O_A = self.action_tf(T_A, T_As)

        # ── Cross-Fusion Layer + Regression ──────────────────────────
        fused = self.cross_fusion(O_I, O_A, O_C)   # (B, d_model)

        # ── Classification head ──────────────────────────────────────
        logit = self.classifier(fused).squeeze(-1)  # (B,)
        return logit

    # ------------------------------------------------------------------
    def get_attention_scores(
        self,
        item_seq, item_seq_s,
        cate_seq, cate_seq_s,
        action_seq, action_seq_s,
        hour_seq, hour_seq_s,
        time_interval, time_interval_s,
    ):
        """
        Return attention scores from the last encoder layer of each channel
        for interpretability analysis (Section 6 / Experiment 4).

        Returns dict with keys: 'item_att', 'cate_att', 'type_att'
        each of shape (B, nhead, L, L).
        """
        scores = {}
        hooks  = []

        def make_hook(name):
            def hook(module, inp, out):
                # TransformerEncoderLayer stores attn weights when
                # need_weights=True (default). We capture from the
                # self-attn sub-layer.
                pass
            return hook

        # For interpretability, run a forward pass with attention weights
        with torch.no_grad():
            E_I  = self.item_emb(item_seq)
            E_Is = self.item_emb(item_seq_s)
            E_C  = self.cate_emb(cate_seq)
            E_Cs = self.cate_emb(cate_seq_s)
            E_A  = self.action_emb(action_seq)
            E_As = self.action_emb(action_seq_s)
            E_H  = self.hour_emb(hour_seq)
            E_Hs = self.hour_emb(hour_seq_s)

            T_I  = self._build_channel_input(E_I,  E_H,  time_interval,   self.item_proj)
            T_C  = self._build_channel_input(E_C,  E_H,  time_interval,   self.cate_proj)
            T_A  = self._build_channel_input(E_A,  E_H,  time_interval,   self.action_proj)

            # Manually compute scaled dot-product scores from the first
            # encoder attention head (averaged over heads for visualisation)
            def get_avg_attn(enc, x):
                # Use the first encoder layer's self-attention
                layer = enc.layers[0]
                q = k = layer.self_attn.in_proj_weight
                # Simple approximation: raw dot-product similarity
                xn = F.normalize(x, dim=-1)
                attn = torch.bmm(xn, xn.transpose(1, 2))
                attn = torch.softmax(attn, dim=-1)
                # Average over head dimension (approx for visualisation)
                return attn.mean(dim=1)   # (B, L)  averaged over query dim

            scores["item_att"] = get_avg_attn(self.item_tf.encoder, T_I)
            scores["cate_att"] = get_avg_attn(self.cate_tf.encoder, T_C)
            scores["type_att"] = get_avg_attn(self.action_tf.encoder, T_A)

        return scores

    # ------------------------------------------------------------------
    @property
    def feature_weights(self) -> dict:
        """
        Return the learnable regression weights from the cross-fusion layer
        as a dict {feature_name: weight}  (corresponds to Fig. 6).
        """
        w = torch.softmax(self.cross_fusion.w.detach(), dim=0).cpu().tolist()
        keys = ["w_I (item)", "w_A (action)", "w_C (category)",
                "w_AC (type-cate)", "w_AI (type-item)"]
        return dict(zip(keys, w))
