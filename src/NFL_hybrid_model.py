# ==========================================================
# NFL Big Data Bowl 2026 — Hybrid Physics + Dual Transformers + Global Fuser
# ==========================================================

from __future__ import annotations
import os, math, random, warnings
from typing import Dict, Any, List, Tuple, Iterable
from contextlib import nullcontext

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt  

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tqdm import tqdm
except Exception:
    tqdm = lambda x, **k: x

warnings.filterwarnings("ignore", category=UserWarning)

# ==============================
# Global config / constants
# ==============================
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

FPS = 10.0
DT  = 1.0 / FPS
EPS = 1e-8

# Physics params per role
ROLE_PARAMS = {
    "Passer":              {"v_floor": 0.0, "a_boost": 0.00, "damp": 0.00, "v_max": 6.0},
    "Targeted Receiver":   {"v_floor": 5.0, "a_boost": 0.50, "damp": 0.15, "v_max": 9.5},
    "Defensive Coverage":  {"v_floor": 4.0, "a_boost": 0.35, "damp": 0.25, "v_max": 9.0},
    "Other Route Runner":  {"v_floor": 4.0, "a_boost": 0.25, "damp": 0.10, "v_max": 8.5},
}
DEFAULT_ROLE = {"v_floor": 4.0, "a_boost": 0.20, "damp": 0.10, "v_max": 9.0}

ROLE_LUT = {"Passer":0, "Targeted Receiver":1, "Defensive Coverage":2, "Other Route Runner":3}
SIDE_LUT = {"Offense":0, "Defense":1}

# Paths (Kaggle)
ROOT_DIR    = "/kaggle/input/nfl-big-data-bowl-2026-prediction"
TRAIN_DIR   = os.path.join(ROOT_DIR, "train")
OFF_WEIGHTS = "/kaggle/working/offense_transformer.pt"
DEF_WEIGHTS = "/kaggle/working/defense_transformer.pt"
FUSE_WEIGHTS= "/kaggle/working/global_fuser.pt"

# Hybrid switches
USE_TRANSFORMERS = False
USE_FUSER        = False

# Optional blend con prior fisico in predict (0..1)
PHYS_BLEND = 0.10

# AMP (mixed precision) — consigliato OFF durante training per stabilità
USE_AMP_TRAIN = False

# Globals for loaded models
_OFF = _DEF = _FUSE = None
_OFF_CFG = _DEF_CFG = _FUSE_CFG = None

# ==============================
# Training hyperparams
# ==============================
EPOCHS_OFF   = 120
EPOCHS_DEF   = 120
EPOCHS_FUSE  = 60

BS           = 4          # micro-batch
ACCUM_STEPS  = 4          # => effective batch size = BS * ACCUM_STEPS = 16

LR_OFF       = 5e-4
LR_DEF       = 5e-4
LR_FUSE      = 4e-4

WARMUP_STEPS = 800        # passi di warmup
MIN_LR       = 1e-5       # clamp minimo per il cosine scheduler

VAL_RATIO    = 0.10
WEIGHT_DECAY = 1e-2
GRAD_CLIP    = 0.5
DROPOUT      = 0.10

# regolarizzazione entropica sui pesi del fuser (evita collasso)
ENTROPY_REG  = 1e-3

# ==============================
# Utils
# ==============================
def unit_vector(dx: float, dy: float) -> Tuple[float, float]:
    dist = math.hypot(dx, dy) + EPS
    return dx / dist, dy / dist

def _flip_x(x):
    return 120.0 - x

def flip_play_if_needed(df_play: pd.DataFrame) -> pd.DataFrame:
    df = df_play.copy()
    if "play_direction" in df.columns and pd.notna(df["play_direction"].iloc[0]):
        if str(df["play_direction"].iloc[0]).lower().startswith("left"):
            if "x" in df.columns:
                df["x"] = _flip_x(df["x"])
            if "ball_land_x" in df.columns:
                df["ball_land_x"] = _flip_x(df["ball_land_x"])
    return df

def _angle(px, py, bx, by):
    dx, dy = bx - px, by - py
    ang = math.atan2(dy, dx)
    return math.cos(ang), math.sin(ang)

def _yard_norm(v):
    try:
        return float(v) / 120.0
    except Exception:
        return 0.5

def effective_steps_per_epoch(n_samples: int, bs: int, accum_steps: int) -> int:
    return math.ceil(n_samples / max(1, bs) / max(1, accum_steps))

def cosine_with_warmup(optimizer, warmup_steps: int, total_steps: int, base_lr: float, min_lr: float):
    # non scendere mai sotto ~2% del base_lr
    min_lr = max(min_lr, base_lr*0.02)
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return (min_lr / base_lr) + (1 - (min_lr / base_lr)) * cosine
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# ==============================
# Feature scaling (z-score)
# ==============================
class FeatureScaler:
    def __init__(self):
        self.mu = None
        self.sd = None
    def fit(self, mats: List[np.ndarray]):
        X = np.concatenate(mats, axis=0)
        self.mu = np.nanmean(X, axis=0, keepdims=True)
        self.sd = np.nanstd(X, axis=0, keepdims=True) + 1e-6
    def transform(self, mat: np.ndarray) -> np.ndarray:
        if self.mu is None:
            mu = np.nanmean(mat, axis=0, keepdims=True)
            sd = np.nanstd(mat, axis=0, keepdims=True) + 1e-6
            return (mat - mu) / sd
        return (mat - self.mu) / self.sd
    def state(self):
        tolist = lambda a: a.tolist() if isinstance(a, np.ndarray) else a
        return {"mu": tolist(self.mu), "sd": tolist(self.sd)}
    def load_state(self, st: Dict[str, Any]):
        mu, sd = st.get("mu", None), st.get("sd", None)
        if isinstance(mu, list): mu = np.array(mu, dtype="float32")
        if isinstance(sd, list): sd = np.array(sd, dtype="float32")
        self.mu, self.sd = mu, sd

# ==============================
# Extract last frame per player (release frame)
# ==============================
def last_frame_per_player(input_play_df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "game_id","play_id","nfl_id","frame_id","x","y","s","a","dir","o",
        "player_role","player_side","num_frames_output","ball_land_x","ball_land_y",
        "absolute_yardline_number"
    }
    missing = [c for c in required if c not in input_play_df.columns]
    if missing:
        raise ValueError(f"Missing columns in play df: {missing}")

    last = (
        input_play_df
        .sort_values(["nfl_id", "frame_id"])
        .groupby("nfl_id", as_index=False)
        .tail(1)
        .rename(columns={
            "x":"x0", "y":"y0", "s":"s0", "a":"a0",
            "dir":"dir0", "o":"o0", "frame_id":"frame0"
        })
    )
    keep = [
        "game_id","play_id","nfl_id","player_role","player_side",
        "x0","y0","s0","a0","dir0","o0",
        "num_frames_output","ball_land_x","ball_land_y",
        "absolute_yardline_number"
    ]
    return last[keep]

def role_params(role: str):
    return ROLE_PARAMS.get(role, DEFAULT_ROLE)

# ==============================
# Physics rollout (prior)
# ==============================
def predict_traj_for_row_physics(row: pd.Series) -> Iterable[Tuple[int,float,float]]:
    x, y = float(row["x0"]), float(row["y0"])
    s = max(float(row["s0"]), 0.0)
    a0 = float(row["a0"]) if not pd.isna(row["a0"]) else 0.0
    nframes = int(row["num_frames_output"])

    bx, by = float(row["ball_land_x"]), float(row["ball_land_y"])
    dx, dy = bx - x, by - y
    ux, uy = unit_vector(dx, dy)

    P = role_params(row["player_role"])
    v_floor, v_max = P["v_floor"], P["v_max"]
    a_boost, damp = P["a_boost"], P["damp"]

    if row["player_role"] == "Passer":
        v_floor, v_max, a_boost, a0 = 0.0, 0.5, 0.0, 0.0

    s = min(max(s, v_floor), v_max)

    out = []
    rem = math.hypot(dx, dy)
    for k in range(1, nframes+1):
        s = min(s + (a0 + a_boost) * DT, v_max)
        factor = 1.0 - damp * math.exp(-rem / 5.0)
        factor = max(0.0, min(1.0, factor))
        v_eff = max(s * factor, 0.0)

        step = min(rem, v_eff * DT)
        x += ux * step
        y += uy * step
        rem -= step
        out.append((k, x, y))
    return out

# ==============================
# Transformer model (residuals Δx, Δy)
# ==============================
class TimePositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 120):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
    def forward(self, t_idx: torch.Tensor):  # (B,T) long
        return self.pe[t_idx]  # (B,T,d)

class ResidualSetTransformer(nn.Module):
    def __init__(self, d_model=128, nhead=8, nlayers=4, d_ff=256, num_roles=4, num_sides=2, dropout: float = DROPOUT):
        super().__init__()
        self.emb_num  = nn.Linear(10, d_model)
        self.emb_role = nn.Embedding(num_roles, d_model)
        self.emb_side = nn.Embedding(num_sides, d_model)
        self.ball_fc  = nn.Linear(3, d_model)
        self.time_pe  = TimePositionalEncoding(d_model=d_model, max_len=120)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff, batch_first=True, dropout=dropout
        )
        self.enc  = nn.TransformerEncoder(layer, num_layers=nlayers)
        self.post = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout))

        self.proj = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, 2))

    def forward(self, ply_num, ply_role, ply_side, ball_tok, t_idx, mask_pad):
        ply_num  = ply_num.float()
        ball_tok = ball_tok.float()
        ply_role = ply_role.long()
        ply_side = ply_side.long()

        H_ball = self.ball_fc(ball_tok).unsqueeze(1)              # (B,1,d)
        H_num  = self.emb_num(ply_num)                             # (B,P,d)
        H_role = self.emb_role(ply_role)                           # (B,P,d)
        H_side = self.emb_side(ply_side)                           # (B,P,d)
        H_ply  = H_num + H_role + H_side                          # (B,P,d)

        H_set  = torch.cat([H_ball, H_ply], dim=1)                # (B,1+P,d)
        H_enc  = self.enc(H_set, src_key_padding_mask=mask_pad)    # (B,1+P,d)
        H_enc  = self.post(H_enc)

        H_ply_enc = H_enc[:, 1:, :]                                # (B,P,d)
        B, P, d = H_ply_enc.shape
        T = t_idx.shape[1]

        time_emb = self.time_pe(t_idx.long())                      # (B,T,d)
        H_time   = time_emb.unsqueeze(1).expand(B, P, T, d)        # (B,P,T,d)
        H_all    = H_ply_enc.unsqueeze(2) + H_time                 # (B,P,T,d)

        out = self.proj(H_all)                                     # (B,P,T,2)
        return out

# ==============================
# Global Fusion model (weights for physics/offense/defense)
# ==============================
class GlobalFusionNet(nn.Module):
    def __init__(self, d_model=128, nhead=8, nlayers=2, d_ff=256, num_roles=4, num_sides=2, dropout: float = DROPOUT):
        super().__init__()
        self.emb_num  = nn.Linear(10, d_model)
        self.emb_role = nn.Embedding(num_roles, d_model)
        self.emb_side = nn.Embedding(num_sides, d_model)
        self.ball_fc  = nn.Linear(3, d_model)
        self.time_pe  = TimePositionalEncoding(d_model=d_model, max_len=120)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff, batch_first=True, dropout=dropout
        )
        self.enc  = nn.TransformerEncoder(layer, num_layers=nlayers)
        self.post = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout))

        self.mix = nn.Sequential(nn.Linear(d_model + 4, d_ff), nn.ReLU(), nn.Linear(d_ff, 3))

    def forward(self, ply_num, ply_role, ply_side, ball_tok, t_idx, mask_pad, off_res, def_res):
        # ply_num: (B,P,10), off_res/def_res: (B,P,T,2)
        ply_num  = ply_num.float()
        ball_tok = ball_tok.float()
        ply_role = ply_role.long()
        ply_side = ply_side.long()

        H_ball = self.ball_fc(ball_tok).unsqueeze(1)              # (B,1,d)
        H_num  = self.emb_num(ply_num)                             # (B,P,d)
        H_role = self.emb_role(ply_role)                           # (B,P,d)
        H_side = self.emb_side(ply_side)                           # (B,P,d)
        H_ply  = H_num + H_role + H_side                          # (B,P,d)

        H_set  = torch.cat([H_ball, H_ply], dim=1)                # (B,1+P,d)
        H_enc  = self.enc(H_set, src_key_padding_mask=mask_pad)    # (B,1+P,d)
        H_enc  = self.post(H_enc)
        H_ply_enc = H_enc[:,1:,:]                                  # (B,P,d)

        B,P,d = H_ply_enc.shape
        T     = t_idx.shape[1]
        time_emb = self.time_pe(t_idx.long())                      # (B,T,d)
        H_time   = time_emb.unsqueeze(1).expand(B,P,T,d)           # (B,P,T,d)

        # concat per-player-time: [feat_set + time, off_res, def_res]
        mix_in = torch.cat([H_ply_enc.unsqueeze(2)+H_time, off_res, def_res], dim=-1)  # (B,P,T,d+4)
        logits = self.mix(mix_in)                                   # (B,P,T,3)
        weights = torch.softmax(logits, dim=-1)                     # (B,P,T,3)
        return weights

# ==============================
# Feature building for Transformer/Fuser
# ==============================
def build_features_for_transformer(input_play_df: pd.DataFrame,
                                   output_play_df: pd.DataFrame | None) -> Dict[str, Any]:
    norm = flip_play_if_needed(input_play_df)
    last = last_frame_per_player(norm).copy()

    order_ids = [int(x) for x in last["nfl_id"].tolist()]
    P = len(order_ids)
    T = int(last["num_frames_output"].max())

    # Physics prior grid
    preds = []
    for _, row in last.iterrows():
        for k, xp, yp in predict_traj_for_row_physics(row):
            preds.append((int(row["nfl_id"]), k, xp, yp))
    if not preds:
        return {}
    phys = pd.DataFrame(preds, columns=["nfl_id","frame_id","x_phys","y_phys"])

    ball_x = float(last["ball_land_x"].iloc[0])
    ball_y = float(last["ball_land_y"].iloc[0])
    yard_n = _yard_norm(last["absolute_yardline_number"].iloc[0])

    # Player numeric tokens
    ply_num = np.zeros((P,10), np.float32)
    ply_role= np.zeros((P,), np.int64)
    ply_side= np.zeros((P,), np.int64)
    for i, pid in enumerate(order_ids):
        r = last[last.nfl_id==pid].iloc[0]
        cdir = math.cos(math.radians(float(r.dir0))) if not pd.isna(r.dir0) else 1.0
        sdir = math.sin(math.radians(float(r.dir0))) if not pd.isna(r.dir0) else 0.0
        db0  = math.hypot(ball_x - float(r.x0), ball_y - float(r.y0))
        cth0, sth0 = _angle(float(r.x0), float(r.y0), ball_x, ball_y)
        ply_num[i,:] = [float(r.x0), float(r.y0), float(r.s0), float(r.a0),
                        cdir, sdir, db0, cth0, sth0, yard_n]
        ply_role[i] = ROLE_LUT.get(r.player_role, 3)
        ply_side[i] = SIDE_LUT.get(r.player_side, 0)

    phys_xy = np.zeros((P,T,2), np.float32)
    for i, pid in enumerate(order_ids):
        g = phys[phys.nfl_id==pid]
        for _, rr in g.iterrows():
            k = int(rr.frame_id)-1
            if 0 <= k < T:
                phys_xy[i,k,0] = rr.x_phys
                phys_xy[i,k,1] = rr.y_phys

    resid = None
    mask  = None
    if output_play_df is not None:
        resid   = np.zeros((P,T,2), np.float32)
        mask    = np.zeros((P,T), np.float32)
        tru = output_play_df[["nfl_id","frame_id","x","y"]].copy()
        for i, pid in enumerate(order_ids):
            gt = tru[tru.nfl_id==pid]
            for _, rr in gt.iterrows():
                k = int(rr.frame_id)-1
                if 0 <= k < T:
                    resid[i,k,0] = float(rr.x) - phys_xy[i,k,0]
                    resid[i,k,1] = float(rr.y) - phys_xy[i,k,1]
                    mask[i,k]    = 1.0

    out = {
        "game_id": int(last["game_id"].iloc[0]),
        "play_id": int(last["play_id"].iloc[0]),
        "order_ids": np.array(order_ids, dtype=np.int64),
        "ply_num":   ply_num,  # (P,10)
        "ply_role":  ply_role, # (P,)
        "ply_side":  ply_side, # (P,)
        "ball_tok":  np.array([ball_x, ball_y, yard_n], dtype=np.float32),
        "t_idx":     np.arange(T, dtype=np.int64),
        "phys_xy":   phys_xy,  # (P,T,2)
        "resid":     resid,    # (P,T,2) or None
        "mask":      mask,     # (P,T) or None
    }
    return out

# ==============================
# Collate / loss
# ==============================
def play_collate_factory(scaler: FeatureScaler):
    def _collate(batch: List[Dict[str,Any]]) -> Dict[str,torch.Tensor]:
        B = len(batch)
        Pmax = max(b["ply_num"].shape[0] for b in batch)
        Tmax = max(b["t_idx"].shape[0] for b in batch)

        ply_num = np.zeros((B,Pmax,10), np.float32)
        ply_role= np.zeros((B,Pmax), np.int64)
        ply_side= np.zeros((B,Pmax), np.int64)
        ball_tok= np.zeros((B,3), np.float32)
        t_idx   = np.zeros((B,Tmax), np.int64)
        phys_xy = np.zeros((B,Pmax,Tmax,2), np.float32)
        resid   = np.zeros((B,Pmax,Tmax,2), np.float32)
        mask_pt = np.zeros((B,Pmax,Tmax), np.float32)
        pad_mask= np.zeros((B,1+Pmax), np.bool_)  # for [BALL]+players

        for i, b in enumerate(batch):
            P, T = b["ply_num"].shape[0], b["t_idx"].shape[0]
            pn = scaler.transform(b["ply_num"])
            ply_num[i,:P,:]    = pn
            ply_role[i,:P]     = b["ply_role"]
            ply_side[i,:P]     = b["ply_side"]
            ball_tok[i,:]      = b["ball_tok"]
            t_idx[i,:T]        = b["t_idx"]
            phys_xy[i,:P,:T,:] = b["phys_xy"]
            if b["resid"] is not None:
                resid[i,:P,:T,:] = b["resid"]
                mask_pt[i,:P,:T] = b["mask"]

            pad_mask[i,0]    = False
            pad_mask[i,1+P:] = True

        to = torch.tensor
        return {
            "ply_num":  to(ply_num),
            "ply_role": to(ply_role),
            "ply_side": to(ply_side),
            "ball_tok": to(ball_tok),
            "t_idx":    to(t_idx),
            "phys_xy":  to(phys_xy),
            "resid":    to(resid),
            "mask_pt":  to(mask_pt),
            "pad_mask": to(pad_mask),
        }
    return _collate

def masked_smoothl1(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
    role_ids: torch.Tensor | None = None, focus_role_id: int | None = None, focus_weight: float = 1.0
) -> torch.Tensor:
    """
    pred/target: (B,P,T,2), mask: (B,P,T)
    opzionale: weight >1.0 su un certo role_id (es. Targeted Receiver / Defensive Coverage)
    """
    pred   = torch.nan_to_num(pred,   nan=0.0, posinf=1e6, neginf=-1e6)
    target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    mask   = mask.float()
    diff = F.smooth_l1_loss(pred, target, reduction="none").mean(-1)  # (B,P,T)
    if role_ids is not None and focus_role_id is not None and focus_weight != 1.0:
        w = torch.ones_like(diff)
        same = (role_ids.unsqueeze(-1).expand_as(diff) == int(focus_role_id))
        w = w * (1.0 + (focus_weight - 1.0) * same.float())
        diff = diff * w
    diff = diff * mask
    denom = mask.sum().clamp_min(1.0)
    return diff.sum() / denom

# ==============================
# Early Stopping helper
# ==============================
class EarlyStopper:
    def __init__(self, patience=15, min_delta=1e-3, mode="min"):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.best = float("inf") if mode == "min" else -float("inf")
        self.num_bad = 0
        self.should_stop = False
        self.best_state = None

    def _is_improved(self, value):
        if self.mode == "min":
            return value < (self.best - self.min_delta)
        else:
            return value > (self.best + self.min_delta)

    def step(self, value, model: torch.nn.Module):
        if self._is_improved(value):
            self.best = float(value)
            self.num_bad = 0
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            return True
        else:
            self.num_bad += 1
            if self.num_bad >= self.patience:
                self.should_stop = True
            return False

# ==============================
# Build plays across weeks (for training)
# ==============================
def _iter_weeks_build_plays(weeks: List[str], with_truth: bool = True) -> List[Dict[str,Any]]:
    plays = []
    for w in weeks:
        fi = f"{TRAIN_DIR}/input_2023_w{w}.csv"
        fo = f"{TRAIN_DIR}/output_2023_w{w}.csv"
        if not (os.path.exists(fi) and os.path.exists(fo)):
            print(f"[skip] week {w} not found")
            continue
        df_in = pd.read_csv(fi)
        df_out= pd.read_csv(fo) if with_truth else None
        n_plays = df_in[["game_id","play_id"]].drop_duplicates().shape[0]
        for (g, p), grp in tqdm(df_in.groupby(["game_id","play_id"]), total=n_plays, desc=f"week {w}"):
            truth = None
            if with_truth:
                truth = df_out[(df_out.game_id==g)&(df_out.play_id==p)]
            out = build_features_for_transformer(grp, truth)
            if out:
                plays.append(out)
    return plays

# ==============================
# Save / Load checkpoints 
# ==============================
def _save_ckpt(model: nn.Module, cfg: dict, scaler: FeatureScaler, out_path: str):
    torch.save({"state_dict": model.state_dict(), "cfg": dict(cfg), "scaler_state": scaler.state()}, out_path)
    print(f"[save] checkpoint -> {out_path}")

def _load_weights_generic(path: str):
    if not isinstance(path, (str, os.PathLike)) or not os.path.exists(path):
        raise FileNotFoundError(path)
    ck = None
    try:
        from torch.serialization import safe_globals
        from numpy.core.multiarray import _reconstruct
        with safe_globals([_reconstruct]):
            ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ck.get("cfg", {}))
    state = ck["state_dict"]
    scaler_state = ck.get("scaler_state", {})
    return state, cfg, scaler_state

def load_dual_weights(off_path=OFF_WEIGHTS, def_path=DEF_WEIGHTS):
    global _OFF, _OFF_CFG, _DEF, _DEF_CFG
    s, c, _ = _load_weights_generic(off_path)
    _OFF_CFG = dict(c); _OFF = ResidualSetTransformer(**_OFF_CFG)
    _OFF.load_state_dict(s); _OFF.eval()
    s, c, _ = _load_weights_generic(def_path)
    _DEF_CFG = dict(c); _DEF = ResidualSetTransformer(**_DEF_CFG)
    _DEF.load_state_dict(s); _DEF.eval()
    print("[dual] loaded (offense + defense)")

def load_fuser_weights(fuse_path=FUSE_WEIGHTS):
    global _FUSE, _FUSE_CFG
    s, c, _ = _load_weights_generic(fuse_path)
    _FUSE_CFG = dict(c); _FUSE = GlobalFusionNet(**_FUSE_CFG)
    _FUSE.load_state_dict(s); _FUSE.eval()
    print("[fuser] loaded")

# ==============================
# AMP stub
# ==============================
class _NullScaler:
    def scale(self, x): return x
    def step(self, opt): opt.step()
    def update(self): pass

# ==============================
# Training dual transformers (Offense/Defense)
# ==============================
def train_dual_transformers(train_weeks: List[str],
                            epochs_off=EPOCHS_OFF, epochs_def=EPOCHS_DEF,
                            bs=BS,
                            off_path=OFF_WEIGHTS, def_path=DEF_WEIGHTS,
                            val_ratio=VAL_RATIO, weight_decay=WEIGHT_DECAY,
                            grad_clip=GRAD_CLIP):
    all_plays = _iter_weeks_build_plays(train_weeks, with_truth=True)
    if len(all_plays) < 2:
        raise RuntimeError("Not enough plays to train. Check TRAIN_DIR and week list.")

    random.seed(SEED); random.shuffle(all_plays)
    n_val = max(1, int(len(all_plays)*val_ratio))
    val_plays = all_plays[:n_val]
    trn_plays = all_plays[n_val:]

    scaler_off = FeatureScaler(); scaler_off.fit([b["ply_num"] for b in trn_plays])
    scaler_def = FeatureScaler(); scaler_def.fit([b["ply_num"] for b in trn_plays])

    coll_off = play_collate_factory(scaler_off)
    coll_def = play_collate_factory(scaler_def)

    def _batches(plays, batch_size):
        for i in range(0, len(plays), batch_size):
            yield plays[i:i+batch_size]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- OFFENSE ---
    off_cfg = {"d_model":128, "nhead":8, "nlayers":4, "d_ff":256, "dropout":DROPOUT}
    model_off = ResidualSetTransformer(**off_cfg).to(device)
    opt_off = torch.optim.AdamW(model_off.parameters(), lr=LR_OFF, weight_decay=weight_decay)

    steps_per_epoch_off = effective_steps_per_epoch(len(trn_plays), bs=bs, accum_steps=ACCUM_STEPS)
    sched_off = cosine_with_warmup(opt_off, WARMUP_STEPS, total_steps=steps_per_epoch_off*epochs_off,
                                   base_lr=LR_OFF, min_lr=MIN_LR)
    amp_scaler = (_NullScaler() if not (torch.cuda.is_available() and USE_AMP_TRAIN)
                  else torch.amp.GradScaler("cuda"))
    amp_ctx = (torch.amp.autocast(device_type="cuda") 
               if (torch.cuda.is_available() and USE_AMP_TRAIN) else nullcontext())
    es_off  = EarlyStopper(patience=15, min_delta=1e-3, mode="min")

    for ep in range(1, epochs_off+1):
        model_off.train(); tr_loss=0.0; ntr=0; opt_off.zero_grad(set_to_none=True)
        for step, chunk in enumerate(_batches(trn_plays, bs), start=1):
            batch = coll_off(chunk)
            for k in batch: batch[k] = batch[k].to(device)
            with amp_ctx:
                pred = model_off(batch["ply_num"], batch["ply_role"], batch["ply_side"],
                                 batch["ball_tok"], batch["t_idx"], batch["pad_mask"])
                loss = masked_smoothl1(
                    pred, batch["resid"], batch["mask_pt"],
                    role_ids=batch["ply_role"],
                    focus_role_id=ROLE_LUT["Targeted Receiver"], focus_weight=1.3
                ) / ACCUM_STEPS
            if torch.isnan(loss) or torch.isinf(loss):
                opt_off.zero_grad(set_to_none=True); continue
            amp_scaler.scale(loss).backward()
            if step % ACCUM_STEPS == 0:
                if grad_clip: torch.nn.utils.clip_grad_norm_(model_off.parameters(), grad_clip)
                amp_scaler.step(opt_off); amp_scaler.update()
                opt_off.zero_grad(set_to_none=True); sched_off.step()
            tr_loss += float(loss.item()) * ACCUM_STEPS; ntr += 1

        model_off.eval(); va_loss=0.0; nva=0
        with torch.no_grad():
            for chunk in _batches(val_plays, bs):
                batch = coll_off(chunk)
                for k in batch: batch[k] = batch[k].to(device)
                pred = model_off(batch["ply_num"], batch["ply_role"], batch["ply_side"],
                                 batch["ball_tok"], batch["t_idx"], batch["pad_mask"])
                loss = masked_smoothl1(
                    pred, batch["resid"], batch["mask_pt"],
                    role_ids=batch["ply_role"],
                    focus_role_id=ROLE_LUT["Targeted Receiver"], focus_weight=1.3
                )
                va_loss += float(loss.item()); nva += 1

        tr = tr_loss/max(1,ntr); va = va_loss/max(1,nva)
        print(f"[OFF ep {ep}] train {tr:.4f}  val {va:.4f}")
        es_off.step(va, model_off)
        if es_off.should_stop:
            print("[OFF] early stop triggered."); break

    if es_off.best_state is not None:
        model_off.load_state_dict(es_off.best_state)
    _save_ckpt(model_off.cpu(), off_cfg, scaler_off, off_path)
    print(f"saved: {off_path}")

    # --- DEFENSE ---
    def_cfg = {"d_model":128, "nhead":8, "nlayers":4, "d_ff":256, "dropout":DROPOUT}
    model_def = ResidualSetTransformer(**def_cfg).to(device)
    opt_def = torch.optim.AdamW(model_def.parameters(), lr=LR_DEF, weight_decay=weight_decay)

    steps_per_epoch_def = effective_steps_per_epoch(len(trn_plays), bs=bs, accum_steps=ACCUM_STEPS)
    sched_def = cosine_with_warmup(opt_def, WARMUP_STEPS, total_steps=steps_per_epoch_def*epochs_def,
                                   base_lr=LR_DEF, min_lr=MIN_LR)
    amp_scaler = (_NullScaler() if not (torch.cuda.is_available() and USE_AMP_TRAIN)
                  else torch.amp.GradScaler("cuda"))
    amp_ctx = (torch.amp.autocast(device_type="cuda") 
               if (torch.cuda.is_available() and USE_AMP_TRAIN) else nullcontext())
    es_def  = EarlyStopper(patience=15, min_delta=1e-3, mode="min")

    for ep in range(1, epochs_def+1):
        model_def.train(); tr_loss=0.0; ntr=0; opt_def.zero_grad(set_to_none=True)
        for step, chunk in enumerate(_batches(trn_plays, bs), start=1):
            batch = coll_def(chunk)
            for k in batch: batch[k] = batch[k].to(device)
            with amp_ctx:
                pred = model_def(batch["ply_num"], batch["ply_role"], batch["ply_side"],
                                 batch["ball_tok"], batch["t_idx"], batch["pad_mask"])
                loss = masked_smoothl1(
                    pred, batch["resid"], batch["mask_pt"],
                    role_ids=batch["ply_role"],
                    focus_role_id=ROLE_LUT["Defensive Coverage"], focus_weight=1.3
                ) / ACCUM_STEPS
            if torch.isnan(loss) or torch.isinf(loss):
                opt_def.zero_grad(set_to_none=True); continue
            amp_scaler.scale(loss).backward()
            if step % ACCUM_STEPS == 0:
                if grad_clip: torch.nn.utils.clip_grad_norm_(model_def.parameters(), grad_clip)
                amp_scaler.step(opt_def); amp_scaler.update()
                opt_def.zero_grad(set_to_none=True); sched_def.step()
            tr_loss += float(loss.item()) * ACCUM_STEPS; ntr += 1

        model_def.eval(); va_loss=0.0; nva=0
        with torch.no_grad():
            for chunk in _batches(val_plays, bs):
                batch = coll_def(chunk)
                for k in batch: batch[k] = batch[k].to(device)
                pred = model_def(batch["ply_num"], batch["ply_role"], batch["ply_side"],
                                 batch["ball_tok"], batch["t_idx"], batch["pad_mask"])
                loss = masked_smoothl1(
                    pred, batch["resid"], batch["mask_pt"],
                    role_ids=batch["ply_role"],
                    focus_role_id=ROLE_LUT["Defensive Coverage"], focus_weight=1.3
                )
                va_loss += float(loss.item()); nva += 1

        tr = tr_loss/max(1,ntr); va = va_loss/max(1,nva)
        print(f"[DEF ep {ep}] train {tr:.4f}  val {va:.4f}")
        es_def.step(va, model_def)
        if es_def.should_stop:
            print("[DEF] early stop triggered."); break

    if es_def.best_state is not None:
        model_def.load_state_dict(es_def.best_state)
    _save_ckpt(model_def.cpu(), def_cfg, scaler_def, def_path)
    print(f"saved: {def_path}")

    return off_path, def_path

# ==============================
# Train Global Fuser (requires _OFF/_DEF loaded)
# ==============================
def train_global_fuser(train_weeks: List[str],
                       epochs=EPOCHS_FUSE, bs=BS,
                       fuse_path=FUSE_WEIGHTS, val_ratio=VAL_RATIO,
                       weight_decay=WEIGHT_DECAY, grad_clip=GRAD_CLIP) -> str:
    if _OFF is None or _DEF is None:
        raise RuntimeError("Fuser training requires OFF/DEF loaded.")

    all_plays = _iter_weeks_build_plays(train_weeks, with_truth=True)
    if len(all_plays) < 2:
        raise RuntimeError("Not enough plays for fuser training.")

    random.seed(SEED); random.shuffle(all_plays)
    n_val = max(1, int(len(all_plays)*val_ratio))
    val_plays = all_plays[:n_val]
    trn_plays = all_plays[n_val:]

    fuse_scaler = FeatureScaler(); fuse_scaler.fit([b["ply_num"] for b in trn_plays])
    coll = play_collate_factory(fuse_scaler)

    def _batches(plays, batch_size):
        for i in range(0, len(plays), batch_size):
            yield plays[i:i+batch_size]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- FREEZE + MOVE OFF/DEF TO DEVICE ---
    _OFF.eval(); _DEF.eval()
    for p in _OFF.parameters(): p.requires_grad = False
    for p in _DEF.parameters(): p.requires_grad = False
    _OFF.to(device)
    _DEF.to(device)

    fuse_cfg = {"d_model":128, "nhead":8, "nlayers":2, "d_ff":256, "dropout":DROPOUT}
    model = GlobalFusionNet(**fuse_cfg).to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR_FUSE, weight_decay=weight_decay)

    steps_per_epoch = effective_steps_per_epoch(len(trn_plays), bs=bs, accum_steps=ACCUM_STEPS)
    sched = cosine_with_warmup(opt, WARMUP_STEPS, total_steps=steps_per_epoch*epochs,
                               base_lr=LR_FUSE, min_lr=MIN_LR)
    amp_scaler = (_NullScaler() if not (torch.cuda.is_available() and USE_AMP_TRAIN)
                  else torch.amp.GradScaler("cuda"))
    amp_ctx = (torch.amp.autocast(device_type="cuda") 
               if (torch.cuda.is_available() and USE_AMP_TRAIN) else nullcontext())
    es    = EarlyStopper(patience=18, min_delta=1e-3, mode="min")

    for ep in range(1, epochs+1):
        model.train(); tr=0.0; ntr=0; opt.zero_grad(set_to_none=True)
        for step, chunk in enumerate(_batches(trn_plays, bs), start=1):
            batch = coll(chunk)
            for k in batch: batch[k] = batch[k].to(device)
            with torch.no_grad():
                off_res = _OFF(batch["ply_num"], batch["ply_role"], batch["ply_side"],
                               batch["ball_tok"], batch["t_idx"], batch["pad_mask"])
                def_res = _DEF(batch["ply_num"], batch["ply_role"], batch["ply_side"],
                               batch["ball_tok"], batch["t_idx"], batch["pad_mask"])
                target  = batch["resid"]

            with amp_ctx:
                w = model(batch["ply_num"], batch["ply_role"], batch["ply_side"],
                          batch["ball_tok"], batch["t_idx"], batch["pad_mask"],
                          off_res.detach(), def_res.detach())
                fused_resid = (w[...,1:2]*off_res + w[...,2:3]*def_res)
                loss = masked_smoothl1(fused_resid, target, batch["mask_pt"])
                # entropy regularization (evita pesi troppo "spigolosi")
                ent = (-w * torch.log(w.clamp_min(1e-6))).sum(-1).mean()
                loss = (loss + ENTROPY_REG * (-ent)) / ACCUM_STEPS

            if torch.isnan(loss) or torch.isinf(loss):
                opt.zero_grad(set_to_none=True); continue
            amp_scaler.scale(loss).backward()
            if step % ACCUM_STEPS == 0:
                if grad_clip: torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                amp_scaler.step(opt); amp_scaler.update()
                opt.zero_grad(set_to_none=True); sched.step()
            tr += float(loss.item()) * ACCUM_STEPS; ntr += 1

        model.eval(); va=0.0; nva=0
        with torch.no_grad():
            for chunk in _batches(val_plays, bs):
                batch = coll(chunk)
                for k in batch: batch[k] = batch[k].to(device)
                off_res = _OFF(batch["ply_num"], batch["ply_role"], batch["ply_side"],
                               batch["ball_tok"], batch["t_idx"], batch["pad_mask"])
                def_res = _DEF(batch["ply_num"], batch["ply_role"], batch["ply_side"],
                               batch["ball_tok"], batch["t_idx"], batch["pad_mask"])
                w = model(batch["ply_num"], batch["ply_role"], batch["ply_side"],
                          batch["ball_tok"], batch["t_idx"], batch["pad_mask"],
                          off_res, def_res)
                fused_resid = (w[...,1:2]*off_res + w[...,2:3]*def_res)
                loss = masked_smoothl1(fused_resid, batch["resid"], batch["mask_pt"])
                va += float(loss.item()); nva += 1

        tr = tr/max(1,ntr); va = va/max(1,nva)
        print(f"[FUSE ep {ep}] train {tr:.4f}  val {va:.4f}")
        es.step(va, model)
        if es.should_stop:
            print("[FUSE] early stop triggered."); break

    if es.best_state is not None:
        model.load_state_dict(es.best_state)
    _save_ckpt(model.cpu(), fuse_cfg, fuse_scaler, fuse_path)
    print(f"saved: {fuse_path}")
    return fuse_path

# ==============================
# predict_play (Kaggle entrypoint)
# ==============================
def _model_device(m: torch.nn.Module) -> torch.device:
    return next(m.parameters()).device if m is not None else torch.device("cpu")

def predict_play(input_play_df: pd.DataFrame) -> pd.DataFrame:
    """
    Must return:
      [game_id, play_id, nfl_id, frame_id, x, y]
    """
    # --- physics baseline ---
    norm = flip_play_if_needed(input_play_df)
    last = last_frame_per_player(norm)
    preds = []
    for _, row in last.iterrows():
        for k, xp, yp in predict_traj_for_row_physics(row):
            preds.append((row["game_id"], row["play_id"], row["nfl_id"], k, xp, yp))
    out = pd.DataFrame(preds, columns=["game_id","play_id","nfl_id","frame_id","x","y"])

    # --- ML correction (dual or fuser) ---
    if USE_TRANSFORMERS and (_OFF is not None) and (_DEF is not None):
        feats = build_features_for_transformer(input_play_df, output_play_df=None)
        if feats:
            scaler = FeatureScaler(); scaler.fit([feats["ply_num"]])
            collate = play_collate_factory(scaler)
            batch = collate([feats])

            dev = _model_device(_OFF)
            _OFF.to(dev).eval()
            _DEF.to(dev).eval()

            for k in batch:
                if k in ("ply_role", "ply_side", "t_idx"):
                    batch[k] = batch[k].long().to(dev)
                elif batch[k].dtype.is_floating_point:
                    batch[k] = batch[k].float().to(dev)
                else:
                    batch[k] = batch[k].to(dev)

            with torch.no_grad():
                off_res = _OFF(batch["ply_num"], batch["ply_role"], batch["ply_side"],
                               batch["ball_tok"], batch["t_idx"], batch["pad_mask"])   # (1,P,T,2)
                def_res = _DEF(batch["ply_num"], batch["ply_role"], batch["ply_side"],
                               batch["ball_tok"], batch["t_idx"], batch["pad_mask"])   # (1,P,T,2)

                if USE_FUSER and (_FUSE is not None):
                    _FUSE.to(dev).eval()
                    w = _FUSE(batch["ply_num"], batch["ply_role"], batch["ply_side"],
                              batch["ball_tok"], batch["t_idx"], batch["pad_mask"],
                              off_res, def_res)                                       # (1,P,T,3)
                    resid = (w[...,1:2]*off_res + w[...,2:3]*def_res)                 # (1,P,T,2)
                else:
                    resid = 0.5 * (off_res + def_res)

                resid = resid[0].detach().cpu().numpy()

            P = feats["ply_num"].shape[0]
            T = feats["t_idx"].shape[0]
            phys_xy = feats["phys_xy"]                       # (P,T,2)
            xy = phys_xy + resid
            if PHYS_BLEND > 0:
                xy = (1.0 - PHYS_BLEND)*xy + PHYS_BLEND*phys_xy

            rows = []
            order_ids = feats["order_ids"]
            gid = int(last["game_id"].iloc[0]); pid = int(last["play_id"].iloc[0])
            for i in range(P):
                nfl = int(order_ids[i])
                for t in range(T):
                    rows.append((gid, pid, nfl, t+1, float(xy[i,t,0]), float(xy[i,t,1])))
            out = pd.DataFrame(rows, columns=["game_id","play_id","nfl_id","frame_id","x","y"])

    return out

# ==============================
# Evaluation (RMSE)
# ==============================
def rmse_merge(m: pd.DataFrame) -> float:
    se = (m["x_true"] - m["x_pred"])**2 + (m["y_true"] - m["y_pred"])**2
    return float(np.sqrt(se.mean()))

def trajectory_iou(m: pd.DataFrame) -> float:
    """
    IoU tra le celle di campo visitate da traiettoria vera e predetta.
    Discretizziamo il campo in una griglia (circa 1 yard per cella).
    """
    if m.empty:
        return float("nan")
    
    # True coords
    x_t = m["x_true"].to_numpy()
    y_t = m["y_true"].to_numpy()
    # Pred coords
    x_p = m["x_pred"].to_numpy()
    y_p = m["y_pred"].to_numpy()

    # Clip ai limiti del campo
    x_t = np.clip(x_t, 0.0, 119.999)
    y_t = np.clip(y_t, 0.0, 53.999)
    x_p = np.clip(x_p, 0.0, 119.999)
    y_p = np.clip(y_p, 0.0, 53.999)

    # Griglia 1x1 yard
    ix_t = x_t.astype(int)
    iy_t = y_t.astype(int)
    ix_p = x_p.astype(int)
    iy_p = y_p.astype(int)

    # Codifica cella come indice unico: col + 120 * row
    idx_t = ix_t + 120 * iy_t
    idx_p = ix_p + 120 * iy_p

    set_t = set(idx_t.tolist())
    set_p = set(idx_p.tolist())

    if not set_t and not set_p:
        return 1.0  # caso degenerate, nessun punto

    inter = len(set_t & set_p)
    union = len(set_t | set_p)
    if union == 0:
        return 0.0
    return inter / union

def evaluate_week(data_dir: str, week: str, verbose: bool = True) -> Tuple[float | None, pd.DataFrame | None]:
    fi = f"{data_dir}/input_2023_w{week}.csv"
    fo = f"{data_dir}/output_2023_w{week}.csv"
    if not (os.path.exists(fi) and os.path.exists(fo)):
        if verbose: print(f"[skip] Week {week}: files not found in {data_dir}")
        return None, None
    df_in  = pd.read_csv(fi)
    df_out = pd.read_csv(fo)

    parts = []
    n_plays = df_in[["game_id","play_id"]].drop_duplicates().shape[0]
    for (g, p), grp in tqdm(df_in.groupby(["game_id","play_id"]), total=n_plays, disable=not verbose, desc=f"Week {week}"):
        pred = predict_play(grp)
        tru  = df_out[(df_out.game_id==g)&(df_out.play_id==p)]
        if tru.empty or pred.empty:
            continue
        m = tru.merge(pred, on=["game_id","play_id","nfl_id","frame_id"], suffixes=("_true","_pred"))
        if not m.empty:
            parts.append(m)
    if not parts:
        if verbose: print(f"[warn] Week {week}: no valid merges")
        return None, None
    merged = pd.concat(parts, ignore_index=True)
    score = rmse_merge(merged)
    iou   = trajectory_iou(merged)
    if verbose:
        print(f"Week {week}: RMSE={score:.4f} | IoU={iou:.4f}")
    return score, merged

def evaluate_all(data_dir: str) -> Dict[str,float]:
    scores = {}
    print("Evaluating available weeks...\n")
    for w in [f"{i:02d}" for i in range(1,19)]:
        s, _ = evaluate_week(data_dir, w, verbose=False)
        if s is not None:
            print(f"Week {w}: {s:.4f}")
            scores[w] = s
        else:
            print(f"[skip] Week {w}: no score")
    if scores:
        avg_rmse = np.mean(list(scores.values()))
        print(f"\nAvg RMSE over {len(scores)} weeks: {avg_rmse:.4f}")
    else:
        print("No valid weeks evaluated.")
    return scores

def evaluate_mode(label: str,
                  use_transformers: bool,
                  use_fuser: bool,
                  data_dir: str = TRAIN_DIR) -> Dict[str, float]:
    """
    Valuta il modello con una certa combinazione di flag:
      - use_transformers = False, use_fuser = False  -> solo fisica
      - use_transformers = True,  use_fuser = False  -> OFF/DEF (media)
      - use_transformers = True,  use_fuser = True   -> OFF/DEF + FUSER

    Stampa RMSE e IoU per ogni week e le medie finali.
    Ritorna un dict con le medie: {"rmse": avg_rmse, "iou": avg_iou}.
    """
    global USE_TRANSFORMERS, USE_FUSER
    old_t, old_f = USE_TRANSFORMERS, USE_FUSER
    USE_TRANSFORMERS, USE_FUSER = use_transformers, use_fuser

    print(f"\n== {label} ==")

    weeks = [f"{i:02d}" for i in range(1, 19)]
    rmse_list = []
    iou_list  = []

    for w in weeks:
        # Chiediamo a evaluate_week i dati (senza stampa dettagli)
        score, merged = evaluate_week(data_dir, w, verbose=False)
        if score is None or merged is None or merged.empty:
            print(f"[skip] Week {w}: no score")
            continue
        # Calcoliamo IoU a partire dal merged
        iou = trajectory_iou(merged)
        rmse_list.append(score)
        iou_list.append(iou)
        print(f"Week {w}: RMSE={score:.4f} | IoU={iou:.4f}")

    if rmse_list:
        avg_rmse = float(np.mean(rmse_list))
        avg_iou  = float(np.mean(iou_list))
        print(f"\nAvg RMSE over {len(rmse_list)} weeks: {avg_rmse:.4f}")
        print(f"Avg IoU  over {len(iou_list)} weeks:  {avg_iou:.4f}")
    else:
        avg_rmse = float("nan")
        avg_iou  = float("nan")
        print("No valid weeks evaluated.")

    # ripristina flag
    USE_TRANSFORMERS, USE_FUSER = old_t, old_f
    return {"rmse": avg_rmse, "iou": avg_iou}

# ==============================
# Plotting utilities
# ==============================
def plot_field(ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(10,4.6))
    ax.set_xlim(0, 120); ax.set_ylim(0, 53.3); ax.set_aspect('equal')
    ax.add_patch(plt.Rectangle((0,0), 120, 53.3, fill=False, lw=1.2, color='darkgreen'))
    for x in range(10, 120, 10):
        ax.axvline(x, ls='--', lw=0.5, color='lightgray')
    ax.set_xlabel("X (yards)"); ax.set_ylabel("Y (yards)")
    return ax

def plot_play_trajs(truth_df=None, pred_df=None, title=""):
    ax = plot_field()
    if truth_df is not None and not truth_df.empty:
        for _, g in truth_df.groupby("nfl_id"):
            ax.plot(g["x"], g["y"], ls='--', lw=1, alpha=0.4)
    if pred_df is not None and not pred_df.empty:
        colors = plt.cm.tab10.colors
        for i, (_, g) in enumerate(pred_df.groupby("nfl_id")):
            ax.plot(g["x"], g["y"], lw=1.8, alpha=0.9, color=colors[i % len(colors)])
    ax.set_title(title or "Trajectories — truth vs pred")
    plt.show()

def plot_week_samples(week: str, k: int = 2):
    fi = f"{TRAIN_DIR}/input_2023_w{week}.csv"
    fo = f"{TRAIN_DIR}/output_2023_w{week}.csv"
    if not (os.path.exists(fi) and os.path.exists(fo)):
        print(f"[plot] week {week} not available")
        return
    df_in  = pd.read_csv(fi)
    df_out = pd.read_csv(fo)
    plays = list(df_in.groupby(["game_id","play_id"]))
    random.shuffle(plays)
    for (g,p), grp in plays[:k]:
        pred  = predict_play(grp)
        truth = df_out[(df_out.game_id==g)&(df_out.play_id==p)][["nfl_id","frame_id","x","y"]]
        plot_play_trajs(truth_df=truth, pred_df=pred, title=f"Week {week} • Game {g} • Play {p}")

# ==============================
# Test/Submission helpers
# ==============================
def _find_test_paths():
    ti = os.path.join(ROOT_DIR, "test_input.csv")
    t  = os.path.join(ROOT_DIR, "test.csv")
    return (ti if os.path.exists(ti) else None,
            t  if os.path.exists(t)  else None)

def predict_full_test_from_input(df_test_in: pd.DataFrame) -> pd.DataFrame:
    preds = []
    for (g,p), grp in df_test_in.groupby(["game_id","play_id"]):
        out = predict_play(grp)
        preds.append(out)
    return pd.concat(preds, ignore_index=True) if preds else pd.DataFrame(columns=["game_id","play_id","nfl_id","frame_id","x","y"])

def coverage_vs_test_keys(df_test: pd.DataFrame, pred: pd.DataFrame):
    key_cols = ["game_id","play_id","nfl_id","frame_id"]
    exp = df_test[key_cols].drop_duplicates()
    got = pred[key_cols].drop_duplicates()
    m = exp.merge(got, on=key_cols, how="left", indicator=True)
    miss = m[m["_merge"]=="left_only"][key_cols]
    cov = 100.0 * (1.0 - len(miss)/max(1,len(exp)))
    return cov, miss, (exp, got)

# ---------- Make submission (veloce) ----------
def make_submission_from_test_input(test_input_path: str,
                                    out_path: str = "/kaggle/working/submission.csv") -> str:
    df_in = pd.read_csv(test_input_path)
    pred  = predict_full_test_from_input(df_in)
    pred = pred.sort_values(["game_id","play_id","nfl_id","frame_id"]).reset_index(drop=True)
    int_cols = ["game_id","play_id","nfl_id","frame_id"]
    pred[int_cols] = pred[int_cols].astype("int64")
    pred[["x","y"]] = pred[["x","y"]].astype("float32")
    pred.to_csv(out_path, index=False)
    print(f"[submission] saved -> {out_path}  | rows={len(pred)}")
    return out_path

# ---------- Make submission (con sample_submission) ----------
def make_submission_with_sample(test_input_path: str,
                                sample_path: str,
                                out_path: str = "/kaggle/working/submission.csv") -> str:
    df_in = pd.read_csv(test_input_path)
    ss    = pd.read_csv(sample_path)  # garantisce colonne/ordinamento
    pred  = predict_full_test_from_input(df_in)
    keys = ["game_id","play_id","nfl_id","frame_id"]
    m = ss[keys].merge(pred, on=keys, how="left")
    m[["x","y"]] = m[["x","y"]].astype("float32").fillna(0.0)
    m.to_csv(out_path, index=False)
    print(f"[submission] saved -> {out_path}  | rows={len(m)} (aligned to sample)")
    return out_path

# ==============================
# __main__ — full flow
# ==============================
if __name__ == "__main__":
    train_weeks = [f"{i:02d}" for i in range(1, 19)]

    # --- A) Baseline physics ONLY ---
    scores_base = evaluate_mode(
        label="Baseline physics (no ML)",
        use_transformers=False,
        use_fuser=False,
        data_dir=TRAIN_DIR,
    )

    # --- B) Train OFF/DEF se mancano ---
    if not (os.path.exists(OFF_WEIGHTS) and os.path.exists(DEF_WEIGHTS)):
        print("\n[train] Weights not found -> training OFF/DEF.")
        train_dual_transformers(
            train_weeks=train_weeks,
            epochs_off=EPOCHS_OFF,
            epochs_def=EPOCHS_DEF,
            bs=BS,
            off_path=OFF_WEIGHTS,
            def_path=DEF_WEIGHTS,
            val_ratio=VAL_RATIO,
            weight_decay=WEIGHT_DECAY,
            grad_clip=GRAD_CLIP,
        )
    else:
        print("\n[train] OFF/DEF weights present — skipping training.")

    # carico i pesi appena addestrati (o quelli esistenti)
    load_dual_weights(OFF_WEIGHTS, DEF_WEIGHTS)
    USE_TRANSFORMERS = True
    USE_FUSER = False  # solo OFF/DEF, senza fuser

    # --- Plot casuale dopo training OFF/DEF ---
    print("\n[plot] Sample plays after OFF/DEF training/loading")
    sample_week = random.choice(train_weeks)
    print(f"[plot] Using week {sample_week} for OFF/DEF visual check")
    plot_week_samples(sample_week, k=2)

    # --- C) Valutazione dopo OFF/DEF (senza fuser) ---
    scores_dual = evaluate_mode(
        label="Dual transformers (OFF + DEF, avg of both)",
        use_transformers=True,
        use_fuser=False,
        data_dir=TRAIN_DIR,
    )

    # --- D) Train FUSER se mancante ---
    if not os.path.exists(FUSE_WEIGHTS):
        print("\n[train] Fuser weights not found -> training.")
        train_global_fuser(
            train_weeks=train_weeks,
            epochs=EPOCHS_FUSE,
            bs=BS,
            fuse_path=FUSE_WEIGHTS,
            val_ratio=VAL_RATIO,
            weight_decay=WEIGHT_DECAY,
            grad_clip=GRAD_CLIP,
        )
    else:
        print("\n[train] Fuser weights present — skipping training.")

    # carico il fuser
    load_fuser_weights(FUSE_WEIGHTS)
    USE_TRANSFORMERS = True
    USE_FUSER = True

    # --- Plot casuale dopo training FUSER ---
    print("\n[plot] Sample plays after FUSER training/loading")
    sample_week = random.choice(train_weeks)
    print(f"[plot] Using week {sample_week} for FUSER visual check")
    plot_week_samples(sample_week, k=2)

    # --- E) Valutazione modello completo ---
    scores_fused = evaluate_mode(
        label="Hybrid physics + OFF/DEF + FUSER",
        use_transformers=True,
        use_fuser=True,
        data_dir=TRAIN_DIR,
    )

    # --- F) Submission finale sul test ---
    TEST_INPUT = os.path.join(ROOT_DIR, "test_input.csv")
    SAMPLE_SUB = os.path.join(ROOT_DIR, "sample_submission.csv")
    if not os.path.exists(TEST_INPUT):
        raise FileNotFoundError(TEST_INPUT)

    print("\n== Generating FINAL submission on test set ==")
    if os.path.exists(SAMPLE_SUB):
        make_submission_with_sample(TEST_INPUT, SAMPLE_SUB)
    else:
        make_submission_from_test_input(TEST_INPUT)

    # --- G) Coverage check opzionale ---
    TEST_INPUT_CSV, TEST_CSV = _find_test_paths()
    if TEST_INPUT_CSV and TEST_CSV:
        df_test_in = pd.read_csv(TEST_INPUT_CSV)
        df_test    = pd.read_csv(TEST_CSV)
        pred_test  = predict_full_test_from_input(df_test_in)
        print("[pred_test] shape:", pred_test.shape)
        cov, miss, _ = coverage_vs_test_keys(df_test, pred_test)
        print(f"Coverage on test keys: {cov:.2f}%  | missing: {len(miss)}")
    else:
        print("[test] mock test files not found — skipping.")