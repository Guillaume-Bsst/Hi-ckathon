"""Transformer trained from scratch on the speeches: our own BPE tokenizer and a small encoder.

No pre-trained weights are used anywhere: the tokenizer vocabulary and every network weight are learned
on the training speeches only.
"""

import math
import time

import numpy as np
import torch
import torch.nn as nn
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers

from .metrics import format_report, report

PAD, CLS = "[PAD]", "[CLS]"


class SpeechTokenizer:
    """Byte-level BPE tokenizer learned on the training speeches (French and English together)."""

    def __init__(self, vocab_size: int = 32_000, max_len: int = 192):
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.tok: Tokenizer | None = None

    def fit(self, texts: list[str]) -> "SpeechTokenizer":
        tok = Tokenizer(models.BPE(unk_token=None))
        tok.normalizer = normalizers.NFC()
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
        trainer = trainers.BpeTrainer(vocab_size=self.vocab_size, special_tokens=[PAD, CLS], min_frequency=3,
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
        tok.train_from_iterator(texts, trainer=trainer)
        self.tok = tok
        return self

    def encode(self, texts: list[str]) -> list[list[int]]:
        """Token ids, truncated to max_len (the opening of a speech carries its tone)."""
        cls = self.tok.token_to_id(CLS)
        return [[cls] + e.ids[: self.max_len - 1] for e in self.tok.encode_batch(texts)]

    def __getstate__(self):
        state = self.__dict__.copy()
        state["tok"] = self.tok.to_str() if self.tok is not None else None
        return state

    def __setstate__(self, state):
        tok = state.pop("tok")
        self.__dict__.update(state)
        self.tok = Tokenizer.from_str(tok) if tok is not None else None


class SpeechEncoder(nn.Module):
    """Transformer encoder over tokens, pooled, then joined with the tabular companion measures."""

    def __init__(self, vocab_size: int, n_tabular: int, max_len: int, d_model: int = 256, n_layers: int = 4,
                 n_heads: int = 4, dropout: float = 0.1, n_out: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.tab = nn.Sequential(nn.Linear(n_tabular, d_model), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, n_out))

    def forward(self, ids: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        mask = ids == 0
        pos = torch.arange(ids.shape[1], device=ids.device)
        h = self.norm(self.encoder(self.embed(ids) + self.pos(pos), src_key_padding_mask=mask))
        keep = (~mask).unsqueeze(-1).float()
        mean = (h * keep).sum(1) / keep.sum(1).clamp(min=1.0)
        return self.head(torch.cat([h[:, 0], mean, self.tab(tab)], dim=-1))


def _pad(seqs: list[list[int]]) -> torch.Tensor:
    width = max(len(s) for s in seqs)
    out = torch.zeros(len(seqs), width, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def _batches(order: np.ndarray, ids: list[list[int]], batch_size: int):
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        yield idx, _pad([ids[i] for i in idx])


class NeuralStage:
    """K-fold training of SpeechEncoder; fold models are averaged at prediction time."""

    def __init__(self, epochs: int = 3, batch_size: int = 256, lr: float = 5e-4, max_len: int = 192, seed: int = 2026):
        self.epochs, self.batch_size, self.lr, self.max_len, self.seed = epochs, batch_size, lr, max_len, seed
        self.tokenizer = SpeechTokenizer(max_len=max_len)
        self.models: list[dict] = []
        self.tab_mean = self.tab_std = self.y_mean = self.y_std = None
        self.n_tabular = 0

    def _prep_tab(self, tab: np.ndarray) -> np.ndarray:
        return np.nan_to_num((tab - self.tab_mean) / self.tab_std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def _new_model(self) -> SpeechEncoder:
        return SpeechEncoder(self.tokenizer.vocab_size, self.n_tabular, self.max_len)

    def _predict_one(self, state: dict, ids, tab: np.ndarray, device: str) -> np.ndarray:
        model = self._new_model()
        model.load_state_dict(state)
        model.to(device).eval()
        order = np.argsort([len(s) for s in ids], kind="stable")
        out = np.zeros((len(ids), 2), dtype=np.float32)
        with torch.no_grad(), torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16,
                                             enabled=device == "cuda"):
            for idx, batch in _batches(order, ids, 1024):
                pred = model(batch.to(device), torch.from_numpy(tab[idx]).to(device))
                out[idx] = pred.float().cpu().numpy()
        return out * self.y_std + self.y_mean

    def _train_one(self, ids, tab, y, tr, va, device) -> tuple[dict, np.ndarray]:
        torch.manual_seed(self.seed)
        model = self._new_model().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=0.01)
        steps = self.epochs * math.ceil(len(tr) / self.batch_size)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps, pct_start=0.05)
        yt = torch.from_numpy((y - self.y_mean) / self.y_std).float()
        rng = np.random.default_rng(self.seed)
        lengths = np.array([len(s) for s in ids])
        for epoch in range(self.epochs):
            model.train()
            t0 = time.time()
            # bucket by length for speed, then shuffle the buckets
            perm = tr[rng.permutation(len(tr))]
            chunks = [perm[i : i + self.batch_size * 50] for i in range(0, len(perm), self.batch_size * 50)]
            order = np.concatenate([c[np.argsort(lengths[c], kind="stable")] for c in chunks])
            batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
            rng.shuffle(batches)
            total = 0.0
            for idx in batches:
                ids_b = _pad([ids[i] for i in idx]).to(device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    pred = model(ids_b, torch.from_numpy(tab[idx]).to(device))
                loss = nn.functional.mse_loss(pred.float(), yt[idx].to(device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                total += loss.item() * len(idx)
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if len(va) == 0:
                print(f"    epoch {epoch}: train mse {total / len(tr):.4f} ({time.time() - t0:.0f}s)", flush=True)
                continue
            pred_va = self._predict_one(state, [ids[i] for i in va], tab[va], device)
            print(f"    epoch {epoch}: train mse {total / len(tr):.4f} ({time.time() - t0:.0f}s) | "
                  f"{format_report(report(y[va], pred_va))}", flush=True)
        return state, (pred_va if len(va) else None)

    def fit_oof(self, texts: list[str], tab: np.ndarray, y: np.ndarray, folds, device: str = "cuda",
                refit_full: bool = True) -> np.ndarray:
        """Learn the tokenizer, train one network per fold and return out-of-fold predictions.

        With refit_full, a last network is trained on every row and used alone at prediction time (five times
        cheaper than averaging the fold networks, which matters for CPU inference)."""
        self.tokenizer.fit(texts)
        ids = self.tokenizer.encode(texts)
        self.tab_mean, self.tab_std = np.nanmean(tab, 0), np.nanstd(tab, 0) + 1e-6
        self.y_mean, self.y_std = y.mean(0), y.std(0)
        self.n_tabular = tab.shape[1]
        tab = self._prep_tab(tab)
        oof = np.zeros_like(y, dtype=np.float32)
        self.models = []
        for k, (tr, va) in enumerate(folds):
            state, oof[va] = self._train_one(ids, tab, y, tr, va, device)
            self.models.append(state)
            print(f"  neural fold {k}: {format_report(report(y[va], oof[va]))}", flush=True)
        if refit_full:
            state, _ = self._train_one(ids, tab, y, np.arange(len(y)), np.array([], dtype=int), device)
            self.models = [state]
            print("  neural refit on all rows done", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return oof

    def predict(self, texts: list[str], tab: np.ndarray, device: str | None = None) -> np.ndarray:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ids = self.tokenizer.encode(texts)
        tab = self._prep_tab(tab)
        return np.mean([self._predict_one(s, ids, tab, device) for s in self.models], axis=0)
