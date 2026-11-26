"""pe_transformer.py
位置符号化器 (Positional Encoding; PE) の効果を比較するための小型 Transformer

百人一首の上の句 (ひらがな) をエンコーダで符号化し，下の句をデコーダで生成する。
PE は 3 種類から選択でき，エンコーダとデコーダで別々に指定できる。

    'none'       : PE なし (NoPE)
    'sinusoidal' : Vaswani+ (2017) の正弦波 PE。埋め込みに加算する (絶対位置)
    'rope'       : 回転位置埋め込み (Su+ 2021)。self-attention の Q, K を回転させる (相対位置)

CDP_ja/transformer.py (2023) からの主な変更点
    1. 教師強制のずらし: デコーダ入力 = <SOS>+下の句，教師信号 = 下の句+<EOS>。
       旧版は入力と教師が同一系列で，かつ因果マスクが対角成分を通すため，
       デコーダが入力文字を写すだけで損失が下がっていた。
    2. 評価: 上の句だけを与え，下の句を 1 文字ずつ生成する (貪欲復号)。
       旧版は正解の下の句をデコーダに与えたまま正誤を判定していた。
    3. デバイスをモデル全体で 1 つに統一 (cuda > mps > cpu)。Colab と Mac の両方で動作する。
    4. PE の種類をエンコーダ/デコーダ別に指定可能。RoPE は self-attention にのみ適用し，
       cross-attention には適用しない (クエリ=下の句，キー=上の句 で系列が異なり，
       両者の相対位置には意味がないため)。
    5. ミニバッチ学習 (パディングとマスクに対応)。

author: 浅川伸一 (2023 原版), 2026 改訂
"""

from __future__ import annotations

import json
import math
import os
import random
import unicodedata
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

PAD, SOS, EOS, UNK = 0, 1, 2, 3
SPECIAL_TOKENS = ['<PAD>', '<SOS>', '<EOS>', '<UNK>']
PE_TYPES = ('none', 'sinusoidal', 'rope')


# ---------------------------------------------------------------------------
# 環境
# ---------------------------------------------------------------------------
def get_device() -> torch.device:
    """利用可能なデバイスを返す: cuda (Colab GPU) > mps (Apple Silicon) > cpu"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def init_seed(seed: int = 42) -> None:
    """乱数の種を設定する (mps では完全な再現性は保証されない)"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# データ
# ---------------------------------------------------------------------------
CHIHAYA_URL = 'http://www.diana.dti.ne.jp/~fujikura/List/List.html'


def _strip_dakuten(s: str) -> str:
    """濁点・半濁点を除く (例: 'さびしさ' -> 'さひしさ')。データ中の表記ゆれ対策"""
    return unicodedata.normalize(
        'NFC', ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn'))


def _scrape_chihaya(url: str = CHIHAYA_URL) -> dict:
    """元ノートブックと同じ方法で百人一首を取得する (chihaya.json がない場合の予備)"""
    import requests
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(requests.get(url, timeout=30).content, 'html.parser')
    body = list(soup.children)[0]
    chihaya, m, N = {}, [], None
    for i, p in enumerate(body.getText().split()[1:-1], start=1):
        mod = i % 7
        if mod == 0:
            chihaya[str(N)] = m
            m = []
        elif mod == 1:
            N = int(p)
        elif mod > 2:
            m.append(p)
    return chihaya


def load_chihaya(path: str = 'chihaya.json', normalize: bool = True) -> list[tuple[str, str]]:
    """百人一首を読み込み [(上の句, 下の句), ...] (ひらがな) を返す。

    chihaya.json の形式: {"1": [漢字上の句, 漢字下の句, ひらがな上の句, ひらがな下の句], ...}
    ファイルがなければウェブから取得して保存する。
    normalize=True なら濁点を除いて清音に統一する (元データの表記ゆれ対策)。
    """
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            raw = json.load(f)
    else:
        raw = _scrape_chihaya()
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(raw, f, ensure_ascii=False, indent=1)
    pairs = []
    for k in sorted(raw, key=int):
        kami, shimo = raw[k][2], raw[k][3]
        if normalize:
            kami, shimo = _strip_dakuten(kami), _strip_dakuten(shimo)
        pairs.append((kami, shimo))
    return pairs


class Vocab:
    """文字単位の語彙"""

    def __init__(self, pairs: list[tuple[str, str]]):
        chars = sorted({c for kami, shimo in pairs for c in kami + shimo})
        self.itos = SPECIAL_TOKENS + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, s: str) -> list[int]:
        return [self.stoi.get(c, UNK) for c in s]

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == EOS:
                break
            if i in (PAD, SOS):
                continue
            out.append(self.itos[i])
        return ''.join(out)


def make_tensors(pairs, vocab: Vocab, device):
    """全データをパディング済みテンソルにする。
    src     : <SOS> 上の句 <EOS>
    tgt_in  : <SOS> 下の句          (デコーダ入力)
    tgt_out :       下の句 <EOS>    (教師信号; tgt_in を 1 つ左にずらしたもの)
    """
    def pad(seqs):
        L = max(len(s) for s in seqs)
        return torch.tensor([s + [PAD] * (L - len(s)) for s in seqs], dtype=torch.long, device=device)

    src = pad([[SOS] + vocab.encode(k) + [EOS] for k, _ in pairs])
    tgt_in = pad([[SOS] + vocab.encode(s) for _, s in pairs])
    tgt_out = pad([vocab.encode(s) + [EOS] for _, s in pairs])
    return src, tgt_in, tgt_out


# ---------------------------------------------------------------------------
# 位置符号化器
# ---------------------------------------------------------------------------
class SinusoidalPE(nn.Module):
    """正弦波 PE (Vaswani+ 2017)。埋め込みに加算する絶対位置符号化。
    PE(p, 2i)   = sin(p / 10000^{2i/d})
    PE(p, 2i+1) = cos(p / 10000^{2i/d})
    系列長に上限を設けず，その都度計算する。"""

    def __init__(self, model_dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = base ** (-torch.arange(0, model_dim, 2).float() / model_dim)
        self.register_buffer('inv_freq', inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, L, D)
        L = x.size(1)
        pos = torch.arange(L, device=x.device, dtype=self.inv_freq.dtype)
        ang = pos[:, None] * self.inv_freq[None, :]          # (L, D/2)
        pe = torch.zeros(L, x.size(2), device=x.device, dtype=x.dtype)
        pe[:, 0::2] = torch.sin(ang)
        pe[:, 1::2] = torch.cos(ang)
        return x + pe.unsqueeze(0)


class RotaryPE(nn.Module):
    """回転位置埋め込み RoPE (Su+ 2021)。
    各ヘッドの次元を 2 つずつ組 (2i, 2i+1) にし，位置 p で角度 p*θ_i だけ回転させる。
        θ_i = base^{-2i/d_k}
    q_m と k_n の内積は相対位置 (n - m) のみに依存する。
    複素数演算を使わず cos/sin で実装する (mps でも動作させるため)。"""

    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, 'RoPE にはヘッドの次元数が偶数である必要がある'
        inv_freq = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        self.register_buffer('inv_freq', inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, H, L, d_k)
        L = x.size(-2)
        pos = torch.arange(L, device=x.device, dtype=self.inv_freq.dtype)
        ang = pos[:, None] * self.inv_freq[None, :]          # (L, d_k/2)
        cos, sin = torch.cos(ang).to(x.dtype), torch.sin(ang).to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.empty_like(x)
        out[..., 0::2] = x1 * cos - x2 * sin
        out[..., 1::2] = x1 * sin + x2 * cos
        return out


# ---------------------------------------------------------------------------
# Transformer 部品
# ---------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    """マルチヘッド注意。rope を渡すと Q, K に RoPE を適用する (V には適用しない)"""

    def __init__(self, model_dim: int, num_heads: int, rope: RotaryPE | None = None):
        super().__init__()
        assert model_dim % num_heads == 0, 'model_dim は num_heads で割り切れる必要がある'
        self.num_heads, self.d_k = num_heads, model_dim // num_heads
        self.W_q = nn.Linear(model_dim, model_dim)
        self.W_k = nn.Linear(model_dim, model_dim)
        self.W_v = nn.Linear(model_dim, model_dim)
        self.W_o = nn.Linear(model_dim, model_dim)
        self.rope = rope
        self.last_attn = None  # 可視化用に直近の注意重みを保持

    def _split(self, x):  # (B, L, D) -> (B, H, L, d_k)
        B, L, _ = x.shape
        return x.view(B, L, self.num_heads, self.d_k).transpose(1, 2)

    def forward(self, q_in, k_in, v_in, mask=None):
        Q, K, V = self._split(self.W_q(q_in)), self._split(self.W_k(k_in)), self._split(self.W_v(v_in))
        if self.rope is not None:
            Q, K = self.rope(Q), self.rope(K)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        self.last_attn = attn.detach()
        out = (attn @ V).transpose(1, 2).contiguous().view(q_in.size(0), q_in.size(1), -1)
        return self.W_o(out)


class FeedForward(nn.Module):
    """位置ごとのフィードフォワード (各位置に同じ 2 層ネットを独立に適用する。位置情報は扱わない)"""

    def __init__(self, model_dim: int, ff_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(model_dim, ff_dim), nn.ReLU(), nn.Linear(ff_dim, model_dim))

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, model_dim, num_heads, ff_dim, dropout, rope=None):
        super().__init__()
        self.self_attn = MultiHeadAttention(model_dim, num_heads, rope=rope)
        self.ff = FeedForward(model_dim, ff_dim)
        self.norm1, self.norm2 = nn.LayerNorm(model_dim), nn.LayerNorm(model_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, mask)))
        return self.norm2(x + self.dropout(self.ff(x)))


class DecoderLayer(nn.Module):
    def __init__(self, model_dim, num_heads, ff_dim, dropout, rope=None):
        super().__init__()
        self.self_attn = MultiHeadAttention(model_dim, num_heads, rope=rope)  # RoPE はここだけ
        self.cross_attn = MultiHeadAttention(model_dim, num_heads, rope=None)
        self.ff = FeedForward(model_dim, ff_dim)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(model_dim) for _ in range(3))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, src_mask, tgt_mask):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, tgt_mask)))
        x = self.norm2(x + self.dropout(self.cross_attn(x, enc_out, enc_out, src_mask)))
        return self.norm3(x + self.dropout(self.ff(x)))


class Transformer(nn.Module):
    """エンコーダ・デコーダ型 Transformer。
    enc_pe, dec_pe : 'none' | 'sinusoidal' | 'rope' (エンコーダ/デコーダ別に指定)"""

    def __init__(self, src_vocab_size: int, tgt_vocab_size: int,
                 model_dim: int = 32, num_heads: int = 4, num_layers: int = 1,
                 ff_dim: int = 32, dropout: float = 0.0,
                 enc_pe: str = 'sinusoidal', dec_pe: str = 'sinusoidal', rope_base: float = 10000.0):
        super().__init__()
        assert enc_pe in PE_TYPES and dec_pe in PE_TYPES, f'PE は {PE_TYPES} から選ぶ'
        self.enc_pe, self.dec_pe = enc_pe, dec_pe
        head_dim = model_dim // num_heads

        self.src_emb = nn.Embedding(src_vocab_size, model_dim)
        self.tgt_emb = nn.Embedding(tgt_vocab_size, model_dim)
        self.enc_sin = SinusoidalPE(model_dim) if enc_pe == 'sinusoidal' else None
        self.dec_sin = SinusoidalPE(model_dim) if dec_pe == 'sinusoidal' else None
        enc_rope = RotaryPE(head_dim, rope_base) if enc_pe == 'rope' else None
        dec_rope = RotaryPE(head_dim, rope_base) if dec_pe == 'rope' else None

        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(model_dim, num_heads, ff_dim, dropout, enc_rope) for _ in range(num_layers)])
        self.decoder_layers = nn.ModuleList(
            [DecoderLayer(model_dim, num_heads, ff_dim, dropout, dec_rope) for _ in range(num_layers)])
        self.fc = nn.Linear(model_dim, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)

    # マスク: True = 注意してよい
    @staticmethod
    def src_mask(src):  # (B, 1, 1, Ls)
        return (src != PAD)[:, None, None, :]

    @staticmethod
    def tgt_mask(tgt):  # (B, 1, Lt, Lt) 因果マスク (未来を見ない) かつパディング除外
        Lt = tgt.size(1)
        causal = torch.tril(torch.ones(Lt, Lt, dtype=torch.bool, device=tgt.device))
        return causal[None, None] & (tgt != PAD)[:, None, None, :]

    def encode(self, src):
        x = self.src_emb(src)
        if self.enc_sin is not None:
            x = self.enc_sin(x)
        x = self.dropout(x)
        m = self.src_mask(src)
        for layer in self.encoder_layers:
            x = layer(x, m)
        return x, m

    def decode(self, tgt_in, enc_out, src_mask):
        y = self.tgt_emb(tgt_in)
        if self.dec_sin is not None:
            y = self.dec_sin(y)
        y = self.dropout(y)
        tm = self.tgt_mask(tgt_in)
        for layer in self.decoder_layers:
            y = layer(y, enc_out, src_mask, tm)
        return self.fc(y)

    def forward(self, src, tgt_in):
        enc_out, sm = self.encode(src)
        return self.decode(tgt_in, enc_out, sm)


# ---------------------------------------------------------------------------
# 生成・評価
# ---------------------------------------------------------------------------
@torch.no_grad()
def greedy_decode(model: Transformer, src: torch.Tensor, max_len: int = 24) -> torch.Tensor:
    """上の句だけを与えて下の句を 1 文字ずつ生成する (貪欲復号)。戻り値: (B, ≤max_len) の ID 列"""
    model.eval()
    enc_out, sm = model.encode(src)
    ys = torch.full((src.size(0), 1), SOS, dtype=torch.long, device=src.device)
    done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
    for _ in range(max_len):
        nxt = model.decode(ys, enc_out, sm)[:, -1].argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        ys = torch.cat([ys, nxt[:, None]], dim=1)
        done |= nxt == EOS
        if done.all():
            break
    return ys[:, 1:]


def char_accuracy(pred: str, gold: str) -> float:
    """位置ごとの文字一致率 (長さが違う場合は長い方で割る)"""
    n = max(len(pred), len(gold), 1)
    return sum(a == b for a, b in zip(pred, gold)) / n


@torch.no_grad()
def evaluate(model, src, pairs, vocab, max_len: int = 24) -> dict:
    """完全一致率 (下の句全体が正しい割合) と文字一致率を返す"""
    preds = [vocab.decode(r) for r in greedy_decode(model, src, max_len).cpu()]
    golds = [s for _, s in pairs]
    return {
        'exact': float(np.mean([p == g for p, g in zip(preds, golds)])),
        'char': float(np.mean([char_accuracy(p, g) for p, g in zip(preds, golds)])),
        'preds': preds,
    }


def shuffle_src(src: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """上の句の文字順を系列ごとにランダムに並べ替える (<SOS>, <EOS>, <PAD> の位置は固定)"""
    out = src.clone()
    for b in range(src.size(0)):
        n = int((src[b] != PAD).sum()) - 2                # 上の句の文字数
        perm = torch.randperm(n, generator=generator) + 1  # 位置 1..n を並べ替え
        out[b, 1:n + 1] = src[b, perm.to(src.device)]
    return out


# ---------------------------------------------------------------------------
# 学習
# ---------------------------------------------------------------------------
@dataclass
class Config:
    model_dim: int = 32
    num_heads: int = 4
    num_layers: int = 1
    ff_dim: int = 32
    dropout: float = 0.0
    lr: float = 1e-3
    lr_schedule: str = 'cosine'   # 'cosine' (学習率を徐々に下げる) | 'constant' (旧版と同じ固定)
    lr_min_ratio: float = 0.05    # cosine の最終学習率 = lr * lr_min_ratio
    batch_size: int = 10
    epochs: int = 300
    eval_every: int = 10
    rope_base: float = 10000.0
    seed: int = 42
    extra: dict = field(default_factory=dict)


def build_model(cfg: Config, vocab_size: int, enc_pe: str, dec_pe: str, device) -> Transformer:
    return Transformer(vocab_size, vocab_size, cfg.model_dim, cfg.num_heads, cfg.num_layers,
                       cfg.ff_dim, cfg.dropout, enc_pe=enc_pe, dec_pe=dec_pe,
                       rope_base=cfg.rope_base).to(device)


def train(cfg: Config, pairs, vocab, enc_pe: str, dec_pe: str, device=None, verbose: bool = True):
    """1 条件を学習し，(model, history) を返す。
    history: {'epoch', 'loss', 'exact', 'char'} の各リスト (eval_every エポックごとに評価)"""
    device = device or get_device()
    init_seed(cfg.seed)
    model = build_model(cfg, len(vocab), enc_pe, dec_pe, device)
    src, tgt_in, tgt_out = make_tensors(pairs, vocab, device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=(0.9, 0.98), eps=1e-9)
    # 固定学習率のままだと，損失がほぼ 0 になった後に急な跳ね上がりが起き，
    # 最終エポックの正解率が偶然に左右される。cosine で学習率を下げて終盤を安定させる
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * cfg.lr_min_ratio)
             if cfg.lr_schedule == 'cosine' else None)
    crit = nn.CrossEntropyLoss(ignore_index=PAD)
    hist = {'epoch': [], 'loss': [], 'exact': [], 'char': []}
    N = len(pairs)
    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(N)
        tot = 0.0
        for i in range(0, N, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size].to(device)
            logits = model(src[idx], tgt_in[idx])
            loss = crit(logits.reshape(-1, logits.size(-1)), tgt_out[idx].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if sched is not None:
            sched.step()
        if ep % cfg.eval_every == 0 or ep == cfg.epochs:
            r = evaluate(model, src, pairs, vocab)
            hist['epoch'].append(ep)
            hist['loss'].append(tot / N)
            hist['exact'].append(r['exact'])
            hist['char'].append(r['char'])
            if verbose:
                print(f'  [{enc_pe:>10s}/{dec_pe:<10s} seed={cfg.seed}] ep {ep:4d}  '
                      f'loss {tot / N:.4f}  完全一致 {r["exact"]:.2f}  文字一致 {r["char"]:.3f}')
    return model, hist


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
