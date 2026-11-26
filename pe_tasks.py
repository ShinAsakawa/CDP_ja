"""pe_tasks.py
長さの外挿 (訓練より長い入力への汎化) で位置符号化器 (PE) を比較するための課題

    足し算 : 2 桁以下で学習し，3 桁・4 桁の足し算でテストする
    逆唱   : 3〜5 文字のひらがな列で学習し，6 文字以上の逆唱でテストする

モデル本体と学習の部品は pe_transformer.py を使う。
"""

from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn as nn

import pe_transformer as pt

HIRAGANA = list('あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん')


# ---------------------------------------------------------------------------
# データ生成
# ---------------------------------------------------------------------------
def _rand_num(n_digits: int, rng: random.Random) -> int:
    """ちょうど n_digits 桁の整数 (1 桁なら 0〜9)"""
    if n_digits == 1:
        return rng.randint(0, 9)
    return rng.randint(10 ** (n_digits - 1), 10 ** n_digits - 1)


def addition_pairs(digits, n: int | None = None, reverse: bool = False, seed: int = 0):
    """足し算の (問題, 答え) の組を作る。
    digits : 被加数・加数の桁数の候補 (例: [1, 2])。2 つの数の桁数は独立に選ぶが，
             少なくとも一方は max(digits) 桁にする (長さの区分を明確にするため)
    n      : 例数。None なら 2 桁以下の全組 (0〜99 同士の 10,000 通り) を列挙する
    reverse: True なら数字を下の桁から書く (例: 347+85 → '743+58' → '234')
    """
    rng = random.Random(seed)
    if n is None:
        assert max(digits) <= 2, '全列挙は 2 桁以下のみ'
        nums = range(10 ** max(digits))
        raw = [(a, b) for a in nums for b in nums]
    else:
        D = max(digits)
        raw = set()
        while len(raw) < n:
            da, db = rng.choice(digits), rng.choice(digits)
            if max(da, db) != D:
                da = D
            raw.add((_rand_num(da, rng), _rand_num(db, rng)))
        raw = sorted(raw)
    f = (lambda s: s[::-1]) if reverse else (lambda s: s)
    return [(f(str(a)) + '+' + f(str(b)), f(str(a + b))) for a, b in raw]


def reversal_pairs(lengths, n: int, seed: int = 0, chars=HIRAGANA):
    """ランダムなひらがな列とその逆順の組 (重複なし)"""
    rng = random.Random(seed)
    out = set()
    while len(out) < n:
        L = rng.choice(list(lengths))
        s = ''.join(rng.choice(chars) for _ in range(L))
        out.add(s)
    return [(s, s[::-1]) for s in sorted(out)]


def pairs_from_words(words) -> list[tuple[str, str]]:
    """語のリストから逆唱の (入力, 逆順) の組を作る。
    実在語と非語 (非単語) を比べるときは，それぞれのリストをこの関数に渡す。"""
    return [(w, w[::-1]) for w in dict.fromkeys(words)]


def make_vocab(chars) -> pt.Vocab:
    """文字集合から語彙を作る (テストに出る文字を必ず含めるため，データではなく文字集合から作る)"""
    return pt.Vocab([(''.join(sorted(set(chars))), '')])


# ---------------------------------------------------------------------------
# 評価
# ---------------------------------------------------------------------------
@torch.no_grad()
def accuracy(model, pairs, vocab, device, batch: int = 500) -> dict:
    """貪欲復号による完全一致率と文字一致率"""
    preds = []
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        src, _, _ = pt.make_tensors(chunk, vocab, device)
        max_len = max(len(t) for _, t in chunk) + 4
        preds += [vocab.decode(r) for r in pt.greedy_decode(model, src, max_len).cpu()]
    golds = [t for _, t in pairs]
    return {'exact': float(np.mean([p == g for p, g in zip(preds, golds)])),
            'char': float(np.mean([pt.char_accuracy(p, g) for p, g in zip(preds, golds)])),
            'preds': preds}


@torch.no_grad()
def oracle_length_decode(model, pairs, vocab, device) -> list[str]:
    """長さ指定復号: 正解の長さに達するまで <EOS> を出させず，正解の長さで打ち切る。
    「どこで止まるか」の誤りを取り除き，「どの文字を出すか」だけを評価するために使う。
    pairs の答えはすべて同じ長さであること。"""
    L = len(pairs[0][1])
    assert all(len(t) == L for _, t in pairs), '答えの長さを揃えること'
    model.eval()
    src, _, _ = pt.make_tensors(pairs, vocab, device)
    enc, sm = model.encode(src)
    ys = torch.full((len(pairs), 1), pt.SOS, dtype=torch.long, device=device)
    for _ in range(L):
        lg = model.decode(ys, enc, sm)[:, -1]
        lg[:, pt.EOS] = -1e9
        lg[:, pt.PAD] = -1e9
        lg[:, pt.SOS] = -1e9
        ys = torch.cat([ys, lg.argmax(-1, keepdim=True)], dim=1)
    return [vocab.decode(r) for r in ys[:, 1:].cpu()]


def reversal_error_types(pairs, preds, train_max: int) -> dict:
    """逆唱の誤りを分類して割合を返す。
    正解            : 完全に正しい
    先頭だけ逆順    : 入力の先頭 train_max 文字を逆にしたもの (例: あきむさくつ → くさむきあ)。
                      学習で見た位置番号の範囲内で処理したような誤り
    末尾から開始    : 1 文字目 (= 入力の最後の文字) は正しいが，全体は誤り
    その他          : 上記以外"""
    c = {'正解': 0, '先頭だけ逆順': 0, '末尾から開始': 0, 'その他': 0}
    for (s, t), p in zip(pairs, preds):
        if p == t:
            c['正解'] += 1
        elif p == s[:train_max][::-1]:
            c['先頭だけ逆順'] += 1
        elif p[:1] == t[:1]:
            c['末尾から開始'] += 1
        else:
            c['その他'] += 1
    n = max(len(pairs), 1)
    return {k: v / n for k, v in c.items()}


def bag_upper_bound(pairs) -> float:
    """文字の順序を見ないモデル (エンコーダに PE なし) の正解率の理論上限。
    入力の文字の多重集合が同じ問題は区別できないので，各グループで最も多い答えを出すのが最善"""
    groups = {}
    for q, a in pairs:
        groups.setdefault(tuple(sorted(q)), []).append(a)
    best = sum(max(v.count(x) for x in set(v)) for v in groups.values())
    return best / len(pairs)


def digit_accuracy_from_right(pairs, preds, max_pos: int = 4) -> dict:
    """答えを下の桁 (右端) から揃えたときの，桁ごとの正解率。{0: 一の位, 1: 十の位, ...}"""
    out = {}
    for k in range(max_pos):
        ok = [len(p) > k and p[-1 - k] == a[-1 - k] for (_, a), p in zip(pairs, preds) if len(a) > k]
        if ok:
            out[k] = float(np.mean(ok))
    return out


# ---------------------------------------------------------------------------
# 学習
# ---------------------------------------------------------------------------
def train_task(cfg: pt.Config, train_pairs, vocab, enc_pe: str, dec_pe: str,
               eval_sets: dict | None = None, device=None, verbose: bool = False):
    """汎用の学習ループ。
    eval_sets: {'名前': pairs} を eval_every エポックごとに評価する (完全一致率)
    戻り値: (model, history)。history = {'epoch', 'loss', '<名前>': [...]...}, 'time' (秒)"""
    device = device or pt.get_device()
    pt.init_seed(cfg.seed)
    model = pt.build_model(cfg, len(vocab), enc_pe, dec_pe, device)
    src, tgt_in, tgt_out = pt.make_tensors(train_pairs, vocab, device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=(0.9, 0.98), eps=1e-9)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * cfg.lr_min_ratio)
             if cfg.lr_schedule == 'cosine' else None)
    crit = nn.CrossEntropyLoss(ignore_index=pt.PAD)
    eval_sets = eval_sets or {}
    hist = {'epoch': [], 'loss': [], **{k: [] for k in eval_sets}}
    N, t0 = len(train_pairs), time.time()
    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(N, device=device)
        tot = 0.0
        for i in range(0, N, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            logits = model(src[idx], tgt_in[idx])
            loss = crit(logits.reshape(-1, logits.size(-1)), tgt_out[idx].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if sched is not None:
            sched.step()
        if ep % cfg.eval_every == 0 or ep == cfg.epochs:
            hist['epoch'].append(ep)
            hist['loss'].append(tot / N)
            for k, ps in eval_sets.items():
                hist[k].append(accuracy(model, ps, vocab, device)['exact'])
            if verbose:
                accs = '  '.join(f'{k} {hist[k][-1]:.2f}' for k in eval_sets)
                print(f'  [{enc_pe}/{dec_pe} seed={cfg.seed}] ep {ep:3d} loss {tot / N:.4f}  {accs}')
    hist['time'] = time.time() - t0
    return model, hist
