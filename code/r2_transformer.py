"""Round 2: fine-tuned small pretrained encoder (distilroberta-base) vs TF-IDF LR, settings in config_r2.json.

Random (R) and reporter-grouped (G) folds identical to p5. Per fold: a seeded training subsample and a seeded
evaluation subsample of the test fold, plus every reference-sample report (flagged / not-flagged strata) that
falls in the test fold. TF-IDF LR is trained on the identical subsample and scored on the identical rows.
Output: data/interim/r2_transformer.pkl (cache keyed by the SHA-256 of config_r2.json and config_r2_transformer.json); round2.py scores it.
Usage: r2_transformer.py [--force] [--smoke]
"""
import gc
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import CLASSES, CODE, INTERIM, load_config, sha256_file
from neardup import load_config_r2
from p4_baselines import population
from p5_models import _align, grouped_splits, random_splits, vectorize
from packets import PACKET_DIR

LABELS = CLASSES
OUT = os.path.join(INTERIM, "r2_transformer.pkl")
CKPT = os.path.join(INTERIM, "r2_transformer_folds")  # per-fold checkpoints so a crash loses one fold at most


def device():
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def encode(tok, texts, max_len):
    return tok(list(texts), truncation=True, max_length=max_len)


def batches(enc, idx, bs, tok):
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        feats = [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i]} for i in b]
        yield b, tok.pad(feats, return_tensors="pt")


def train_predict(t, texts_tr, y_tr, texts_ev, seed, dev):
    tok = AutoTokenizer.from_pretrained("distilroberta-base")
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained("distilroberta-base", num_labels=len(LABELS)).to(dev)
    etr = encode(tok, texts_tr, t["max_length"])
    eev = encode(tok, texts_ev, t["max_length"])
    trunc = float(np.mean([len(x) >= t["max_length"] for x in eev["input_ids"]]))
    yt = torch.tensor(y_tr, dtype=torch.long)
    nb = int(np.ceil(len(y_tr) / t["batch_size"])) * t["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sch = get_linear_schedule_with_warmup(opt, int(t["warmup_share"] * nb), nb)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(t["epochs"]):
        order = rng.permutation(len(y_tr))
        for b, x in batches(etr, order, t["batch_size"], tok):
            x = {k: v.to(dev) for k, v in x.items()}
            loss = model(**x, labels=yt[b].to(dev)).loss
            loss.backward()
            opt.step(); sch.step(); opt.zero_grad()
    model.eval()
    lens = np.array([len(x) for x in eev["input_ids"]])
    order = np.argsort(lens, kind="stable")
    probs = np.zeros((len(texts_ev), len(LABELS)))
    with torch.no_grad():
        for b, x in batches(eev, order, 128, tok):
            x = {k: v.to(dev) for k, v in x.items()}
            probs[b] = torch.softmax(model(**x).logits.float(), dim=-1).cpu().numpy()
    del model, opt, sch, x  # the optimizer and scheduler hold the parameters; free them before the next fold
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()
    return np.round(probs, 6), trunc


def lr_sub(cfg, tr_texts, y, ev_texts):
    xtr, xte = vectorize(cfg, tr_texts, ev_texts)
    m = cfg["models"]["lr"]
    lr = LogisticRegression(C=m["C"], solver="saga", max_iter=m["max_iter"], tol=m["tol"],
                            random_state=cfg["seed"]).fit(xtr, y)
    return np.round(_align(lr.predict_proba(xte), lr.classes_, LABELS), 6)


def design_key():
    """Cache key: config_r2.json plus its transformer amendment A1 (config_r2_transformer.json)."""
    return sha256_file(os.path.join(CODE, "config_r2.json")) + sha256_file(os.path.join(CODE, "config_r2_transformer.json"))


def main():
    force, smoke = "--force" in sys.argv, "--smoke" in sys.argv
    key = design_key()
    if not force and not smoke and os.path.exists(OUT) and pd.read_pickle(OUT)["key"] == key:
        print("cache valid, nothing to do")
        return
    cfg, cfg2 = load_config(), load_config_r2()
    t = dict(cfg2["transformer"])
    with open(os.path.join(CODE, "config_r2_transformer.json")) as f:
        a1 = json.load(f)
    t.update({k: v for k, v in a1.items() if not k.startswith("_")})
    if smoke:
        t.update({"train_subsample_per_fold": 256, "eval_subsample_per_fold": 64})
    seed = cfg2["seed"]
    rep, pop = population()
    li = {c: i for i, c in enumerate(LABELS)}
    y = np.array([li[c] for c in pop["first_class"]])
    texts = np.array(pop["narrative"].tolist(), dtype=object)
    ka = pd.read_csv(os.path.join(PACKET_DIR, "key_pass_a.csv"), dtype=str, keep_default_na=False)
    ref_rn = set(ka.loc[ka["stratum"].isin(["flagged", "not_flagged"]), "rn"])
    is_ref = pop["rn"].isin(ref_rn).values
    splits_all = [("R", random_splits(cfg, len(pop))), ("G", grouped_splits(cfg, pop["reporter"].values))]
    del rep, pop  # keep only texts, labels and folds in memory (8 GB machine shares memory with the GPU)
    gc.collect()
    dev = device()
    T = {"key": key, "settings": {**t, "device": dev.type, "torch": torch.__version__}}
    t0 = time.time()
    for si, (name, splits) in enumerate(splits_all):
        ev_idx, ev_fold, p_tf, p_lr, tr_keep, truncs = [], [], [], [], [], []
        for k, (tr, te) in enumerate(splits):
            if smoke and k > 0:
                break
            rng = np.random.default_rng(seed + 1000 * (si + 1) + k)
            tri = np.sort(rng.choice(tr, size=min(t["train_subsample_per_fold"], len(tr)), replace=False))
            evs = rng.choice(te, size=min(t["eval_subsample_per_fold"], len(te)), replace=False)
            evi = np.union1d(evs, te[is_ref[te]]) if not smoke else np.sort(evs)
            tf0 = time.time()
            ck = os.path.join(CKPT, f"{key[:16]}_{key[64:80]}_{name}_{k}.pkl")
            if not smoke and os.path.exists(ck):
                c = pd.read_pickle(ck)
                assert (c["evi"] == evi).all() and (c["tri"] == tri).all()
                p, tr_share, pl = c["p"], c["trunc"], c["pl"]
            else:
                p, tr_share = train_predict(t, texts[tri], y[tri], texts[evi], seed + k, dev)
                pl = lr_sub(cfg, texts[tri], np.array(LABELS)[y[tri]], texts[evi])
                if not smoke:
                    os.makedirs(CKPT, exist_ok=True)
                    pd.to_pickle({"evi": evi, "tri": tri, "p": p, "trunc": tr_share, "pl": pl}, ck)
            print(f"{name} fold {k}: train {len(tri)} eval {len(evi)} {time.time() - tf0:.0f}s", flush=True)
            ev_idx.append(evi); ev_fold.append(np.full(len(evi), k)); p_tf.append(p); p_lr.append(pl)
            tr_keep.append(tri); truncs.append(tr_share)
        T[name] = {"eval_idx": np.concatenate(ev_idx), "eval_fold": np.concatenate(ev_fold),
                   "p_tf": np.vstack(p_tf), "p_lr_sub": np.vstack(p_lr), "train_idx": tr_keep,
                   "eval_truncated_share": float(np.mean(truncs))}
    T["runtime_seconds"] = round(time.time() - t0)
    if smoke:
        pd.to_pickle(T, os.path.join(INTERIM, "r2_transformer_smoke.pkl"))
        print("smoke done", T["runtime_seconds"])
        return
    pd.to_pickle(T, OUT)
    print("done", T["runtime_seconds"])


if __name__ == "__main__":
    main()
