"""Colab script version of final/5_part2_finetune_colab.ipynb. In Colab: upload outcome_{train,val,test}.csv and this
file to /content, mount Drive (outputs are saved there so a disconnect loses nothing), then: %run part2_finetune_colab.py"""
# ---- settings ----
SMOKE = False                      # True = tiny CPU test (local check only)
MODEL_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
DATA_DIR = "/content"
RUNS = ["forward", "official", "test"]   # order matters: most informative first
SEEDS = [0, 1, 2]                  # the submitted model averages these three
MAX_LEN, HEADER_LEN, INCL_LEN = 512, 64, 224
EPOCHS, BATCH, LR, WD, WARMUP = 3, 16, 2e-5, 0.01, 0.1
EVALS_PER_EPOCH = 2

import os
if SMOKE:
    MODEL_NAME, DATA_DIR = "hf-internal-testing/tiny-random-bert", os.environ.get("SMOKE_DATA", "../cs-5785-final-2026-part-1")
    MAX_LEN, HEADER_LEN, INCL_LEN, EPOCHS, BATCH = 128, 32, 48, 1, 8

import os, re, ast, time, json
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import log_loss, roc_auc_score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = ("/content/drive/MyDrive/aml_finetune_out" if os.path.isdir("/content/drive/MyDrive") else "/content/finetune_out") if not SMOKE else "/tmp/finetune_out_smoke"
os.makedirs(OUT_DIR, exist_ok=True)
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")

frame = pd.concat([pd.read_csv(f"{DATA_DIR}/outcome_{s}.csv").assign(split=s) for s in ["train", "val", "test"]],
                  ignore_index=True)
if SMOKE:  # small slice that still has every split and both year ranges
    frame = pd.concat([frame[frame.split == s].head(n) for s, n in [("train", 300), ("val", 60), ("test", 40)]],
                      ignore_index=True)
y_all = frame["label"].values
year, split = frame["start_year"].values, frame["split"].values

def flat(v):
    if not isinstance(v, str) or not v.strip():
        return ""
    try:
        x = ast.literal_eval(v)
        return "; ".join(map(str, x)) if isinstance(x, (list, tuple)) else str(x)
    except (ValueError, SyntaxError):
        return v

EXCL = re.compile(r"exclusion criteria\s*:?", re.I)
INCL = re.compile(r"inclusion criteria\s*:?", re.I)
def sections(text):
    text = text if isinstance(text, str) else ""
    parts = EXCL.split(text, maxsplit=1)
    clean = lambda s: re.sub(r"\s+", " ", INCL.sub(" ", s)).strip()
    return clean(parts[0]), clean(parts[1]) if len(parts) > 1 else ""

header = [f"{d}. disease: {flat(a)}. drug: {flat(b)}." for d, a, b in
          zip(frame["phase_detail"], frame["diseases_cleaned"], frame["drugs"])]
incl, excl = zip(*(sections(t) for t in frame["criteria"]))

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
def ids(texts, n):
    return tok(list(texts), add_special_tokens=False, truncation=True, max_length=n)["input_ids"]
H, I, E = ids(header, HEADER_LEN), ids(incl, MAX_LEN), ids(excl, MAX_LEN)

def build(i):
    h, inc, exc = H[i], I[i], E[i]
    room = MAX_LEN - 3 - len(h)                      # [CLS] h inc [SEP] exc [SEP]
    n_inc = min(len(inc), max(INCL_LEN, room - len(exc)))
    n_exc = min(len(exc), room - n_inc)
    a = [tok.cls_token_id] + h + inc[:n_inc] + [tok.sep_token_id]
    return a + exc[:n_exc] + [tok.sep_token_id], len(a)
built = [build(i) for i in range(len(frame))]
lengths = np.array([len(b[0]) for b in built])
print("rows:", len(frame), "| tokens per input: median", int(np.median(lengths)), "max", lengths.max())
print("share of rows where criteria were cut:",
      round(np.mean([len(I[i]) + len(E[i]) + len(H[i]) + 3 > MAX_LEN for i in range(len(frame))]), 2))

def collate(rows):
    m = max(len(built[i][0]) for i in rows)
    inp = torch.full((len(rows), m), tok.pad_token_id); att = torch.zeros((len(rows), m), dtype=torch.long)
    typ = torch.zeros((len(rows), m), dtype=torch.long)
    for k, i in enumerate(rows):
        seq, first = built[i]
        inp[k, :len(seq)] = torch.tensor(seq); att[k, :len(seq)] = 1; typ[k, first:len(seq)] = 1
    return inp, att, typ

def run_splits():
    fwd_fit = np.flatnonzero((split == "train") & (year <= 2010))
    fwd_eval = np.flatnonzero(np.isin(split, ["train", "val"]) & (year >= 2011))
    return {"forward": (fwd_fit, fwd_eval),
            "official": (np.flatnonzero(split == "train"), np.flatnonzero(split == "val")),
            "test": (np.flatnonzero(np.isin(split, ["train", "val"])), np.flatnonzero(split == "test"))}

@torch.no_grad()
def predict_logits(model, rows):
    model.eval(); out = []
    for b in range(0, len(rows), BATCH * 2):
        inp, att, typ = (t.to(DEVICE) for t in collate(rows[b:b + BATCH * 2]))
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            out.append(model(input_ids=inp, attention_mask=att, token_type_ids=typ).logits.float().squeeze(-1).cpu())
    return torch.cat(out).numpy()

def fit_temperature(logits, y):
    z, t = torch.tensor(logits), torch.tensor(y, dtype=torch.float32)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)
    def closure():
        opt.zero_grad(); loss = torch.nn.functional.binary_cross_entropy_with_logits(z / log_t.exp(), t); loss.backward(); return loss
    opt.step(closure)
    return float(log_t.detach().exp())

def train_one(fit_rows, eval_rows, seed):
    assert not np.isnan(y_all[fit_rows]).any()
    torch.manual_seed(seed); np.random.seed(seed)
    tr, ho = next(GroupShuffleSplit(1, test_size=0.1, random_state=seed).split(fit_rows, groups=frame["trial_id"].values[fit_rows]))
    tr, ho = fit_rows[tr], fit_rows[ho]
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1, ignore_mismatched_sizes=True).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    steps = EPOCHS * int(np.ceil(len(tr) / BATCH))
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()
    eval_every = max(1, int(np.ceil(len(tr) / BATCH)) // EVALS_PER_EPOCH)
    best, best_state, history, step, t0 = np.inf, None, [], 0, time.time()
    rng = np.random.default_rng(seed)
    for epoch in range(EPOCHS):
        order = rng.permutation(tr)
        for b in range(0, len(order), BATCH):
            model.train()
            rows = order[b:b + BATCH]
            inp, att, typ = (t.to(DEVICE) for t in collate(rows))
            target = torch.tensor(y_all[rows], dtype=torch.float32, device=DEVICE)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                logit = model(input_ids=inp, attention_mask=att, token_type_ids=typ).logits.float().squeeze(-1)
            loss = loss_fn(logit, target)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
            step += 1
            if step % eval_every == 0 or step == steps:
                ho_logits = predict_logits(model, ho)
                ho_ll = log_loss(y_all[ho], 1 / (1 + np.exp(-ho_logits)), labels=[0, 1])
                history.append({"step": step, "epoch": epoch + b / len(order), "holdout_logloss": ho_ll})
                print(f"  step {step}/{steps}  holdout log loss {ho_ll:.4f}  ({time.time() - t0:.0f}s)", flush=True)
                if ho_ll < best:
                    best, best_state = ho_ll, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    temp = fit_temperature(predict_logits(model, ho), y_all[ho])
    logits = predict_logits(model, eval_rows)
    del model; torch.cuda.empty_cache()
    return logits, temp, best, history

splits = run_splits()
for run in RUNS:
    fit_rows, eval_rows = splits[run]
    for seed in SEEDS:
        path = os.path.join(OUT_DIR, f"{run}_seed{seed}.csv")
        if os.path.exists(path):
            print("skip (done):", path); continue
        print(f"=== {run} seed {seed}: fit {len(fit_rows)}, predict {len(eval_rows)}", flush=True)
        logits, temp, best, history = train_one(fit_rows, eval_rows, seed)
        out = pd.DataFrame({"ID": frame["ID"].values[eval_rows], "logit": logits,
                            "prob": 1 / (1 + np.exp(-logits / temp))})
        out.to_csv(path, index=False)
        json.dump({"temperature": temp, "best_holdout_logloss": best, "history": history,
                   "model": MODEL_NAME, "settings": dict(MAX_LEN=MAX_LEN, EPOCHS=EPOCHS, BATCH=BATCH, LR=LR)},
                  open(path.replace(".csv", ".json"), "w"), indent=1)
        if run != "test":
            yt = y_all[eval_rows]
            print(f"  -> {run}: log loss {log_loss(yt, out.prob, labels=[0, 1]):.4f}  "
                  f"AUC {roc_auc_score(yt, out.prob) if len(set(yt)) > 1 else float('nan'):.4f}  T={temp:.2f}", flush=True)
print("done; files in", OUT_DIR, os.listdir(OUT_DIR))
