"""LAB 10 - Extractive QA (SQuAD): alignment, features, model, train, evaluate, baseline.

Moi ham quan trong (align_answer, EM/F1, post-processing, loss) duoc viet tay;
HuggingFace chi dung cho tokenizer / pretrained backbone (AutoModelForQuestionAnswering).
"""
import collections
import math
import re
import string
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

MODEL_NAME = "distilbert-base-uncased"


# ---------------------------------------------------------------- alignment ----
def align_answer(offsets, sequence_ids, answer_start, answer_end, cls_index=0):
    """character span -> token span cho MOT window.

    offsets      : list[(char_start, char_end)] cua tung token trong window (chi so la char trong CONTEXT)
    sequence_ids : list[None|0|1]; 1 = token cua context, None = special token, 0 = question
    answer_start : char index dau cua answer trong context
    answer_end   : char index SAU ky tu cuoi (exclusive)

    Tra ve (start_token, end_token, status), status thuoc:
      ok               : answer nam tron trong window, va canh token trung canh answer
      mid_token_start  : answer bat dau giua mot token (token chua answer_start bat dau truoc answer_start)
      mid_token_end    : answer ket thuc giua mot token
      outside_window   : answer khong nam tron trong window (bi truncation / nam o window khac)
                         -> (cls_index, cls_index) de loss van tinh duoc (quy uoc SQuAD)
    """
    ctx_tokens = [i for i, s in enumerate(sequence_ids) if s == 1]
    first, last = ctx_tokens[0], ctx_tokens[-1]
    win_char_start, win_char_end = offsets[first][0], offsets[last][1]
    if not (win_char_start <= answer_start and answer_end <= win_char_end):
        return cls_index, cls_index, "outside_window"

    start_token = end_token = None
    for token_idx in ctx_tokens:
        s, e = offsets[token_idx]
        if s <= answer_start < e:          # pseudo-code cua de bai
            start_token = token_idx
        if s < answer_end <= e:
            end_token = token_idx
    # fallback khi answer_start roi vao khoang trang giua 2 token (annotation co space thua)
    if start_token is None:
        start_token = next(i for i in ctx_tokens if offsets[i][1] > answer_start)
    if end_token is None:
        end_token = [i for i in ctx_tokens if offsets[i][0] < answer_end][-1]

    status = "ok"
    if offsets[start_token][0] < answer_start:
        status = "mid_token_start"
    elif offsets[end_token][1] > answer_end:
        status = "mid_token_end"
    return start_token, end_token, status


# ---------------------------------------------------------------- features -----
def prepare_train_features(examples, tokenizer, max_length=384, stride=128):
    """examples: list[dict(id, question, context, answers{text,answer_start})] -> list[feature dict].
    Moi feature = 1 window; mot example co the sinh nhieu feature (sliding window)."""
    questions = [e["question"].lstrip() for e in examples]
    contexts = [e["context"] for e in examples]
    enc = tokenizer(
        questions, contexts,
        truncation="only_second", max_length=max_length, stride=stride,
        return_overflowing_tokens=True, return_offsets_mapping=True,
    )
    feats, stats = [], collections.Counter()
    for i in range(len(enc["input_ids"])):
        ex_idx = enc["overflow_to_sample_mapping"][i]
        ans = examples[ex_idx]["answers"]
        a_start = ans["answer_start"][0]
        a_end = a_start + len(ans["text"][0])
        seq_ids = enc.sequence_ids(i)
        s_tok, e_tok, status = align_answer(enc["offset_mapping"][i], seq_ids, a_start, a_end)
        stats[status] += 1
        feats.append({
            "input_ids": enc["input_ids"][i],
            "attention_mask": enc["attention_mask"][i],
            "start_positions": s_tok, "end_positions": e_tok,
            "example_idx": ex_idx, "status": status,
        })
    return feats, stats


def prepare_eval_features(examples, tokenizer, max_length=384, stride=128):
    """Giong train nhung giu offset_mapping (None cho token khong thuoc context) de decode ve char span."""
    questions = [e["question"].lstrip() for e in examples]
    contexts = [e["context"] for e in examples]
    enc = tokenizer(
        questions, contexts,
        truncation="only_second", max_length=max_length, stride=stride,
        return_overflowing_tokens=True, return_offsets_mapping=True,
    )
    feats = []
    for i in range(len(enc["input_ids"])):
        seq_ids = enc.sequence_ids(i)
        offs = [o if seq_ids[k] == 1 else None for k, o in enumerate(enc["offset_mapping"][i])]
        feats.append({
            "input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i],
            "offset_mapping": offs, "example_idx": enc["overflow_to_sample_mapping"][i],
        })
    return feats


def make_collate(pad_id=0):
    def collate(batch):
        L = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            att[i, :n] = 1
        out = {"input_ids": ids, "attention_mask": att}
        if "start_positions" in batch[0]:
            out["start_positions"] = torch.tensor([b["start_positions"] for b in batch])
            out["end_positions"] = torch.tensor([b["end_positions"] for b in batch])
        return out
    return collate


# ---------------------------------------------------------------- loss ---------
def qa_loss(start_logits, end_logits, start_positions, end_positions):
    """L = (L_start + L_end) / 2, L_start = -log P_start(gold_start) (cross-entropy tren cac vi tri token)."""
    l_start = F.cross_entropy(start_logits, start_positions)
    l_end = F.cross_entropy(end_logits, end_positions)
    return (l_start + l_end) / 2, l_start, l_end


def build_model(model_name=MODEL_NAME):
    from transformers import AutoModelForQuestionAnswering
    return AutoModelForQuestionAnswering.from_pretrained(model_name)


@torch.no_grad()
def compute_val_loss(model, feats, device, batch_size=64, collate=None, fp16=True):
    model.eval()
    dl = DataLoader(feats, batch_size=batch_size, collate_fn=collate)
    tot, n = 0.0, 0
    for b in dl:
        b = {k: v.to(device) for k, v in b.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=(fp16 and device.type == "cuda")):
            out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
        loss, _, _ = qa_loss(out.start_logits.float(), out.end_logits.float(),
                             b["start_positions"], b["end_positions"])
        tot += loss.item() * len(b["input_ids"])
        n += len(b["input_ids"])
    model.train()
    return tot / n


def train_model(model, train_feats, val_feats, device, epochs=2, batch_size=32, lr=5e-5,
                warmup_ratio=0.1, weight_decay=0.01, seed=42, evals_per_epoch=2,
                fp16=True, log_every=25, pad_id=0, verbose=True):
    """Vong train thu cong (AdamW + linear warmup/decay + AMP). Tra ve history de ve learning curves."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator().manual_seed(seed)
    collate = make_collate(pad_id)
    lens = [len(f["input_ids"]) for f in train_feats]

    def grouped_batches():
        """length-grouped shuffling: tron ngau nhien, trong moi 'mega-batch' (50 batch) sap xep theo do dai
        de giam padding, roi tron thu tu batch. Chi anh huong toc do, khong anh huong cong thuc loss."""
        perm = torch.randperm(len(train_feats), generator=g).tolist()
        mega = batch_size * 50
        batches = []
        for i in range(0, len(perm), mega):
            chunk = sorted(perm[i:i + mega], key=lambda j: lens[j])
            batches += [chunk[k:k + batch_size] for k in range(0, len(chunk), batch_size)]
        order = torch.randperm(len(batches), generator=g).tolist()
        return [batches[o] for o in order]

    n_batches = math.ceil(len(train_feats) / batch_size)
    total_steps = epochs * n_batches
    warm = int(warmup_ratio * total_steps)
    no_decay = ["bias", "LayerNorm.weight"]
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total_steps - s) / max(1, total_steps - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=(fp16 and device.type == "cuda"))
    eval_steps = set(int(round(n_batches * (k + 1) / evals_per_epoch)) for k in range(evals_per_epoch))

    hist = {"step": [], "train_loss": [], "val_step": [], "val_loss": [], "val_epoch": [], "train_loss_epoch": []}
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    step, run, run_n = 0, 0.0, 0
    for ep in range(epochs):
        ep_loss, ep_n = 0.0, 0
        for i, idx in enumerate(grouped_batches(), 1):
            b = collate([train_feats[j] for j in idx])
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=(fp16 and device.type == "cuda")):
                out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
            loss, _, _ = qa_loss(out.start_logits.float(), out.end_logits.float(),
                                 b["start_positions"], b["end_positions"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run += loss.item(); run_n += 1
            ep_loss += loss.item(); ep_n += 1
            if step % log_every == 0:
                hist["step"].append(step); hist["train_loss"].append(run / run_n)
                run, run_n = 0.0, 0
            if i in eval_steps:
                vl = compute_val_loss(model, val_feats, device, collate=collate)
                hist["val_step"].append(step); hist["val_loss"].append(vl)
                hist["val_epoch"].append(ep + i / n_batches)
                if verbose:
                    print(f"  epoch {ep + i / n_batches:.2f} step {step}/{total_steps} "
                          f"train {hist['train_loss'][-1]:.4f} val {vl:.4f} ({time.time() - t0:.0f}s)", flush=True)
        hist["train_loss_epoch"].append(ep_loss / ep_n)
    if device.type == "cuda":
        torch.cuda.synchronize()
    hist["train_time_s"] = time.time() - t0
    hist["steps_total"] = total_steps
    return hist


# ---------------------------------------------------------------- inference ----
@torch.no_grad()
def predict_logits(model, feats, device, batch_size=64, pad_id=0, fp16=True):
    model.eval()
    collate = make_collate(pad_id)
    dl = DataLoader([{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]} for f in feats],
                    batch_size=batch_size, collate_fn=collate)
    S, E = [], []
    for b in dl:
        b = {k: v.to(device) for k, v in b.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=(fp16 and device.type == "cuda")):
            out = model(**b)
        sl, el = out.start_logits.float().cpu().numpy(), out.end_logits.float().cpu().numpy()
        for i in range(len(sl)):
            n = int(b["attention_mask"][i].sum())
            S.append(sl[i, :n]); E.append(el[i, :n])
    return S, E


def postprocess(examples, feats, start_logits, end_logits, n_best=20, max_answer_len=30):
    """Chon span tot nhat qua tat ca window cua moi example.
    score = start_logit + end_logit; chi xet token thuoc context, end >= start, do dai <= max_answer_len.
    Tra ve {example_id: dict(text, score, char_start, char_end, start_tok, end_tok, feature)}."""
    by_ex = collections.defaultdict(list)
    for fi, f in enumerate(feats):
        by_ex[f["example_idx"]].append(fi)
    preds = {}
    for ei, ex in enumerate(examples):
        best = None
        for fi in by_ex[ei]:
            sl, el, offs = start_logits[fi], end_logits[fi], feats[fi]["offset_mapping"]
            s_idx = np.argsort(sl)[-1: -n_best - 1: -1]
            e_idx = np.argsort(el)[-1: -n_best - 1: -1]
            for s in s_idx:
                for e in e_idx:
                    if s >= len(offs) or e >= len(offs) or offs[s] is None or offs[e] is None:
                        continue
                    if e < s or e - s + 1 > max_answer_len:
                        continue
                    score = float(sl[s] + el[e])
                    if best is None or score > best["score"]:
                        best = {"score": score, "char_start": offs[s][0], "char_end": offs[e][1],
                                "start_tok": int(s), "end_tok": int(e), "feature": fi}
        if best is None:
            best = {"score": -1e9, "char_start": 0, "char_end": 0, "start_tok": 0, "end_tok": 0, "feature": by_ex[ei][0]}
        best["text"] = ex["context"][best["char_start"]:best["char_end"]]
        preds[ex["id"]] = best
    return preds


def run_inference(model, examples, tokenizer, device, max_length=384, stride=128, batch_size=64,
                  n_best=20, max_answer_len=30):
    feats = prepare_eval_features(examples, tokenizer, max_length, stride)
    S, E = predict_logits(model, feats, device, batch_size, pad_id=tokenizer.pad_token_id)
    return postprocess(examples, feats, S, E, n_best, max_answer_len), feats


# ---------------------------------------------------------------- metrics ------
def normalize_answer(s):
    """Chuan hoa kieu SQuAD: lowercase, bo dau cau, bo mao tu a/an/the, gom khoang trang."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, gold):
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if len(p) == 0 or len(g) == 0:
        return float(p == g)
    common = collections.Counter(p) & collections.Counter(g)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    prec, rec = n_same / len(p), n_same / len(g)
    return 2 * prec * rec / (prec + rec)


def best_over_golds(metric, pred, golds):
    return max(metric(pred, g) for g in golds)


def evaluate_predictions(examples, preds):
    """EM / F1 (tinh trung binh * 100) voi nhieu gold answers: lay max."""
    rows = []
    for ex in examples:
        golds = ex["answers"]["text"]
        p = preds[ex["id"]]["text"] if isinstance(preds[ex["id"]], dict) else preds[ex["id"]]
        rows.append((ex["id"], best_over_golds(exact_match, p, golds), best_over_golds(f1_score, p, golds)))
    em = 100 * float(np.mean([r[1] for r in rows]))
    f1 = 100 * float(np.mean([r[2] for r in rows]))
    return em, f1, rows


# ---------------------------------------------------------------- baseline -----
STOP = set("""a an the of in on at to for from by with and or is are was were be been being do does did what which who whom
whose when where why how that this these those it its as into than then there their they he she his her not no
many much one year name type kind has have had can could would should will""".split())
TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-'.,][A-Za-z0-9]+)*")


def _stem(w):
    w = w.lower()
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def split_sentences(context):
    """Tach cau + (char_start, char_end) trong context."""
    spans, start = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", context):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(context)))
    return spans


class KeywordOverlapBaseline:
    """question -> keyword overlap -> best sentence -> candidate span (khong hoc gi, khong dung Transformer).

    1) cham diem moi cau bang tong IDF (tinh tren cac cau cua CHINH context) cua tu khoa question xuat hien trong cau
    2) trong cau tot nhat, bo cac tu co trong question / stopword, chon 'run' tu lien tiep phu hop loai cau hoi:
       when/year -> so/nam; how many/much -> so; who -> cum tu viet hoa; con lai -> run dai nhat, gan tu khoa nhat.
    """

    def predict(self, question, context):
        q_words = [_stem(w) for w in TOKEN_RE.findall(question) if w.lower() not in STOP]
        q_set = set(q_words)
        sents = split_sentences(context)
        sent_words = [set(_stem(w) for w in TOKEN_RE.findall(context[s:e])) for s, e in sents]
        df = collections.Counter(w for sw in sent_words for w in sw)
        idf = {w: math.log(1 + len(sents) / df[w]) if df[w] else 0.0 for w in q_set}
        scores = [sum(idf[w] for w in q_set if w in sw) for sw in sent_words]
        bi = int(np.argmax(scores))
        s0, e0 = sents[bi]
        toks = [(m.group(), s0 + m.start(), s0 + m.end()) for m in TOKEN_RE.finditer(context[s0:e0])]
        ql = question.lower()

        def is_cand(tok):
            return _stem(tok) not in q_set and tok.lower() not in STOP

        def kind(t):
            return {"num": bool(re.fullmatch(r"[\d][\d,.]*%?", t)),
                    "year": bool(re.fullmatch(r"1\d{3}|20\d{2}", t)),
                    "cap": t[0].isupper()}

        if re.search(r"\bwhen\b|\bwhat year\b|\bwhich year\b", ql):
            pred = lambda t: kind(t)["year"] or kind(t)["num"]
        elif re.search(r"\bhow (many|much|long|old|far|large|big)\b|\bpercent", ql):
            pred = lambda t: kind(t)["num"]
        elif re.search(r"\bwho\b|\bwhom\b|\bwhose\b|\bwhich (person|team|company)\b", ql):
            pred = lambda t: kind(t)["cap"]
        else:
            pred = lambda t: True
        runs, cur = [], []
        for i, (t, a, b) in enumerate(toks):
            if is_cand(t) and pred(t):
                cur.append(i)
            else:
                if cur:
                    runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        if not runs:                      # khong co run -> tra ve token dau tien khong phai tu khoa
            cand = [i for i, (t, a, b) in enumerate(toks) if is_cand(t)] or list(range(len(toks)))
            runs = [cand[:1]] if cand else [[0]]
        match_pos = [i for i, (t, a, b) in enumerate(toks) if _stem(t) in q_set]
        if match_pos:
            def dist(run):
                return min(abs(i - m) for i in run for m in match_pos)
            best = min(runs, key=lambda r: (dist(r), -len(r)))
        else:
            best = max(runs, key=len)
        best = best[:6]
        cs, ce = toks[best[0]][1], toks[best[-1]][2]
        return {"text": context[cs:ce], "char_start": cs, "char_end": ce, "sentence": (s0, e0)}

    def predict_all(self, examples):
        return {e["id"]: self.predict(e["question"], e["context"]) for e in examples}


# ---------------------------------------------------------------- analysis -----
def char_to_word_index(context, char_idx):
    """word index (whitespace split) chua ky tu char_idx - de phan biet char / word / token index."""
    return len(context[:char_idx].split())


def gold_char_span(ex):
    a = ex["answers"]["answer_start"][0]
    return a, a + len(ex["answers"]["text"][0])


def closest_gold(ex, pred_text):
    """Gold (trong cac gold cua SQuAD val) co F1 cao nhat voi prediction -> (text, char_start, char_end)."""
    best = max(range(len(ex["answers"]["text"])), key=lambda i: f1_score(pred_text, ex["answers"]["text"][i]))
    t, a = ex["answers"]["text"][best], ex["answers"]["answer_start"][best]
    return t, a, a + len(t)


def classify_boundary(ex, pred):
    """So sanh char span du doan voi gold gan nhat. Tra ve (start_ok, end_ok, type).
    type: exact_span | wrong_end | wrong_start | overlap_both_wrong | disjoint"""
    _, gs, ge = closest_gold(ex, pred["text"])
    ps, pe = pred["char_start"], pred["char_end"]
    start_ok, end_ok = ps == gs, pe == ge
    if start_ok and end_ok:
        t = "exact_span"
    elif start_ok:
        t = "wrong_end"
    elif end_ok:
        t = "wrong_start"
    elif pe <= gs or ps >= ge:
        t = "disjoint"
    else:
        t = "overlap_both_wrong"
    return start_ok, end_ok, t
