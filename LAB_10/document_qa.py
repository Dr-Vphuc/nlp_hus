"""LAB 10 - Document QA: mini extractive QA system.

    User question -> Context/document (da cho truoc, KHONG retrieval) -> QA model -> Answer span

Cach dung:
    python document_qa.py --demo                                   # chay bo cau hoi mau trong docs/
    python document_qa.py --doc docs/hanoi.txt -q "When was Hanoi founded?"
    python document_qa.py --doc docs/hanoi.txt                     # interactive (go cau hoi, Enter de thoat)

Model: DistilBERT fine-tune tren SQuAD v1.1 (checkpoints/qa_distilbert_384, sinh ra boi qa_finetuning.ipynb).
Luu y: model SQuAD 1.1 KHONG co co che 'no answer'. Ta chi co the canh bao 'confidence thap'
bang xac suat softmax cua span (khong phai la mot bo phat hien no-answer duoc huan luyen).
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

import qa_model as qm

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "checkpoints", "qa_distilbert_384")

# (file trong docs/, [cau hoi]) cho --demo; cau cuoi cua moi doc co chu dich khong co dap an trong tai lieu
DEMO = [
    ("docs/hanoi.txt", [
        "When was Hanoi renamed?",
        "Which river flows through Hanoi?",
        "How many people live in Hanoi?",
        "Where is the Temple of Literature?",
        "What is the capital of Japan?",            # khong co trong doc
    ]),
    ("docs/transformer.txt", [
        "Who introduced the Transformer architecture?",
        "In what year was the Transformer introduced?",
        "What does self-attention compute?",
        "Which model is trained with masked language modeling?",
        "Who won the 2022 World Cup?",              # khong co trong doc
    ]),
    ("docs/faq_refund.txt", [
        "How many days do I have to request a refund?",
        "Who pays the return shipping cost?",
        "How long does a refund take to appear?",
        "Can I return a digital product?",
    ]),
]


class DocumentQA:
    def __init__(self, ckpt=CKPT, max_length=384, stride=128, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(ckpt)
        self.model = AutoModelForQuestionAnswering.from_pretrained(ckpt).to(self.device).eval()
        self.max_length, self.stride = max_length, stride

    @torch.no_grad()
    def answer(self, question, context, max_answer_len=30, top_k=1):
        """Tra ve list top_k dict(text, score, prob, char_start, char_end).
        prob = softmax(start)[s] * softmax(end)[e] trong window chua span (xap xi do tin cay)."""
        ex = [{"id": "q", "question": question, "context": context, "answers": {"text": [""], "answer_start": [0]}}]
        feats = qm.prepare_eval_features(ex, self.tok, self.max_length, self.stride)
        S, E = qm.predict_logits(self.model, feats, self.device, pad_id=self.tok.pad_token_id)
        cands = []
        for fi, f in enumerate(feats):
            sl, el, offs = S[fi], E[fi], f["offset_mapping"]
            ps = np.exp(sl - sl.max()); ps /= ps.sum()
            pe = np.exp(el - el.max()); pe /= pe.sum()
            for s in np.argsort(sl)[-20:]:
                for e in np.argsort(el)[-20:]:
                    if offs[s] is None or offs[e] is None or e < s or e - s + 1 > max_answer_len:
                        continue
                    cands.append({"score": float(sl[s] + el[e]), "prob": float(ps[s] * pe[e]),
                                  "char_start": offs[s][0], "char_end": offs[e][1],
                                  "text": context[offs[s][0]:offs[e][1]]})
        cands.sort(key=lambda c: -c["score"])
        seen, out = set(), []
        for c in cands:
            if c["text"] not in seen:
                seen.add(c["text"]); out.append(c)
            if len(out) == top_k:
                break
        return out


def show(qa, doc_name, context, question, low_conf=0.30):
    best = qa.answer(question, context, top_k=3)
    top = best[0]
    flag = "" if top["prob"] >= low_conf else "   [CANH BAO: confidence thap - co the khong co dap an trong tai lieu]"
    print(f"\n[{doc_name}] Q: {question}")
    print(f"   A: {top['text']!r}  (p={top['prob']:.3f}, chars {top['char_start']}-{top['char_end']}){flag}")
    ctx = context[max(0, top["char_start"] - 40): top["char_end"] + 40].replace("\n", " ")
    print(f"   ...{ctx}...")
    if len(best) > 1:
        print("   top-3:", "; ".join(f"{b['text']!r}({b['prob']:.2f})" for b in best))
    return top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", help="duong dan file .txt (context)")
    ap.add_argument("-q", "--question")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--ckpt", default=CKPT)
    a = ap.parse_args()
    if not os.path.isdir(a.ckpt):
        sys.exit(f"Khong tim thay checkpoint {a.ckpt}. Chay qa_finetuning.ipynb truoc de train va luu model.")
    qa = DocumentQA(a.ckpt)
    if a.demo:
        for path, qs in DEMO:
            ctx = open(os.path.join(HERE, path), encoding="utf-8").read()
            for q in qs:
                show(qa, os.path.basename(path), ctx, q)
        return
    if not a.doc:
        sys.exit("Can --doc <file> hoac --demo")
    ctx = open(a.doc, encoding="utf-8").read()
    if a.question:
        show(qa, os.path.basename(a.doc), ctx, a.question)
    else:
        while True:
            q = input("\nQuestion (Enter de thoat): ").strip()
            if not q:
                break
            show(qa, os.path.basename(a.doc), ctx, q)


if __name__ == "__main__":
    main()
