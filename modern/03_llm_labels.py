"""Step 3: report -> 12 evidence states + English findings summary with a 4-bit open-weight LLM.

Outputs (outputs/llm_labels/):
  raw.jsonl         one line per study: states, english summary, raw text (resumable)
  soft_labels.csv   StudyInstanceUID + 12 soft labels (present=1, uncertain=0.5, absent/not_mentioned=0)
  summaries.csv     StudyInstanceUID + English summary (text side of image-report alignment)
  gold_eval.csv     per-label AUC / accuracy of the LLM labels on the verified studies
"""
import argparse
import json
import re

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.common import LLM_DIR, get_logger, gold_mask, label_cols, read_train, text_col

log = get_logger("llm")

STATES = {"present": 1.0, "uncertain": 0.5, "absent": 0.0, "not_mentioned": 0.0}

# Definitions keyed by normalised label name; matched against the actual train.csv columns.
DEFS = {
    "acl": "anterior cruciate ligament tear (partial or complete) or ACL graft tear",
    "mcl": "medial collateral ligament injury: sprain, partial or complete tear",
    "medialmeniscus": "medial meniscus tear (any type, incl. root tear, complex/degenerative tear, extrusion due to tear)",
    "lateralmeniscus": "lateral meniscus tear (any type, incl. root tear, complex/degenerative tear)",
    "medialoa": "osteoarthritis of the medial tibiofemoral compartment (cartilage loss/chondropathy, osteophytes, joint space narrowing)",
    "lateraloa": "osteoarthritis of the lateral tibiofemoral compartment (cartilage loss/chondropathy, osteophytes, joint space narrowing)",
    "pfoa": "patellofemoral osteoarthritis / chondromalacia patellae / patellofemoral cartilage loss",
    "effusion": "joint effusion (more than physiological fluid in the knee joint)",
    "synovitis": "synovitis or synovial thickening / proliferation",
    "bakers": "Baker's (popliteal) cyst",
    "contusion": "bone contusion / bone bruise / bone marrow oedema",
    "fracture": "fracture of any bone in the knee (incl. osteochondral, impaction, insufficiency/stress fracture)",
}

SYSTEM = """You are an expert musculoskeletal radiologist. You read knee MRI reports written in any language \
(English, Turkish, Spanish, Greek, Russian/Cyrillic, German, Dutch, Croatian/Bosnian, French, ...) and extract findings.
For each finding answer exactly one state:
- "present": the report states the finding exists (any grade/severity).
- "absent": the report explicitly says it is not there or the structure is normal/intact.
- "uncertain": hedged language (possible, suspected, cannot exclude, likely, equivocal).
- "not_mentioned": the report does not address it.
Apply negation carefully ("no tear", "without effusion", "intact" => absent). A finding described only as \
"previous/repaired" without current abnormality is absent.
Reply with ONLY a JSON object, no prose."""


def norm(s):
    return re.sub(r"[^a-z]", "", s.lower())


def build_prompt(tok, report, labels):
    lines = "\n".join(f'- "{c}": {DEFS.get(norm(c), c)}' for c in labels)
    keys = ", ".join(f'"{c}": "<state>"' for c in labels)
    user = (f"Findings to classify:\n{lines}\n\n"
            f"Return JSON: {{{keys}, \"english_summary\": \"<2-5 sentence English summary of the key "
            f"positive and negative findings>\"}}\n\nREPORT:\n{report[:6000]}")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def parse(text, labels):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    states = {}
    for c in labels:
        v = norm(str(obj.get(c, "not_mentioned")))
        v = {"present": "present", "absent": "absent", "uncertain": "uncertain"}.get(v, "not_mentioned")
        states[c] = v
    return {"states": states, "summary": str(obj.get("english_summary", ""))}


def run_llm(args, tr, labels, report_col):
    LLM_DIR.mkdir(parents=True, exist_ok=True)
    raw = LLM_DIR / "raw.jsonl"
    done = set()
    if raw.exists():
        done = {r["StudyInstanceUID"] for r in map(json.loads, raw.open()) if r["ok"]}  # retry failed parses
    todo = tr[~tr.StudyInstanceUID.isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    log.info("%d reports done, %d to label with %s", len(done), len(todo), args.model)
    if todo.empty:
        return

    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="cuda:0",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16))
    model.eval()

    rows = list(todo[["StudyInstanceUID", report_col]].itertuples(index=False))
    # sort by length so batches pad little
    rows.sort(key=lambda r: len(str(r[1])))
    with raw.open("a") as f:
        for b in range(0, len(rows), args.batch):
            batch = rows[b:b + args.batch]
            prompts = [build_prompt(tok, str(r[1]), labels) for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for (sid, _), t in zip(batch, texts):
                p = parse(t, labels)
                f.write(json.dumps({"StudyInstanceUID": sid, "ok": p is not None,
                                    **(p or {"states": {}, "summary": ""}), "raw": t}) + "\n")
            f.flush()
            if (b // args.batch) % 20 == 0:
                log.info("%d/%d", b + len(batch), len(rows))


def postprocess(tr, labels):
    recs = [json.loads(l) for l in (LLM_DIR / "raw.jsonl").open()]
    recs = {r["StudyInstanceUID"]: r for r in recs}  # last write wins
    soft = pd.DataFrame([{"StudyInstanceUID": sid, "llm_ok": r["ok"],
                          **{c: STATES.get(r["states"].get(c, "not_mentioned"), 0.0) for c in labels}}
                         for sid, r in recs.items()])
    soft.to_csv(LLM_DIR / "soft_labels.csv", index=False)
    pd.DataFrame([{"StudyInstanceUID": sid, "summary": r["summary"]} for sid, r in recs.items()]).to_csv(
        LLM_DIR / "summaries.csv", index=False)
    log.info("parsed ok: %d/%d", soft.llm_ok.sum(), len(soft))

    g = tr[gold_mask(tr)].merge(soft, on="StudyInstanceUID", suffixes=("", "_llm"))
    res = []
    for c in labels:
        y, p = g[c].values, g[f"{c}_llm"].values
        auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
        res.append({"label": c, "n": len(y), "prevalence": y.mean(), "auc": auc,
                    "acc@0.5": ((p >= 0.5) == y).mean()})
    res = pd.DataFrame(res)
    res.loc[len(res)] = {"label": "MACRO", "n": len(g), "prevalence": np.nan,
                         "auc": res.auc.mean(), "acc@0.5": res["acc@0.5"].mean()}
    res.to_csv(LLM_DIR / "gold_eval.csv", index=False)
    log.info("LLM labels vs verified labels:\n%s", res.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max_new", type=int, default=400)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    tr = read_train()
    labels, report_col = label_cols(tr), text_col(tr)
    log.info("labels=%s report_col=%s", labels, report_col)
    run_llm(args, tr, labels, report_col)
    postprocess(tr, labels)


if __name__ == "__main__":
    main()
