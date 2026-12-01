"""Step 3b: LLM report labelling, prompt v2 (fixes from outputs/llm_labels/error_analysis_v1.md).

Changes vs v1:
  - precise definitions (meniscal degeneration is not a tear; patellar/trochlear cartilage damage is PF OA;
    "tricompartmental" => all three OA labels; impaction/subchondral/avulsion fractures; bone bruise in any language)
  - a severity grade per finding, and a synthetic few-shot example (no competition reports used as examples)
  - "not_mentioned" kept distinct from "absent" in the scores
  - length-aware batch size (v1 ran out of GPU memory on the longest reports)

Outputs (outputs/llm_labels_v2/):
  raw.jsonl        per study: {label: [state, severity]}, english summary, raw text (resumable)
  soft_labels.csv  v1-compatible mapping: present=1, uncertain=0.5, absent/not_mentioned=0
  graded.csv       a-priori graded score using state + severity (fixed mapping, NOT tuned on verified labels)
  summaries.csv    English summaries
  gold_eval.csv    v1 vs v2 (binary and graded) AUC on the 41 non-holdout verified studies (+ all 58)
"""
import argparse
import json
import re

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.common import LLM_DIR, OUT, SPLITS, get_logger, gold_mask, label_cols, read_train, text_col

log = get_logger("llm_v2")
OUT_DIR = OUT / "llm_labels_v2"

STATES = ["present", "uncertain", "absent", "not_mentioned"]
GRADES = ["none", "mild", "moderate", "severe", "unspecified"]
BINARY = {"present": 1.0, "uncertain": 0.5, "absent": 0.0, "not_mentioned": 0.0}
# fixed a-priori ranking score; NOT fitted to the verified labels (calibration is a separate step)
GRADED_PRESENT = {"severe": 1.0, "moderate": 0.9, "unspecified": 0.85, "mild": 0.7, "none": 0.85}
GRADED_OTHER = {"uncertain": 0.5, "not_mentioned": 0.15, "absent": 0.0}

DEFS = {
    "acl": "anterior cruciate ligament tear: partial or complete tear, rupture, or ACL graft tear. "
           "Mucoid degeneration / intrasubstance signal without fibre discontinuity is absent.",
    "mcl": "medial collateral ligament injury: sprain (any grade), partial or complete tear.",
    "medialmeniscus": "medial meniscus TEAR only: the report calls it a tear/rupture/lesion reaching the articular "
                      "surface (horizontal, radial, longitudinal, bucket-handle, complex, root tear, flap). "
                      "Intrasubstance/mucoid degeneration, grade 1-2 signal, or signal NOT reaching the surface "
                      "is absent. Read carefully which meniscus (medial = internal) is described.",
    "lateralmeniscus": "lateral meniscus TEAR only (same rules as medial; lateral = external). "
                       "Degeneration without tear is absent.",
    "medialoa": "osteoarthritis of the medial tibiofemoral compartment: chondropathy/cartilage loss or defects "
                "of the medial femoral condyle or medial tibial plateau, osteophytes, joint-space narrowing.",
    "lateraloa": "osteoarthritis of the lateral tibiofemoral compartment: chondropathy/cartilage loss or defects "
                 "of the lateral femoral condyle or lateral tibial plateau, osteophytes, joint-space narrowing.",
    "pfoa": "patellofemoral osteoarthritis: ANY cartilage damage of the patella or femoral trochlea "
            "(chondromalacia, chondropathy, fissure, ulcer, thinning, focal or full-thickness chondral/"
            "osteochondral defect), or patellofemoral osteophytes / narrowing.",
    "effusion": "joint effusion (more fluid than physiological in the knee joint / suprapatellar recess), "
                "including haemarthrosis. Grade its size.",
    "synovitis": "synovitis: synovial thickening, hypertrophy or proliferation, reactive synovitis.",
    "bakers": "Baker's (popliteal) cyst of any size.",
    "contusion": "bone contusion: bone bruise or traumatic bone-marrow oedema, in any language "
                 "(e.g. 'contusión ósea', 'Knochenmarködem', 'οστικός μώλωπας', 'kemik iliği ödemi', 'костен оток').",
    "fracture": "fracture of any knee bone: fracture line, impaction / depression fracture, subchondral or "
                "insufficiency fracture, osteochondral fracture, bony avulsion (e.g. Segond, tibial spine).",
}

SYSTEM = """You are an expert musculoskeletal radiologist. You read knee MRI reports in any language (English, \
Turkish, Spanish, Greek, Bulgarian/Russian, German, Dutch, Croatian/Bosnian, French, ...) and extract findings.

For EACH finding return [state, severity].
state:
- "present": the report states the finding exists.
- "absent": the report explicitly says it is not there, or that the structure is normal/intact/preserved.
- "uncertain": hedged ("possible", "suspected", "probable", "may represent", "cannot exclude", "R/O", "in favour of").
- "not_mentioned": the report does not address it.
severity: "none" (if absent/not_mentioned), "mild" (minimal, small, slight, trace, grade 1, incipient), \
"moderate" (moderate, grade 2), "severe" (large, massive, extensive, complete, full-thickness, grade 3-4), \
or "unspecified".

Rules:
- Negation: "no tear", "without effusion", "intact", "sin signos de rotura", "yırtık izlenmedi" => absent.
- "Tricompartmental OA" / "OA of all three compartments" => Medial OA, Lateral OA and PF OA all present.
- Degeneration of a meniscus is NOT a tear.
- Treat each finding independently and use the whole report (findings and conclusion).
Reply with ONLY a JSON object, no prose."""

EXAMPLE_REPORT = ("RM rodilla derecha. Menisco interno con degeneración intrasustancia del cuerno posterior sin signos "
                  "de rotura. Rotura horizontal del cuerno anterior del menisco externo. LCA y LCP íntegros. Esguince "
                  "grado I del LCM. Úlcera condral de espesor total en la tróclea femoral. Leve derrame articular. "
                  "Fractura por impactación del platillo tibial lateral con edema óseo. No quiste de Baker.")
EXAMPLE_ANSWER = {
    "ACL": ["absent", "none"], "MCL": ["present", "mild"], "Medial Meniscus": ["absent", "none"],
    "Lateral Meniscus": ["present", "unspecified"], "Medial OA": ["not_mentioned", "none"],
    "Lateral OA": ["not_mentioned", "none"], "PF OA": ["present", "severe"], "Effusion": ["present", "mild"],
    "Synovitis": ["not_mentioned", "none"], "Baker's": ["absent", "none"], "Contusion": ["present", "unspecified"],
    "Fracture": ["present", "unspecified"],
    "english_summary": "Horizontal tear of the anterior horn of the lateral meniscus; medial meniscus degeneration "
                       "without tear. Grade I MCL sprain. Full-thickness trochlear chondral ulcer. Mild effusion. "
                       "Impaction fracture of the lateral tibial plateau with bone oedema. Intact cruciates, no Baker's cyst.",
}


def norm(s):
    return re.sub(r"[^a-z]", "", s.lower())


def build_prompt(tok, report, labels):
    lines = "\n".join(f'- "{c}": {DEFS.get(norm(c), c)}' for c in labels)
    keys = ", ".join(f'"{c}": [state, severity]' for c in labels)
    ex = {c: EXAMPLE_ANSWER.get(c, ["not_mentioned", "none"]) for c in labels}
    ex["english_summary"] = EXAMPLE_ANSWER["english_summary"]
    user = (f"Findings:\n{lines}\n\nReturn JSON: {{{keys}, \"english_summary\": \"<2-5 sentence English summary of "
            f"the key positive and negative findings>\"}}\n\n"
            f"EXAMPLE REPORT:\n{EXAMPLE_REPORT}\nEXAMPLE ANSWER:\n{json.dumps(ex, ensure_ascii=False)}\n\n"
            f"REPORT:\n{report[:6000]}")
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
    out = {}
    for c in labels:
        v = obj.get(c, ["not_mentioned", "none"])
        if isinstance(v, str):
            v = [v, "unspecified"]
        st = {norm(s): s for s in STATES}.get(norm(str(v[0])) if v else "", "not_mentioned")
        gr = {norm(g): g for g in GRADES}.get(norm(str(v[1])) if len(v) > 1 else "", "unspecified")
        out[c] = [st, gr]
    return {"findings": out, "summary": str(obj.get("english_summary", ""))}


def run_llm(args, tr, labels, report_col):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = OUT_DIR / "raw.jsonl"
    done = set()
    if raw.exists():
        done = {r["StudyInstanceUID"] for r in map(json.loads, raw.open()) if r["ok"]}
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
                                               bnb_4bit_compute_dtype=torch.float16)).eval()

    rows = [(r[0], build_prompt(tok, str(r[1]), labels)) for r in todo[["StudyInstanceUID", report_col]].itertuples(index=False)]
    rows = [(sid, p, len(tok(p).input_ids)) for sid, p in rows]
    rows.sort(key=lambda r: r[2])
    i, n_batches = 0, 0
    with raw.open("a") as f:
        while i < len(rows):
            # token budget per batch keeps memory flat for long reports
            bs = max(1, min(args.batch, args.token_budget // (rows[i][2] + args.max_new)))
            batch = rows[i:i + bs]
            enc = tok([p for _, p, _ in batch], return_tensors="pt", padding=True).to("cuda:0")
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for (sid, _, _), t in zip(batch, texts):
                p = parse(t, labels)
                f.write(json.dumps({"StudyInstanceUID": sid, "ok": p is not None,
                                    **(p or {"findings": {}, "summary": ""}), "raw": t}, ensure_ascii=False) + "\n")
            f.flush()
            i += len(batch)
            n_batches += 1
            if n_batches % 25 == 0:
                log.info("%d/%d (batch size %d, prompt tokens %d)", i, len(rows), bs, batch[-1][2])


def _auc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


def postprocess(tr, labels):
    recs = {}
    for line in (OUT_DIR / "raw.jsonl").open():
        r = json.loads(line)
        recs[r["StudyInstanceUID"]] = r  # last write wins
    ids = list(recs)
    find = {sid: recs[sid]["findings"] for sid in ids}
    get = lambda sid, c: find[sid].get(c, ["not_mentioned", "none"])

    binary = pd.DataFrame([{"StudyInstanceUID": s, "llm_ok": recs[s]["ok"],
                            **{c: BINARY[get(s, c)[0]] for c in labels}} for s in ids])
    graded = pd.DataFrame([{"StudyInstanceUID": s, **{
        c: GRADED_PRESENT[get(s, c)[1]] if get(s, c)[0] == "present" else GRADED_OTHER[get(s, c)[0]]
        for c in labels}} for s in ids])
    states = pd.DataFrame([{"StudyInstanceUID": s, **{f"{c}__state": get(s, c)[0] for c in labels},
                            **{f"{c}__severity": get(s, c)[1] for c in labels}} for s in ids])
    binary.to_csv(OUT_DIR / "soft_labels.csv", index=False)
    graded.to_csv(OUT_DIR / "graded.csv", index=False)
    states.to_csv(OUT_DIR / "states.csv", index=False)
    pd.DataFrame([{"StudyInstanceUID": s, "summary": recs[s]["summary"]} for s in ids]).to_csv(
        OUT_DIR / "summaries.csv", index=False)
    log.info("parsed ok: %d/%d", binary.llm_ok.sum(), len(binary))

    v1 = pd.read_csv(LLM_DIR / "soft_labels.csv").set_index("StudyInstanceUID")
    hold = pd.read_csv(SPLITS).set_index("StudyInstanceUID").holdout
    g = tr[gold_mask(tr)].set_index("StudyInstanceUID")
    b, gr = binary.set_index("StudyInstanceUID"), graded.set_index("StudyInstanceUID")
    res = []
    for subset, idx in [("dev41", g.index[~hold[g.index].values]), ("all58", g.index)]:
        for c in labels:
            y = g.loc[idx, c].values
            res.append({"subset": subset, "label": c, "pos": int(y.sum()),
                        "v1": _auc(y, v1.loc[idx, c].values), "v2_binary": _auc(y, b.loc[idx, c].values),
                        "v2_graded": _auc(y, gr.loc[idx, c].values)})
    res = pd.DataFrame(res)
    macro = res.groupby("subset")[["v1", "v2_binary", "v2_graded"]].mean().reset_index()
    macro["label"], macro["pos"] = "MACRO", np.nan
    res = pd.concat([res, macro[res.columns]], ignore_index=True)
    res.to_csv(OUT_DIR / "gold_eval.csv", index=False)
    log.info("v1 vs v2 AUC on verified labels (use dev41 for decisions; all58 includes the holdout):\n%s",
             res.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--token_budget", type=int, default=12000, help="max (prompt+new) tokens per batch")
    ap.add_argument("--max_new", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only_post", action="store_true")
    args = ap.parse_args()

    tr = read_train()
    labels, report_col = label_cols(tr), text_col(tr)
    if not args.only_post:
        run_llm(args, tr, labels, report_col)
    if args.limit:  # smoke test: partial raw.jsonl only
        return
    postprocess(tr, labels)


if __name__ == "__main__":
    main()
