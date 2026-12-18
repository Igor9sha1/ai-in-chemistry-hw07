"""Пересчёт по сохранённым ответам. Никаких обращений к API."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from harness import MODES, ROOT, check_evidence, decide, inspect_smiles, load_cases, replay


def read_gold():
    with (ROOT / "data/answers.csv").open(encoding="utf-8-sig", newline="") as src:
        return {r["id"]: {"label": r["label"], "calculated": r["calculated"] or None}
                for r in csv.DictReader(src)}


def describe_run(cid, saved, target):
    answer = saved["answer"] or {}
    events, turns = saved["events"], saved["turns"]
    actions = [e["args"]["role"] if e["name"] == "inspect_smiles" and "error" not in e["result"]
               else e["name"] for e in events]
    needed = ["candidate"]
    if target["label"] not in ("INVALID", "FORMULA") and saved["input"]["reference"]:
        needed += ["reference"]
    chem = [a for a in actions if a in ("candidate", "reference")]
    return {
        "id": cid, "name": saved["input"]["name"], "mode": saved["mode"],
        "gold": target["label"], "formula": target["calculated"],
        "label": answer.get("label", "NO_ANSWER"), "calculated": answer.get("calculated"),
        "label_ok": answer.get("label") == target["label"], "exact": answer == target,
        "false_match": answer.get("label") == "MATCH" and target["label"] != "MATCH",
        "stop": saved["stop"], "evidence": check_evidence(saved),
        "route": " → ".join(actions), "route_ok": chem == needed if saved["mode"] != "direct" else None,
        "chem": len(chem), "list": actions.count("list_skills"), "load": actions.count("load_skill"),
        "extra_reference": ("reference" in chem and "reference" not in needed) if chem else None,
        "missing_reference": ("reference" not in chem and "reference" in needed) if saved["mode"] != "direct" else None,
        "calls": len(events), "rounds": len({e["turn"] for e in events}), "llm": len(turns),
        "prompt_tokens": sum(t["usage"]["prompt_tokens"] for t in turns),
        "completion_tokens": sum(t["usage"]["completion_tokens"] for t in turns),
        "seconds": round(sum(t["seconds"] for t in turns), 3),
        "rub": round(sum(t["usage"]["cost_rub"] for t in turns), 10),
    }


def evaluate(logs=ROOT / "logs"):
    cases, gold = load_cases(), read_gold()
    if set(cases) != set(gold):
        raise ValueError("Разные идентификаторы входов и контрольных ответов")
    reports = []
    for cid, case in cases.items():
        # Дополнительная сверка прежней разметки. Она не попадает в диалог.
        measured = decide(case, inspect_smiles(case["smiles"]), inspect_smiles(case["reference"]))
        if measured != gold[cid]:
            raise ValueError(f"{cid}: проверьте версию RDKit или входные данные")
        for mode in MODES:
            path = Path(logs) / f"{cid}_{mode}.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["mode"] != mode:
                raise ValueError(f"Другой режим в {path.name}")
            result = replay(saved, case)
            reports.append(describe_run(cid, result, gold[cid]))
    return pd.DataFrame(reports)


def summarize(df):
    return df.groupby("mode", sort=False).agg(
        n=("id", "size"), labels=("label_ok", "sum"), exact=("exact", "sum"),
        accuracy=("label_ok", "mean"), joint_accuracy=("exact", "mean"),
        false_match=("false_match", "sum"), calls=("calls", "sum"),
        mean_calls=("calls", "mean"), median_calls=("calls", "median"),
        min_calls=("calls", "min"), max_calls=("calls", "max"),
        rdkit=("chem", "sum"), list_skills=("list", "sum"), load_skill=("load", "sum"),
        llm=("llm", "sum"), prompt_tokens=("prompt_tokens", "sum"),
        completion_tokens=("completion_tokens", "sum"), rub=("rub", "sum"),
    )


if __name__ == "__main__":
    df = evaluate()
    report = summarize(df)
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    df.to_csv(output / "dialogues.csv", index=False, encoding="utf-8-sig")
    report.round(6).to_csv(output / "summary.csv", encoding="utf-8-sig")
    print(report.to_string())
