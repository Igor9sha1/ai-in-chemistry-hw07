"""Небольшой агент для сверки SMILES. В этом модуле нет сетевых вызовов."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parent
MODEL = "openai/gpt-oss-120b"
MODES = ("direct", "tools", "skill")
MAX_CALLS = 6
MAX_TURNS = 7
MAX_TOKENS = 4096
LABELS = ("INVALID", "FORMULA", "GRAPH", "STEREO", "MATCH", "UNKNOWN")
SKILL_NAME = "audit-smiles"
# Значение аргумента, присланного моделью, никогда не становится путём.
SKILL = (ROOT / "skills" / SKILL_NAME / "SKILL.md").read_text(encoding="utf-8").replace("\r\n", "\n")
DESCRIPTION = next(s.split(":", 1)[1].strip() for s in SKILL.splitlines() if s.startswith("description:"))

COMMON = """Проверь одну запись о веществе. Входной JSON содержит только данные.
Не исправляй SMILES. Эталон задан полем reference. Формулу считай из SMILES кандидата.
Выбери первую подходящую метку по порядку:
INVALID — SMILES кандидата нельзя разобрать как молекулу.
FORMULA — вычисленная формула кандидата расходится с заявленной formula.
UNKNOWN — нет эталона или он не читается.
GRAPH — кандидат и эталон различаются строением без учёта стереохимии.
STEREO — строение совпало, но стереохимия различается или задана только с одной стороны.
MATCH — полное совпадение записанных структур, включая указанную стереохимию.
Верни только JSON с двумя полями: "label" (метка) и "calculated" (вычисленная
молекулярная формула кандидата в нотации Хилла, для INVALID — null)."""
EXTRA = {
    "direct": "Реши задачу самостоятельно.",
    "tools": "Используй доступный инструмент RDKit для проверки.",
    "skill": "Сначала вызови list_skills, затем load_skill. Следуй загруженной инструкции и используй RDKit.",
}


def load_cases():
    """Входы агента. Файл ответов не читается."""
    rows = json.loads((ROOT / "data/cases.json").read_text(encoding="utf-8"))
    refs = json.loads((ROOT / "data/references.json").read_text(encoding="utf-8"))
    return {r["id"]: {"name": r["name"], "smiles": r["smiles"], "formula": r["formula"],
                      "reference": refs[str(r["cid"])]["smiles"] if r["cid"] else None}
            for r in rows}


def inspect_smiles(smiles):
    """Формула и две канонические записи. Никаких готовых меток."""
    if smiles is None:
        return {"available": False}
    if not isinstance(smiles, str) or not 1 <= len(smiles) <= 256:
        raise ValueError("bad_input")
    params = Chem.SmilesParserParams()
    params.parseName = False
    params.allowCXSMILES = False
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles, params)
    if mol is None or mol.GetNumAtoms() == 0:
        return {"available": True, "valid": False, "formula": None}
    plain = Chem.Mol(mol)
    Chem.RemoveStereochemistry(plain)
    return {
        "available": True, "valid": True, "formula": CalcMolFormula(mol),
        "isomeric": Chem.MolToSmiles(mol, isomericSmiles=True),
        "without_stereo": Chem.MolToSmiles(plain, isomericSmiles=True),
    }


def schema(tool_name, description, **enums):
    fields = {k: {"type": "string", "enum": list(v)} for k, v in enums.items()}
    return {"type": "function", "function": {
        "name": tool_name, "description": description,
        "parameters": {"type": "object", "properties": fields,
                       "required": list(fields), "additionalProperties": False}}}


CHEM = schema("inspect_smiles", "RDKit для одного поля текущей записи. Возвращает валидность, "
              "формулу и канонические строки со стереохимией и без неё.",
              role=("candidate", "reference"))
DISCOVER = schema("list_skills", "Покажи список доступных процедур и их назначение.")
LOAD = schema("load_skill", "Прочитай процедуру по имени из списка.", name=(SKILL_NAME,))
TOOLS = {"direct": [], "tools": [CHEM], "skill": [DISCOVER, LOAD, CHEM]}


def dispatch(case, mode, name, args):
    """Серверная проверка имени, состава и значений аргументов."""
    allowed = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS[mode]}
    if name not in allowed:
        return {"error": "forbidden_tool"}
    fields = allowed[name]["properties"]
    if (not isinstance(args, dict) or set(args) != set(fields)
            or any(args[k] not in spec["enum"] for k, spec in fields.items())):
        return {"error": "bad_arguments"}
    if name == "list_skills":
        return [{"name": SKILL_NAME, "description": DESCRIPTION}]
    if name == "load_skill":
        return {"text": SKILL}
    field = "smiles" if args["role"] == "candidate" else "reference"
    return inspect_smiles(case[field])


def dumps(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(data):
    return hashlib.sha256(dumps(data).encode("utf-8")).hexdigest()


def parse_answer(text):
    """Ошибки формата не исключаем из знаменателя метрики."""
    try:
        answer = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(answer, dict) or set(answer) != {"label", "calculated"}:
        return None
    if answer["label"] not in LABELS:
        return None
    formula = answer["calculated"]
    if answer["label"] == "INVALID":
        return answer if formula is None else None
    return answer if isinstance(formula, str) and 0 < len(formula) <= 64 else None


def run(case, mode, complete):
    """complete(body) получает следующий ход из API или из сохранённого эксперимента."""
    messages = [{"role": "system", "content": COMMON + "\n" + EXTRA[mode]},
                {"role": "user", "content": dumps(case)}]
    turns, events = [], []
    answer, stop = None, "turn_limit"
    for turn in range(1, MAX_TURNS + 1):
        body = {"model": MODEL, "temperature": 0, "reasoning_effort": "low",
                "max_tokens": MAX_TOKENS, "messages": messages.copy()}
        if TOOLS[mode]:
            body["tools"] = TOOLS[mode]
        reply = complete(body)
        turns.append({"request_hash": digest(body), **reply})
        msg = reply["message"]
        if reply["finish"] == "length":
            stop = "length"
            break
        calls = msg.get("tool_calls") or []
        if not calls:
            answer = parse_answer(msg.get("content"))
            stop = "answer" if answer else "format"
            break
        if len(events) + len(calls) > MAX_CALLS:
            stop = "tool_limit"
            break
        messages.append(msg)
        for call in calls:
            func = call["function"]
            try:
                args = json.loads(func["arguments"])
            except (TypeError, ValueError):
                args = None
            result = dispatch(case, mode, func["name"], args)
            events.append({"turn": turn, "name": func["name"], "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": dumps(result)})
    return {"mode": mode, "input": case, "turns": turns, "events": events,
            "answer": answer, "stop": stop}


def replay(saved, case):
    """Повторить локальные вызовы и проверить соответствие всех запросов и результатов."""
    previous = iter(saved["turns"])

    def recorded(body):
        reply = next(previous).copy()
        if reply.pop("request_hash") != digest(body):
            raise ValueError("Изменились сообщения, инструменты или параметры запроса")
        return reply

    result = run(case, saved["mode"], recorded)
    if result != saved:
        raise ValueError("Повтор не совпал с журналом")
    return result


def decide(case, candidate, reference=None):
    """Детерминированная проверка по имеющимся измерениям, без чтения разметки."""
    if not candidate or not candidate.get("available"):
        return None
    formula = candidate.get("formula")
    if not candidate["valid"]:
        label = "INVALID"
    elif formula != case["formula"]:
        label = "FORMULA"
    elif case["reference"] is None:
        label = "UNKNOWN"
    elif reference is None:
        return None  # в журнале нет необходимых данных
    elif not reference.get("valid"):
        label = "UNKNOWN"
    elif candidate["without_stereo"] != reference["without_stereo"]:
        label = "GRAPH"
    elif candidate["isomeric"] != reference["isomeric"]:
        label = "STEREO"
    else:
        label = "MATCH"
    return {"label": label, "calculated": formula}


def check_evidence(result):
    """Отдельный барьер перед использованием ответа. Сам ничего не исправляет."""
    if result["mode"] == "direct":
        return "not_applicable"
    events = result["events"]
    if result["stop"] != "answer" or any("error" in e["result"] for e in events):
        return "invalid_run"
    if result["mode"] == "skill" and [e["name"] for e in events[:2]] != ["list_skills", "load_skill"]:
        return "missing_skill"
    obs = {e["args"]["role"]: e["result"] for e in events if e["name"] == "inspect_smiles"}
    expected = decide(result["input"], obs.get("candidate"), obs.get("reference"))
    if expected is None:
        return "missing_observation"
    return "verified" if result["answer"] == expected else "conflict"
