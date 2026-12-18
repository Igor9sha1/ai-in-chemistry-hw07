"""Новая платная серия. По умолчанию сохраняется отдельно от сданной работы."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from getpass import getpass
import json
import os
from pathlib import Path
import threading
import time

import requests

from harness import MODES, ROOT, load_cases, run, replay

URL = "https://api.proxyapi.ru/v1/chat/completions"
MAX_HTTP = 340
BUDGET = 15.0  # порог остановки в рублях по полученным usage.cost_rub
WORKERS = 3


class Proxy:
    def __init__(self, key, spent=0.0, used=0):
        self._key = key
        self.lock = threading.Lock()
        self.spent, self.used, self.halted = spent, used, False

    def __call__(self, body):
        with self.lock:
            if self.halted or self.used >= MAX_HTTP or self.spent >= BUDGET:
                raise RuntimeError("Достигнут предел серии или остановлен доступ")
            self.used += 1
        started = time.monotonic()
        try:
            response = requests.post(URL, json=body, timeout=(12, 180), allow_redirects=False,
                                     headers={"Authorization": "Bearer " + self._key})
            if response.status_code != 200:
                if response.status_code in {400, 401, 402, 403, 404, 429}:
                    with self.lock:
                        self.halted = True
                raise RuntimeError(f"ProxyAPI HTTP {response.status_code}")
            raw = response.json()
            choice = raw["choices"][0]
            m = choice["message"]
            # Для воспроизведения нужны только видимый ответ и запросы инструментов.
            msg = {"role": "assistant", "content": m.get("content")}
            if m.get("tool_calls"):
                msg["tool_calls"] = [
                    {"type": "function", "id": t["id"],
                     "function": {k: t["function"][k] for k in ("name", "arguments")}}
                    for t in m["tool_calls"]]
            usage = {k: raw["usage"].get(k) for k in ("prompt_tokens", "completion_tokens", "cost_rub")}
            with self.lock:
                if usage["cost_rub"] is None:
                    self.halted = True
                else:
                    self.spent += usage["cost_rub"]
            return {"message": msg, "finish": choice["finish_reason"], "model": raw["model"],
                    "usage": usage, "seconds": round(time.monotonic() - started, 3),
                    "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        except (requests.RequestException, ValueError, KeyError, IndexError) as err:
            raise RuntimeError("Сетевая ошибка или формат ответа: " + type(err).__name__) from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "new_runs")
    parser.add_argument("--ids", nargs="+", help="Например, S01 S03")
    args = parser.parse_args()
    cases = load_cases()
    ids = list(dict.fromkeys(args.ids or cases))
    if not ids or not set(ids) <= set(cases):
        parser.error("Входные записи должны быть из cases.json")
    args.out.mkdir(parents=True, exist_ok=True)
    jobs, spent, used = [], 0.0, 0
    for i, cid in enumerate(cases):
        # Меняем, какой режим уходит первым. Каждый диалог начинается с пустой истории.
        shift = i % len(MODES)
        for mode in MODES[shift:] + MODES[:shift]:
            path = args.out / f"{cid}_{mode}.json"
            if path.exists():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if saved["mode"] != mode:
                    raise ValueError(path.name)
                replay(saved, cases[cid])
                spent += sum(t["usage"]["cost_rub"] or 0 for t in saved["turns"])
                used += len(saved["turns"])
            elif cid in ids:
                jobs.append((cid, mode, path))
    if not jobs:
        print("Все запуски уже записаны и прошли проверку.")
        return
    print(f"Осталось диалогов: {len(jobs)}. Порог расходов: {BUDGET:g} руб.", flush=True)
    key = os.getenv("PROXYAPI_KEY", "").strip() or getpass("ProxyAPI key (hidden) ").strip()
    if not key:
        raise SystemExit("Пустой ключ")
    complete = Proxy(key, spent, used)

    def start(job):
        cid, mode, path = job
        if complete.halted:
            return False
        try:
            result = run(cases[cid], mode, complete)
            replay(result, cases[cid])
            # Существующие эксперименты не перезаписываем.
            with path.open("x", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            events = [e["name"] for e in result["events"]]
            print(cid, mode, result["stop"], result["answer"], events, flush=True)
            return True
        except RuntimeError as err:
            print(cid, mode, str(err), flush=True)
            return False

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        ok = list(pool.map(start, jobs))
    print(f"Сохранено {sum(ok)}/{len(ok)}. Запросов {complete.used}, по usage {complete.spent:.4f} руб.")
    if not all(ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
