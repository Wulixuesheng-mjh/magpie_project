"""Adapters for the four loopback forwards. No redirects, proxies or user-provided URLs."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROUTES = ("fast", "standard", "strong")
INTENTS = ("explain", "debug_fix", "test", "feature", "refactor", "other")
DEPLOYED_SHA = os.environ.get("MAGPIE_DEPLOYED_MODEL_SHA256",
    "a4d7feede727bbb5dc05cb272ca15910070b22fd6c473273c1d39ef2d3e1deaf")
DEPLOYED_MAX_TOKENS = 1024
PORTS = {"deployed": 28120, "vela": 28114, "v3": 28117, "shared_intent": 28118}
IDS = {"deployed": os.environ.get("MAGPIE_DEPLOYED_MODEL_ID", "magpie-ultrabert-380m-router-1024"), "vela": "vela3.1-pico-380m",
       "v3": "ultrabert-v3", "shared_intent": "magpie-ultrabert-380m-six-intent"}
GROUPS = {"route": ("deployed", "vela", "v3"), "intent": ("shared_intent", "vela_pico")}
DEPLOYMENT = {"model_id": IDS["deployed"], "model_sha256": DEPLOYED_SHA,
              "max_tokens": DEPLOYED_MAX_TOKENS,
              "display_name": os.environ.get("MAGPIE_DEPLOYED_DISPLAY_NAME", "边界重训版")}
QUESTIONS = json.loads((HERE / "questions.json").read_text(encoding="utf8"))


def exchange(key, path, payload=None):
    conn = HTTPConnection("127.0.0.1", PORTS[key], timeout=15 if payload else 3)
    try:
        if payload is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(payload, ensure_ascii=False).encode(),
                         {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise ConnectionError(response.status)
            return json.loads(response.read(1024 * 1024))
    finally:
        conn.close()


def healthy(key):
    try:
        if key in ("deployed", "shared_intent"):
            cards = exchange(key, "/v1/models")["data"]
            return any(c.get("id") == IDS[key] and c.get("ready", c.get("status") == "ready")
                       and (key != "deployed" or (
                           c.get("model_sha256") == DEPLOYED_SHA
                           and (c.get("limits") or {}).get("truncate_tokens") == DEPLOYED_MAX_TOKENS
                       )) for c in cards)
        card = exchange(key, "/health")
        return card.get("model") == IDS[key] and (card.get("status") == "ready" or card.get("ok") is True)
    except Exception:
        return False


def validate(result, task):
    p = result["probabilities"]
    labels = ROUTES if task == "route" else INTENTS
    if (set(p) != set(labels) or result["choice"] not in labels
            or not all(isinstance(x, (float, int)) and 0 <= x <= 1 for x in p.values())
            or not math.isclose(sum(p.values()), 1, abs_tol=0.005)):
        raise ValueError("Unexpected probabilities")
    return result


def predict(name, text):
    key = "vela" if name == "vela_pico" else name
    task = "intent" if name in GROUPS["intent"] else "route"
    try:
        if not healthy(key):
            return {"ok": False, "error": "服务未连接或版本不符，请检查 SSH 隧道"}
        start = perf_counter()
        if key == "v3":
            data = exchange(key, "/", {"text": text})
            answer, tokens = data, data["input_tokens"]
            raw, truncated = data.get("raw_tokens"), data.get("truncated")
        else:
            q = QUESTIONS[task] if key == "vela" else {
                "type": "choice", "criteria": {k: k for k in (ROUTES if task == "route" else INTENTS)}}
            data = exchange(key, "/v1/systemone", {"model": IDS[key], "state": text, "questions": {task: q}})
            if data.get("model") != IDS[key]:
                raise ValueError("Model mismatch")
            answer = data["answers"][task]
            tokens = data.get("usage", {}).get("input_tokens")
            meta = data.get("meta") or {}
            raw, truncated = meta.get("raw_input_tokens"), meta.get("truncated")
        result = dict(ok=True, ms=round((perf_counter()-start)*1000, 1),
                      choice=answer["choice"], probabilities=answer["probabilities"],
                      tokens=tokens, raw_tokens=raw, truncated=truncated,
                      model_ms=data.get("model_ms"))
        if key == "deployed":
            if meta.get("model_sha256") != DEPLOYED_SHA:
                return {"ok": False, "error": "自训练模型权重版本不符"}
            if (type(raw) is not int or raw < 1 or type(tokens) is not int
                    or tokens != min(raw, DEPLOYED_MAX_TOKENS)
                    or truncated is not (raw > DEPLOYED_MAX_TOKENS)):
                return {"ok": False, "error": "自训练模型的 1024 token 输入配置不符"}
            result.update(model_sha256=DEPLOYED_SHA, max_input_tokens=DEPLOYED_MAX_TOKENS)
        return validate(result, task)
    except TimeoutError:
        return {"ok": False, "error": "等待模型响应超时，请重试"}
    except OSError:
        return {"ok": False, "error": "模型请求失败，请检查远端服务"}
    except Exception:
        return {"ok": False, "error": "模型响应格式或概率异常"}


def parallel(keys, fn):
    with ThreadPoolExecutor(max_workers=len(keys)) as pool:
        return dict(zip(keys, pool.map(fn, keys), strict=True))


def compare(task, text):
    return parallel(GROUPS[task], lambda name: predict(name, text))
