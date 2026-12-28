"""Serve the fixed UltraBERT route head as a text-only System One deployment."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import uvicorn
from intent_study.dynamic_truncation import prepare_batch, STRATEGIES

ROUTES = ("fast", "standard", "strong")
MODEL = os.environ.get("ULTRABERT_MODEL_ID", "magpie-mixed-window-pilot")
WEIGHTS_SHA = os.environ["ULTRABERT_WEIGHTS_SHA256"]
MAX_LENGTH = int(os.environ.get("ULTRABERT_MAX_LENGTH", "1024"))
STRATEGY = os.environ.get("ULTRABERT_TRUNCATION_STRATEGY", "head_tail")
if MAX_LENGTH != 1024 or STRATEGY not in STRATEGIES:
    raise ValueError("The A2 route service requires 1024 tokens and a supported truncation strategy")
MAX_SEQUENCES = 16
BATCH_TOKENS = 2048
WINDOW = 0.002
MAX_BODY = 2 * 1024 * 1024

checkpoint = Path(os.environ.get("ULTRABERT_CHECKPOINT", "/ultra/training/checkpoint"))
with (checkpoint / "model.safetensors").open("rb") as handle:
    if hashlib.file_digest(handle, "sha256").hexdigest() != WEIGHTS_SHA:
        raise RuntimeError("Checkpoint does not match the evaluated distilled model")
tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
model = AutoModelForSequenceClassification.from_pretrained(
    checkpoint, local_files_only=True, trust_remote_code=False).to("cuda").eval()
if tuple(model.config.id2label[index] for index in range(3)) != ROUTES:
    raise RuntimeError("Unexpected classifier labels")


def score(texts):
    prepared = prepare_batch(tokenizer, texts, STRATEGY, MAX_LENGTH)
    clipped = [tokens for tokens, _ in prepared]
    raw_lengths = [raw for _, raw in prepared]
    output = []
    offset = 0
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        while offset < len(texts):
            end, width = offset + 1, len(clipped[offset])
            while end < len(texts):
                next_width = max(width, len(clipped[end]))
                if next_width * (end - offset + 1) > BATCH_TOKENS:
                    break
                width = next_width
                end += 1
            inputs = tokenizer.pad({"input_ids": clipped[offset:end]}, return_tensors="pt").to("cuda")
            probs = model(**inputs).logits.float().softmax(dim=-1).cpu().tolist()
            output.extend((p, raw, len(token_ids))
                          for p, raw, token_ids in zip(probs, raw_lengths[offset:end], clipped[offset:end]))
            offset = end
    return output


class Batcher:
    def __init__(self):
        self.queue = asyncio.Queue(maxsize=96)
        self.worker = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.requests = 0
        self.batches = 0

    async def submit(self, text, deadline):
        loop = asyncio.get_running_loop()
        if self.worker is None:
            self.worker = loop.create_task(self.run())
        future = loop.create_future()
        self.queue.put_nowait((text, future))
        self.requests += 1
        return await asyncio.wait_for(future, deadline)

    async def run(self):
        loop = asyncio.get_running_loop()
        while True:
            first = await self.queue.get()
            group = [first]
            await asyncio.sleep(WINDOW)
            while len(group) < MAX_SEQUENCES and not self.queue.empty():
                group.append(self.queue.get_nowait())
            live = [(text, future) for text, future in group if not future.done()]
            if not live:
                continue
            try:
                answers = await loop.run_in_executor(self.pool, score, [text for text, _ in live])
                self.batches += 1
                for (_, future), answer in zip(live, answers):
                    if not future.done():
                        future.set_result(answer)
            except Exception as error:
                for _, future in live:
                    if not future.done():
                        future.set_exception(error)


torch.cuda.reset_peak_memory_stats()
batcher = Batcher()


def text_state(state):
    if isinstance(state, str) and state.strip():
        return state
    if isinstance(state, dict):
        if "text" in state:
            return text_state(state["text"])
        if "messages" in state:
            return text_state(state["messages"])
        if state.get("type") in ("text", "input_text") and "content" in state:
            return text_state(state["content"])
    if isinstance(state, list):
        if all(isinstance(item, dict) and "role" in item for item in state):
            last_user = next((m.get("content") for m in reversed(state) if m["role"] == "user"), None)
            return text_state(last_user)
        parts = [text_state(part) for part in state]
        if parts:
            return "\n".join(parts)
    raise ValueError("A nonempty text state is required")


def validate(entry):
    questions = entry["questions"]
    if not isinstance(questions, dict) or not questions:
        raise ValueError("Expected a question map")
    for question in questions.values():
        choices = question.get("criteria", question.get("choices"))
        if isinstance(choices, list):
            choices = [item.get("key") if isinstance(item, dict) else item for item in choices]
        if question.get("type") != "choice" or set(choices or ()) != set(ROUTES):
            raise ValueError("Only the fixed fast/standard/strong question is supported")
    return text_state(entry["state"])


def answer(entry, values):
    probabilities, raw_tokens, input_tokens = values
    top = max(range(len(ROUTES)), key=probabilities.__getitem__)
    route = {"type": "choice", "choice": ROUTES[top], "confidence": probabilities[top],
             "probabilities": dict(zip(ROUTES, probabilities))}
    return {"model": MODEL, "answers": {key: route for key in entry["questions"]},
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
            "meta": {"raw_input_tokens": raw_tokens, "truncated": raw_tokens > input_tokens,
                     "model_sha256": WEIGHTS_SHA, "truncation_strategy": STRATEGY}}


def model_card():
    return {"id": MODEL, "object": "model", "owned_by": "magpie",
            "repo": "dmis-lab/UltraBERT-380M", "revision": "671a38c087233c0cc72c5bfceea6fffa2822f1db",
            "model_sha256": WEIGHTS_SHA, "surfaces": ["decisions"], "question_types": ["choice"],
            "modalities": ["text"], "ready": True, "status": "ready", "device": "cuda:0",
            "dtype": "bf16", "engine": "transformers", "limits": {"truncate_tokens": MAX_LENGTH, "truncation_strategy": STRATEGY},
            "engine_args": {"max_num_seqs": MAX_SEQUENCES, "max_num_batched_tokens": BATCH_TOKENS,
                            "batch_window_ms": WINDOW * 1000, "result_cache_entries": 0}}


async def request_body(receive):
    body = bytearray()
    while True:
        event = await receive()
        if event["type"] != "http.request":
            raise ValueError("Incomplete HTTP body")
        body.extend(event.get("body", b""))
        if len(body) > MAX_BODY:
            raise ValueError("Request is too large")
        if not event.get("more_body"):
            return json.loads(body)


async def decide(body):
    if body.get("model") != MODEL:
        return 404, {"error": {"code": "model_not_found", "message": "Unknown model"}}
    states = body.get("states")
    entries = list(states.values()) if isinstance(states, dict) else [body]
    if not 1 <= len(entries) <= 16:
        raise ValueError("Expected one to sixteen states")
    texts = [validate(entry) for entry in entries]
    options = body.get("options") or {}
    deadline = options.get("deadline_ms", body.get("deadline_ms", 8000))
    deadline = max(1, min(8000, int(deadline))) / 1000
    values = await asyncio.gather(*(batcher.submit(text, deadline) for text in texts))
    result = [answer(entry, value) for entry, value in zip(entries, values)]
    return 200, {"model": MODEL, "states": dict(zip(states, result))} if states else result[0]


async def app(scope, receive, send):
    if scope["type"] != "http":
        return
    started = time.perf_counter()
    path, method = scope["path"], scope["method"]
    status = 200
    try:
        if method == "GET" and path == "/health":
            data = {"status": "ready", "requests": batcher.requests, "batches": batcher.batches, "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "attn_implementation": model.config._attn_implementation}
        elif method == "GET" and path in ("/v1/models", "/v1/systemone/models"):
            data = {"object": "list", "api_version": "5.0.0", "data": [model_card()]}
        elif method == "POST" and path in ("/v1/systemone", "/v1/decisions"):
            status, data = await decide(await request_body(receive))
        else:
            status, data = 404, {"error": {"code": "not_found", "message": "Unknown endpoint"}}
    except (KeyError, AttributeError, TypeError, ValueError) as error:
        status, data = 400, {"error": {"code": "invalid_request", "message": str(error)}}
    except asyncio.QueueFull:
        status, data = 429, {"error": {"code": "overloaded", "message": "Decision queue is full"}}
    except asyncio.TimeoutError:
        status, data = 504, {"error": {"code": "deadline_exceeded", "message": "Decision deadline expired"}}
    content = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    await send({"type": "http.response.start", "status": status, "headers": [
        (b"content-type", b"application/json"), (b"content-length", str(len(content)).encode()),
        (b"server-timing", ("total;dur=%.3f" % ((time.perf_counter() - started) * 1000)).encode())]})
    await send({"type": "http.response.body", "body": content})


if __name__ == "__main__":
    uvicorn.run(app, host=os.environ.get("ULTRABERT_HOST", "127.0.0.1"),
                port=int(os.environ.get("ULTRABERT_PORT", "8100")), lifespan="off", access_log=False)
