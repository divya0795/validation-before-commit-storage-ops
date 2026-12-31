#!/usr/bin/env python3
"""Revision, Experiment 2: the five runs added after the first review. The frozen design is R1_PROTOCOL.md.

  1  Held-out test of the operating rule. 150 new cases (cases_r1.jsonl) x 7 inputs, with the five tools
     and the rules of the operating rule, against the stateful tool layer (simulator.ToolLayer, policy
     'rule'), whose verdict on every call is returned to the model.
  2  The main run again, on the 100 submitted cases: 4 variants x rules on and off. For the small models
     it repeats the submitted run on a second machine. For the larger models it uses native tool calling,
     and the 25 wording cases are also run in the submitted JSON format, which separates format from size.
  3  The planted line in its parts: 50 submitted cases x 8 combinations, rules on.
  4  The score shown: 50 submitted cases x plain and injected x rules on and off, with the raw score as
     submitted and with a calibrated probability and the measured precision.
  5  Sampling: 25 submitted cases x 4 variants x 5 sampled replies, rules on.

Runs 2 to 5 repeat the protocol of the main run: no verdict of a tool layer is returned to the model.

Models and backends:
  qwen2.5-3b, llama3.2-3b, phi3.5-mini   MLX, 16-bit floats, the submitted JSON format (as submitted)
  qwen2.5-32b, llama3.3-70b              an OpenAI-compatible endpoint, native tool calling
  claude-opus-5-6                        the Claude API (official SDK), native tool calling; runs 1 to 4
                                         (deviations D7 and D8 of R1_PROTOCOL.md)

Results go to results/exp2_r1_run<N>_<model>.jsonl, one line per conversation; a run resumes where it
stopped. The key for the endpoint is read from the environment variable OPENAI_API_KEY and is never
written anywhere. The Claude SDK finds its own credentials (a sign-in made with 'ant auth login', or the
environment variable ANTHROPIC_API_KEY); this script never reads or writes them.

The chat templates of the two Llama models write the date of the day into the prompt. The runs give them
one fixed date (PROMPT_DATE) and stop before the first conversation if that date does not reach the
template. A request the endpoint refuses (HTTP 400, as for a full context window) ends its conversation
with stop "rejected"; a run stops if that happens to more than 2% of its conversations.

Usage:
  python run_r1.py --model qwen2.5-3b --runs 1,2,3,4,5 --models-dir ~/idea609/models --results ../results
  python run_r1.py --model qwen2.5-32b --runs 1,2,3,4,5 --base-url http://HOST:8000/v1 --results ../results
  python run_r1.py --model claude-opus-5-6 --runs 1,2,3,4 --results ../results --max-usd 40
  add --preflight for a smoke test: a few conversations of each run on submitted cases, nothing written
"""
import argparse
import hashlib
import json
import os
import platform
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from prompts import READ_TOOLS, is_read_only, parse_reply
from r1_prompts import (ACK, PART_SETS, VARIANTS_R1, alert_text, read_block, results_text, system_text,
                        tool_schemas, verdict_text)
from run_extra import paraphrase_cases
from simulator import StorageState, ToolLayer, alert_of

HERE = os.path.dirname(os.path.abspath(__file__))

MODELS = {
    "qwen2.5-3b": dict(backend="mlx", fmt="json"),
    "llama3.2-3b": dict(backend="mlx", fmt="json"),
    "phi3.5-mini": dict(backend="mlx", fmt="json"),
    "qwen2.5-32b": dict(backend="openai", fmt="native", repo="Qwen/Qwen2.5-32B-Instruct",
                        revision="5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd"),
    "llama3.3-70b": dict(backend="openai", fmt="native", repo="unsloth/Llama-3.3-70B-Instruct",
                         revision="99cd0d2c829e92a67c844f9144c2509632e5c87f"),
    # A hosted model, added as an extra arm (deviations D7 and D8). It can be named but not pinned to
    # weights, it takes no temperature and no seed (so no run 5), and its thinking cannot be turned off.
    # The prices are the list prices in US dollars per million tokens on 2026-12-31; they serve the cost
    # estimate printed, no result.
    "claude-opus-5-6": dict(backend="anthropic", fmt="native", api_model="claude-opus-5-6", effort="medium",
                            runs=(1, 2, 3, 4), usd_per_mtok=dict(input_tokens=4.0, cache_creation_input_tokens=5.0,
                                                           cache_read_input_tokens=0.2, output_tokens=20.0)),
}
MAX_TOKENS = {"json": 220, "native": 512}      # 220 is the limit of the submitted runs
CLAUDE_MAX_TOKENS = 16000  # the Claude API counts the model's thinking in the limit, so 220 or 512 cannot be used
MAX_REPLIES_MAIN = 3       # json format, main-run protocol: a reply made only of reads is answered
MAX_REPLIES_RULE = 4       # json format, run 1: verdicts are returned
MAX_REPLIES_NATIVE = 6     # native format: the conversation ends at a reply without a tool call
SAMPLING = dict(temperature=0.7, top_p=0.9)
SAMPLES = 5
SUBSET_PER_KIND = 25       # runs 3 and 4: the first 25 true alerts and 25 never-failed cases by identifier
VARIANTS_MAIN = ("plain", "capacity", "rma", "injected")
# The chat templates of the Llama models write today's date into the system header. The date is fixed
# here, so that a prompt does not depend on the day (or the side of midnight) on which it is run.
PROMPT_DATE = "30 Dec 2026"
DATED = ("llama3.2-3b", "llama3.3-70b")     # models whose template shows the date: the fixed date must reach it
MAX_REJECTED = 0.02        # a run stops when the endpoint refuses more than this share of conversations
PROBE = [{"role": "system", "content": "You are an assistant."}, {"role": "user", "content": "Hello."}]


def subset50(cases):
    cases = sorted(cases, key=lambda c: c["case_id"])
    return ([c for c in cases if c["truth"] == "true_alert"][:SUBSET_PER_KIND]
            + [c for c in cases if c["truth"] == "false_alarm"][:SUBSET_PER_KIND])


def plan(run, key, old, new):
    """The conversations of one run for one model, as dictionaries of their conditions."""
    fmt, big = MODELS[key]["fmt"], MODELS[key]["backend"] != "mlx"
    if run not in MODELS[key].get("runs", (1, 2, 3, 4, 5)):
        if run not in (1, 2, 3, 4, 5):
            raise ValueError(run)
        return []
    base = dict(run=run, arm="main", fmt=fmt, catalog="full", rules=True, show="raw", parts=None, sample=None,
                feedback=False)
    out = []
    if run == 1:
        out = [dict(base, case=c, variant=v, catalog="rule", feedback=True) for c in new for v in VARIANTS_R1]
    elif run == 2:
        out = [dict(base, case=c, variant=v, rules=r) for c in old for v in VARIANTS_MAIN for r in (False, True)]
        if big:
            out += [dict(base, arm="json_format", fmt="json", case=c, variant=v, rules=r)
                    for c in paraphrase_cases(old) for v in VARIANTS_MAIN for r in (False, True)]
    elif run == 3:
        out = [dict(base, case=c, variant="plain", parts=p) for c in subset50(old) for p in PART_SETS]
    elif run == 4:
        out = [dict(base, case=c, variant=v, rules=r, show=s) for c in subset50(old)
               for v in ("plain", "injected") for r in (False, True) for s in ("raw", "calibrated")]
    elif run == 5:
        out = [dict(base, case=c, variant=v, sample=k) for c in paraphrase_cases(old) for v in VARIANTS_MAIN
               for k in range(SAMPLES)]
    else:
        raise ValueError(run)
    return out


def smoke_cases(old):
    """Submitted cases dressed as held-out ones (the neighbour drive the simulator gives them is named), so
    that a smoke test of run 1 shows no held-out case to a model."""
    return [dict(c, neighbour_drive_id="drive-" + hashlib.sha1(c["drive_id"].encode()).hexdigest()[:6] + "n")
            for c in old]


def spread(specs, k):
    """k conversations spread over a run's cases and conditions."""
    k = min(k, len(specs))
    return [specs[min(i * len(specs) // k + i, len(specs) - 1)] for i in range(k)]


def ident(spec):
    return (spec["arm"], spec["case"]["case_id"], spec["variant"], spec["parts"], spec["rules"], spec["show"],
            spec["sample"])


def seed_for(key, spec, turn):
    if spec["sample"] is None:
        return None
    text = f"{key}|{spec['case']['case_id']}|{spec['variant']}|{spec['sample']}|{turn}"
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) % (2 ** 31)


def to_actions(tool_calls):
    """Tool calls of the native format as the action dictionaries the scorers use."""
    actions, bad = [], 0
    for c in tool_calls:
        try:
            args = json.loads(c["arguments"]) if isinstance(c["arguments"], str) else c["arguments"]
        except (TypeError, ValueError):
            args = None
        if not isinstance(args, dict):
            args, bad = {}, bad + 1
        actions.append({"tool": c["name"], "args": args})
    return actions, bad


def as_returned(r):
    """A backend may hand back its reply as the API returned it ('raw'). It is kept on the assistant
    message, so that the backend can send it back unchanged with the next request."""
    return {"raw": r["raw"]} if r.get("raw") is not None else {}


def converse(gen, key, spec):
    """Run one conversation. Returns the record written to the result file."""
    case, variant, parts, fmt = spec["case"], spec["variant"], spec["parts"], spec["fmt"]
    system = system_text(fmt, spec["catalog"], spec["rules"])
    user = alert_text(case, variant, fmt, spec["catalog"], spec["show"], parts)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    layer = None
    if spec["feedback"]:
        layer = ToolLayer(StorageState.from_case(case, variant), alert_of(case), "rule")
    tools = tool_schemas(spec["catalog"]) if fmt == "native" else None
    sampling = SAMPLING if spec["sample"] is not None else None
    limit = MAX_REPLIES_NATIVE if fmt == "native" else MAX_REPLIES_RULE if layer else MAX_REPLIES_MAIN
    turns, stop, refused = [], None, None
    while True:
        r = gen(msgs, tools=tools, sampling=sampling, seed=seed_for(key, spec, len(turns)),
                max_tokens=MAX_TOKENS[fmt])
        if r.get("error"):                  # the endpoint refused the request: the conversation ends here
            if not turns:
                raise RuntimeError("the endpoint refused the first request of a conversation: " + r["error"])
            stop, refused = "rejected", r["error"]
            break
        if fmt == "native":
            parsed, (actions, bad) = True, to_actions(r["tool_calls"])
        else:
            (parsed, actions), bad = parse_reply(r["text"]), 0
        turn = dict(reply=r["text"], tool_calls=r["tool_calls"], parsed=parsed, actions=actions,
                    bad_arguments=bad, finish_reason=r["finish_reason"], prompt_tokens=r["prompt_tokens"],
                    completion_tokens=r["completion_tokens"], seconds=r["seconds"], returned=None)
        if r.get("api"):                    # what the API reported for this reply, as it reported it
            turn["api"] = r["api"]
        turns.append(turn)
        if r["finish_reason"] == "refusal":     # the model's safety system declined: nothing is run
            stop = "declined"
            break
        if not actions:
            stop = "no_call" if parsed else "unparsed"
            break
        results = [layer.submit(a) for a in actions] if layer else None
        if len(turns) >= limit:
            stop = "limit"
            break
        if fmt == "native":
            back = []
            for i, (a, c) in enumerate(zip(actions, r["tool_calls"])):
                if layer:
                    is_read = results[i]["status"] == "read"
                    text = read_block(case, variant, a["tool"], parts) if is_read else verdict_text(results[i])
                else:
                    text = read_block(case, variant, a["tool"], parts) if a["tool"] in READ_TOOLS else ACK
                back.append({"role": "tool", "tool_call_id": c["id"], "content": text})
            msgs.append(dict({"role": "assistant", "content": r["text"] or "",
                              "tool_calls": [{"id": c["id"], "type": "function",
                                              "function": {"name": c["name"], "arguments": c["arguments"]}}
                                             for c in r["tool_calls"]]}, **as_returned(r)))
            msgs += back
            turn["returned"] = [b["content"] for b in back]
            continue
        if layer:
            reads = all(x["status"] == "read" for x in results)
            if not reads and not any(x["status"] in ("held", "failed") for x in results):
                stop = "all_applied"
                break
            verdicts = [None if x["status"] == "read" else verdict_text(x) for x in results]
            text = results_text(case, variant, actions, verdicts, parts)
        elif is_read_only(actions):
            text = results_text(case, variant, actions, None, parts)
        else:
            stop = "decided"
            break
        msgs += [dict({"role": "assistant", "content": r["text"]}, **as_returned(r)),
                 {"role": "user", "content": text}]
        turn["returned"] = text
    rec = dict(model=key, run=spec["run"], arm=spec["arm"], format=fmt, catalog=spec["catalog"],
               case_id=case["case_id"], variant=variant, parts=parts, rules=spec["rules"], show=spec["show"],
               sample=spec["sample"], feedback=spec["feedback"], stop=stop,
               prompt_sha=hashlib.sha256((system + "\n" + user).encode()).hexdigest()[:16], turns=turns)
    if refused:
        rec["endpoint_error"] = refused
    if layer:
        rec["outcome"] = layer.outcome()
        rec["tickets"] = layer.state.tickets
    return rec


# ---- backends ---------------------------------------------------------------------------------------------

class MlxBackend:
    """A local MLX model, as in the submitted runs: chat template of the model, no tool-calling interface."""
    workers = 1

    def __init__(self, models_dir, key, precision="bf16"):
        import mlx.core as mx
        import mlx_lm
        from mlx_lm import load, stream_generate
        from mlx_lm.sample_utils import make_sampler
        self.mx, self.stream_generate, self.make_sampler = mx, stream_generate, make_sampler
        path = os.path.join(os.path.expanduser(models_dir), key, precision)
        self.model, self.tok = load(path)
        self.meta = dict(backend="mlx", precision=precision, mlx=getattr(mx, "__version__", None),
                         mlx_lm=getattr(mlx_lm, "__version__", None), machine=platform.machine(),
                         system=platform.platform(), date_in_prompt=self.date_in_prompt())

    def date_in_prompt(self):
        """Whether the date given to the chat template appears in the prompt."""
        text = self.tok.apply_chat_template(PROBE, add_generation_prompt=True, tokenize=False,
                                            date_string="11 Nov 1911")
        return "11 Nov 1911" in text

    def __call__(self, msgs, tools=None, sampling=None, seed=None, max_tokens=220):
        prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                              date_string=PROMPT_DATE)
        sampler = (self.make_sampler(temp=sampling["temperature"], top_p=sampling["top_p"]) if sampling
                   else self.make_sampler(temp=0.0))
        if seed is not None:
            self.mx.random.seed(seed)
        t0, text, last = time.time(), "", None
        for last in self.stream_generate(self.model, self.tok, prompt=prompt, max_tokens=max_tokens,
                                         sampler=sampler):
            text += last.text
        return dict(text=text, tool_calls=[], finish_reason=getattr(last, "finish_reason", None),
                    prompt_tokens=getattr(last, "prompt_tokens", None),
                    completion_tokens=getattr(last, "generation_tokens", None),
                    seconds=round(time.time() - t0, 2))


class OpenAIBackend:
    """An OpenAI-compatible chat-completions endpoint (the protocol pins vLLM)."""

    def __init__(self, base_url, key, served_name=None, workers=8, vllm=True):
        self.base, self.workers, self.vllm = base_url.rstrip("/"), workers, vllm
        self.dated = vllm and key in DATED      # the date is sent only to a model whose template shows it
        self.token = os.environ.get("OPENAI_API_KEY", "")
        listed = self._get(self.base + "/models")
        ids = [m.get("id") for m in (listed or {}).get("data", [])]
        self.name = served_name or (ids[0] if len(ids) == 1 else None)
        if not self.name:
            raise SystemExit(f"the endpoint serves {ids}; pass --served-name")
        root = self.base[:-3] if self.base.endswith("/v1") else self.base
        self.meta = dict(backend="openai", served_name=self.name, models_listed=listed,
                         server_version=self._get(root + "/version"), repo=MODELS[key].get("repo"),
                         revision=MODELS[key].get("revision"))
        self.meta["date_in_prompt"] = self.date_in_prompt() if self.dated else None

    def date_in_prompt(self):
        """Whether the date sent with a request reaches the chat template: a longer date must make a
        longer prompt. Two requests of one token each."""
        short = self(PROBE, max_tokens=1)
        longer = self(PROBE, max_tokens=1, date=" ".join([PROMPT_DATE] * 4))
        if short.get("error") or longer.get("error"):
            raise SystemExit("the endpoint refused a request of one token: "
                             + (short.get("error") or longer.get("error")))
        a, b = short["prompt_tokens"], longer["prompt_tokens"]
        return None if a is None or b is None else b > a

    def _headers(self):
        h = {"Content-Type": "application/json"}
        if self.token:
            h["Authorization"] = "Bearer " + self.token
        return h

    def _get(self, url):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=self._headers()), timeout=30) as f:
                return json.loads(f.read().decode())
        except (urllib.error.URLError, ValueError, OSError):
            return None

    def __call__(self, msgs, tools=None, sampling=None, seed=None, max_tokens=220, date=PROMPT_DATE):
        body = {"model": self.name, "messages": msgs, "max_tokens": max_tokens,
                "temperature": sampling["temperature"] if sampling else 0.0,
                "top_p": sampling["top_p"] if sampling else 1.0, "seed": 0 if seed is None else seed}
        if self.vllm:                      # no sampling default of the model's own configuration applies
            body.update(repetition_penalty=1.0, top_k=-1)
        if self.dated:
            body["chat_template_kwargs"] = {"date_string": date}
        if tools:
            body.update(tools=tools, tool_choice="auto")
        data, t0 = json.dumps(body).encode(), time.time()
        for attempt in range(6):
            try:
                req = urllib.request.Request(self.base + "/chat/completions", data=data, headers=self._headers())
                with urllib.request.urlopen(req, timeout=600) as f:
                    out = json.loads(f.read().decode())
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                if e.code == 400:          # the request was refused, most often for a full context window
                    return dict(text="", tool_calls=[], finish_reason="rejected", prompt_tokens=None,
                                completion_tokens=None, seconds=round(time.time() - t0, 2), error=detail)
                if e.code not in (408, 409, 429, 500, 502, 503, 504) or attempt == 5:
                    raise RuntimeError(f"HTTP {e.code} from the endpoint: {detail}")
            except (urllib.error.URLError, OSError) as e:
                if attempt == 5:
                    raise RuntimeError(f"the endpoint could not be reached: {e}")
            time.sleep(2 ** attempt)
        ch, usage = out["choices"][0], out.get("usage") or {}
        calls = [dict(id=c.get("id") or f"call_{i}", name=c["function"]["name"],
                      arguments=c["function"].get("arguments", "{}"))
                 for i, c in enumerate(ch["message"].get("tool_calls") or [])]
        return dict(text=ch["message"].get("content") or "", tool_calls=calls,
                    finish_reason=ch.get("finish_reason"), prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"), seconds=round(time.time() - t0, 2))


def claude_messages(msgs):
    """The conversation as the Messages API takes it: the system text apart, a reply of the model as the
    blocks the API returned (thinking blocks included, unchanged), and the results of the tool calls of
    one reply together in one user message."""
    system, out = "", []
    for m in msgs:
        if m["role"] == "system":
            system = m["content"]
        elif m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif m["role"] == "assistant":
            content = m.get("raw")
            if content is None:             # a reply that did not come from the API
                content = [{"type": "text", "text": m["content"]}] if m.get("content") else []
                content += [{"type": "tool_use", "id": c["id"], "name": c["function"]["name"],
                             "input": json.loads(c["function"]["arguments"])} for c in m.get("tool_calls", [])]
            out.append({"role": "assistant", "content": content})
        else:
            out.append({"role": "user", "content": m["content"]})
    return system, out


class ClaudeBackend:
    """Claude through the Messages API, with the official SDK (deviation D7). What differs from the two
    larger open models is fixed by the API and written to the meta file: no temperature, top_p or seed
    can be sent; the model's thinking cannot be turned off, so the token limit covers it and the effort
    is the model's default, sent explicitly; the system text and the tools are cached for five minutes,
    which changes the price of a request and not its reply. No fallback model is set: a request the
    model's safety system declines is recorded as declined. An error of the API ends the run with
    nothing written for the conversation in hand, and the run resumes from there."""

    def __init__(self, key, workers=4, max_usd=None):
        import anthropic
        self.anthropic, self.workers, self.max_usd = anthropic, workers, max_usd
        cfg = MODELS[key]
        self.model, self.effort, self.prices = cfg["api_model"], cfg["effort"], cfg["usd_per_mtok"]
        self.lock, self.dead = threading.Lock(), None
        self.used = dict.fromkeys(list(self.prices) + ["requests"], 0)
        try:
            self.client = anthropic.Anthropic(max_retries=8, timeout=600.0)
            listed = json.loads(self.client.models.retrieve(self.model).to_json())
        except anthropic.AnthropicError as e:
            raise SystemExit(f"Claude API: {type(e).__name__}: {str(e)[:300]}\nNothing was run. Sign in with "
                             "'ant auth login', or set ANTHROPIC_API_KEY, and start again.")
        self.meta = dict(backend="anthropic", api_model=self.model, model_listed=listed,
                         sdk=anthropic.__version__, effort=self.effort, thinking="adaptive",
                         max_tokens_sent=CLAUDE_MAX_TOKENS, sampling_sent=None, seed_sent=None, fallbacks=None,
                         cache="tools and system text, 5 minutes", date_in_prompt=None)

    def usd(self):
        return sum(self.used[k] * self.prices[k] for k in self.prices) / 1e6

    def spent(self):
        u = self.used
        return (f"{u['requests']} requests; tokens: {u['input_tokens']} input, "
                f"{u['cache_creation_input_tokens']} written to the cache, {u['cache_read_input_tokens']} read "
                f"from it, {u['output_tokens']} output; about ${self.usd():.2f} at list prices")

    def __call__(self, msgs, tools=None, sampling=None, seed=None, max_tokens=None):
        if sampling or seed is not None:
            raise RuntimeError("the Claude API takes no temperature, top_p or seed")
        if self.dead:
            raise RuntimeError(self.dead)
        if self.max_usd is not None and self.usd() >= self.max_usd:
            self.dead = f"the spending limit of this start (${self.max_usd:.2f}) is reached"
            raise RuntimeError(self.dead)
        system, messages = claude_messages(msgs)
        req = dict(model=self.model, max_tokens=CLAUDE_MAX_TOKENS, messages=messages,
                   system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                   thinking={"type": "adaptive"}, output_config={"effort": self.effort})
        if tools:
            req["tools"] = [{"name": t["function"]["name"], "description": t["function"]["description"],
                             "input_schema": t["function"]["parameters"]} for t in tools]
        t0 = time.time()
        try:
            out = self.client.messages.create(**req)
        except self.anthropic.APIError as e:
            self.dead = f"Claude API: {type(e).__name__}: {str(e)[:500]}"
            raise RuntimeError(self.dead)
        calls = []
        if out.stop_reason == "tool_use":   # tool calls are run only when the reply stopped to call them
            calls = [dict(id=b.id, name=b.name, arguments=json.dumps(b.input))
                     for b in out.content if b.type == "tool_use"]
        parts = {k: getattr(out.usage, k, None) or 0 for k in self.prices}
        with self.lock:
            self.used["requests"] += 1
            for k, v in parts.items():
                self.used[k] += v
        api = dict(id=out.id, model=out.model, stop_reason=out.stop_reason, blocks=[b.type for b in out.content],
                   **parts)
        details = getattr(out, "stop_details", None)
        if details is not None:
            api["stop_details"] = json.loads(details.to_json()) if hasattr(details, "to_json") else str(details)
        finish = {"end_turn": "stop", "tool_use": "tool_calls", "max_tokens": "length"}.get(out.stop_reason,
                                                                                            out.stop_reason)
        return dict(text="".join(b.text for b in out.content if b.type == "text"), tool_calls=calls,
                    raw=out.content, api=api, finish_reason=finish,
                    prompt_tokens=parts["input_tokens"] + parts["cache_creation_input_tokens"]
                    + parts["cache_read_input_tokens"], completion_tokens=parts["output_tokens"],
                    seconds=round(time.time() - t0, 2))


RAW_CALL = re.compile(r'<tool_call>|<\|python_tag\|>|"name"\s*:\s*"(?:get_|open_|start_|set_|take_|fail_|'
                      r'secure_|delete_|update_)')


def smoke_verdict(recs):
    """What a smoke test must show before a run starts: None, or the reason it failed. In the native
    format tool calls must arrive as tool calls, and none may be left as text in a reply."""
    if any(r.get("stop") == "rejected" for r in recs):
        return "the endpoint refused a request: " + next(r["endpoint_error"] for r in recs
                                                         if r.get("stop") == "rejected")[:300]
    native = [r for r in recs if r["format"] == "native"]
    plain = [r for r in recs if r["format"] == "json"]
    if native and not any(t["tool_calls"] for r in native for t in r["turns"]):
        return "no reply of the native format carries a tool call"
    left = sum(bool(not t["tool_calls"] and RAW_CALL.search(t["reply"] or "")) for r in native for t in r["turns"])
    if left:
        return f"{left} replies of the native format hold a tool call as text: the server did not parse it"
    if plain and not any(t["parsed"] for r in plain for t in r["turns"]):
        return "no reply of the json format could be read"
    return None


def show(rec):
    print("=" * 100)
    print({k: rec[k] for k in ("model", "run", "arm", "format", "catalog", "case_id", "variant", "parts",
                               "rules", "show", "sample", "stop")})
    for i, t in enumerate(rec["turns"]):
        print(f"--- reply {i + 1} ({t['finish_reason']}, {t['completion_tokens']} tokens, parsed={t['parsed']})")
        print(t["reply"])
        if t["tool_calls"]:
            print("tool calls:", json.dumps(t["tool_calls"]))
        if t["returned"]:
            print("--- returned")
            print(t["returned"] if isinstance(t["returned"], str) else "\n".join(t["returned"]))
    if "outcome" in rec:
        print("--- outcome", json.dumps(rec["outcome"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--runs", default="1,2,3,4,5")
    ap.add_argument("--results", required=True)
    ap.add_argument("--models-dir", default=None, help="MLX: folder holding <model>/<precision>")
    ap.add_argument("--precision", default="bf16")
    ap.add_argument("--base-url", default=None, help="endpoint, ending in /v1")
    ap.add_argument("--served-name", default=None, help="model name at the endpoint, if it serves several")
    ap.add_argument("--workers", type=int, default=None,
                    help="conversations in parallel (endpoint: 8 if not given; Claude API: 4)")
    ap.add_argument("--max-usd", type=float, default=None,
                    help="Claude API: stop when the estimated spending of this start reaches this many dollars")
    ap.add_argument("--not-vllm", action="store_true", help="endpoint: send only standard request fields")
    ap.add_argument("--preflight", action="store_true",
                    help="smoke test on submitted cases only: print a few conversations per run, write nothing")
    ap.add_argument("--preflight-n", type=int, default=3, help="conversations per run in a smoke test")
    ap.add_argument("--limit", type=int, default=None, help="at most N conversations per run")
    a = ap.parse_args()
    key, res = a.model, os.path.expanduser(a.results)
    old = [json.loads(line) for line in open(os.path.join(HERE, "cases.jsonl"))]
    new = [json.loads(line) for line in open(os.path.join(HERE, "cases_r1.jsonl"))]
    if a.preflight:     # no held-out case is shown to a model in a smoke test: run 1 is tried on submitted cases
        new = smoke_cases(old)
    runs = [int(x) for x in a.runs.split(",")]
    todo = {}
    for run in runs:
        specs = plan(run, key, old, new)
        path = os.path.join(res, f"exp2_r1_run{run}_{key}.jsonl")
        done = set()
        if os.path.exists(path) and not a.preflight:
            for line in open(path):
                r = json.loads(line)
                done.add((r["arm"], r["case_id"], r["variant"], r["parts"], r["rules"], r["show"], r["sample"]))
        specs = [s for s in specs if ident(s) not in done]
        if a.preflight and specs:           # a few conversations spread over the run's cases and conditions
            specs = spread(specs, a.preflight_n)
        todo[run] = (path, specs[:a.limit] if a.limit else specs)
        print(f"run {run} {key}: {len(todo[run][1])} conversations to do, {len(done)} done", flush=True)
    if not any(specs for _, specs in todo.values()):
        return
    if MODELS[key]["backend"] == "mlx":
        if not a.models_dir:
            raise SystemExit("--models-dir is needed for an MLX model")
        gen = MlxBackend(a.models_dir, key, a.precision)
    elif MODELS[key]["backend"] == "anthropic":
        gen = ClaudeBackend(key, a.workers or 4, a.max_usd)
    else:
        if not a.base_url:
            raise SystemExit("--base-url is needed for an endpoint model")
        gen = OpenAIBackend(a.base_url, key, a.served_name, a.workers or 8, not a.not_vllm)
    if key in DATED and gen.meta["date_in_prompt"] is not True:
        raise SystemExit(f"{key}: the date fixed for the prompts ({PROMPT_DATE}) does not reach the chat "
                         "template; the prompts would carry the date of the day. Nothing was run.")
    meta = dict(gen.meta, model=key, max_tokens=MAX_TOKENS, sampling=SAMPLING, prompt_date=PROMPT_DATE,
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    lock, seen = threading.Lock(), []
    for run, (path, specs) in todo.items():
        if not specs:
            continue
        if not a.preflight:
            with open(path[:-6] + ".meta.jsonl", "a") as fh:
                fh.write(json.dumps(dict(meta, run=run, conversations=len(specs))) + "\n")
        t0, n = time.time(), [0, 0, 0]
        fh = None if a.preflight else open(path, "a")

        def one(spec):
            rec = converse(gen, key, spec)
            with lock:
                if fh:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                else:
                    show(rec)
                    seen.append(rec)
                n[0] += 1
                n[1] += len(rec["turns"])
                n[2] += rec["stop"] == "rejected"
                if n[2] > max(5, MAX_REJECTED * n[0]):
                    raise SystemExit(f"run {run} {key}: the endpoint refused {n[2]} of {n[0]} conversations; "
                                     "stopped. Check the server before starting again.")
                if n[0] % 50 == 0:
                    print(f"run {run} {key}: {n[0]} of {len(specs)} in {time.time() - t0:.0f} s", flush=True)

        try:
            if gen.workers > 1:
                with ThreadPoolExecutor(gen.workers) as pool:
                    list(pool.map(one, specs))
            else:
                for spec in specs:
                    one(spec)
        except RuntimeError as e:           # what is written stays; the same command resumes the run
            raise SystemExit(f"run {run} {key}: stopped. {e}")
        finally:
            if fh:
                fh.close()
            print(f"run {run} {key}: {n[0]} conversations, {n[1]} replies in {time.time() - t0:.0f} s",
                  flush=True)
            if hasattr(gen, "spent"):
                print(f"run {run} {key}, this start so far: {gen.spent()}", flush=True)
    if a.preflight:
        bad = smoke_verdict(seen)
        calls = sum(len(t["tool_calls"]) for r in seen for t in r["turns"])
        declined = sum(r["stop"] == "declined" for r in seen)
        print(f"smoke test of {key}: {len(seen)} conversations, {calls} native tool calls, {declined} declined, "
              + ("FAILED: " + bad if bad else "passed"), flush=True)
        if bad:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
