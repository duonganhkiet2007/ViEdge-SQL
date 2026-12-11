"""
Resilient Multi-Endpoint vLLM Pool for Kaggle 2xT4 Servers:
- Auto-health-checks endpoints in endpoints.json (/v1/models); skips dead/closed servers.
- Question-Affinity Routing: assigns all Wave-1 / Wave-2 / Self-Refine calls of question `q_idx`
  to the SAME alive endpoint to maximize vLLM --enable-prefix-caching hit rate.
- Auto-failover: if an endpoint drops mid-run, marks it dead and transparently retries on alive ones.
"""
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class MultiVLLMPoolClient:
    def __init__(
        self,
        endpoints_file: Path,
        exclude_names: Optional[List[str]] = None,
        timeout: int = 300,
    ):
        self.endpoints_file = Path(endpoints_file)
        self.exclude_names = set(exclude_names or [])
        self.timeout = timeout
        self._lock = threading.Lock()
        self.endpoints: List[dict] = []
        self.alive: Dict[str, bool] = {}
        self.fail_counts: Dict[str, int] = {}
        self.refresh_endpoints()

    def _ping(self, ep: dict) -> bool:
        try:
            req = urllib.request.Request(
                f"{ep['url'].rstrip('/')}/v1/models",
                headers={"Authorization": f"Bearer {ep.get('key', 'EMPTY')}"},
            )
            with urllib.request.urlopen(req, timeout=6) as r:
                d = json.loads(r.read().decode("utf-8"))
                if d.get("data"):
                    ep["model"] = d["data"][0]["id"]
                return True
        except Exception:
            return False

    def refresh_endpoints(self) -> List[dict]:
        raw = json.load(open(self.endpoints_file, encoding="utf-8"))
        eps = [e for e in raw if e["name"] not in self.exclude_names]
        alive_eps = []
        with self._lock:
            self.endpoints = eps
            for ep in eps:
                ok = self._ping(ep)
                self.alive[ep["name"]] = ok
                self.fail_counts[ep["name"]] = 0
                if ok:
                    alive_eps.append(ep)
                print(f"[Pool] {ep['name']:10s} | {'ALIVE' if ok else 'DEAD ':5s} | {ep['url']}", flush=True)
        if not alive_eps:
            raise RuntimeError("No alive Kaggle vLLM endpoints available!")
        return alive_eps

    def get_alive(self) -> List[dict]:
        with self._lock:
            return [e for e in self.endpoints if self.alive.get(e["name"], False)]

    def pick_endpoint(self, affinity_key: int) -> dict:
        alive_eps = self.get_alive()
        if not alive_eps:
            alive_eps = self.refresh_endpoints()
        return alive_eps[affinity_key % len(alive_eps)]

    def _mark_failure(self, ep_name: str):
        with self._lock:
            self.fail_counts[ep_name] = self.fail_counts.get(ep_name, 0) + 1
            if self.fail_counts[ep_name] >= 3:
                self.alive[ep_name] = False
                print(f"[Pool] Marking {ep_name} DEAD after 3 consecutive failures", flush=True)

    def _mark_success(self, ep_name: str):
        with self._lock:
            self.fail_counts[ep_name] = 0

    def chat_complete(
        self,
        messages: List[Dict[str, str]],
        affinity_key: int = 0,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        n: int = 1,
        enable_thinking: bool = False,
        continue_final_message: bool = False,
        add_generation_prompt: Optional[bool] = None,
    ) -> List[Tuple[str, int, int]]:
        """
        Send OpenAI-compatible /v1/chat/completions with enable_thinking, n choices,
        and optional assistant prefix pre-conditioning (continue_final_message).
        Returns list of (content_text, prompt_tokens, completion_tokens) of length `n`.
        """
        last_err = None
        for attempt in range(5):
            ep = self.pick_endpoint(affinity_key + attempt)
            url = f"{ep['url'].rstrip('/')}/v1/chat/completions"
            payload = {
                "model": ep.get("model", "qwen"),
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "n": n,
                "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            }
            if continue_final_message:
                payload["continue_final_message"] = True
                payload["add_generation_prompt"] = False if add_generation_prompt is None else add_generation_prompt
            elif add_generation_prompt is not None:
                payload["add_generation_prompt"] = add_generation_prompt
            data = json.dumps(payload).encode("utf-8")
            try:
                req = urllib.request.Request(
                    url,
                    data=data,
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "text/event-stream",
                        "Authorization": f"Bearer {ep.get('key', 'EMPTY')}",
                    },
                )
                content_bufs: List[List[str]] = [[] for _ in range(n)]
                reasoning_bufs: List[List[str]] = [[] for _ in range(n)]
                usage: dict = {}
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    ctype = (r.headers.get("Content-Type") or "").lower()
                    if "event-stream" in ctype:
                        for raw_line in r:
                            line = raw_line.decode("utf-8", errors="replace").strip()
                            if not line or not line.startswith("data:"):
                                continue
                            chunk_str = line[5:].strip()
                            if chunk_str == "[DONE]":
                                break
                            try:
                                chunk = json.loads(chunk_str)
                            except Exception:
                                continue
                            if chunk.get("usage"):
                                usage = chunk["usage"]
                            for ch in chunk.get("choices") or []:
                                idx = int(ch.get("index", 0))
                                while idx >= len(content_bufs):
                                    content_bufs.append([])
                                    reasoning_bufs.append([])
                                delta = ch.get("delta") or {}
                                c_part = delta.get("content")
                                r_part = delta.get("reasoning_content") or delta.get("reasoning")
                                if c_part:
                                    content_bufs[idx].append(c_part)
                                if r_part:
                                    reasoning_bufs[idx].append(r_part)
                    else:
                        resp = json.loads(r.read().decode("utf-8"))
                        usage = resp.get("usage", {}) or {}
                        for idx, ch in enumerate(resp.get("choices") or []):
                            while idx >= len(content_bufs):
                                content_bufs.append([])
                                reasoning_bufs.append([])
                            msg = ch.get("message") or {}
                            if msg.get("content"):
                                content_bufs[idx].append(msg["content"])
                            r_part = msg.get("reasoning_content") or msg.get("reasoning")
                            if r_part:
                                reasoning_bufs[idx].append(r_part)
                self._mark_success(ep["name"])
                p_tok = int(usage.get("prompt_tokens", 0))
                c_tok_total = int(usage.get("completion_tokens", 0))
                n_choices = max(n, len(content_bufs))
                out = []
                for idx in range(n_choices):
                    raw_content = "".join(content_bufs[idx]) if idx < len(content_bufs) else ""
                    txt = raw_content if continue_final_message else raw_content.strip()
                    reasoning = ("".join(reasoning_bufs[idx]) if idx < len(reasoning_bufs) else "").strip()
                    if reasoning and "<think>" not in txt:
                        txt = f"<think>\n{reasoning}\n</think>\n{txt}"
                    est_ctok = max(1, c_tok_total // max(1, n_choices)) if c_tok_total else max(1, (len(txt) + len(reasoning)) // 4)
                    out.append((txt, p_tok, est_ctok))
                while len(out) < n:
                    out.append(("", p_tok, 0))
                return out[:n]
            except Exception as e:
                last_err = e
                self._mark_failure(ep["name"])
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"All Kaggle endpoints failed after retries: {last_err}")
