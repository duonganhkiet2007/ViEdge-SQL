"""
Unified LLM Runner with Persistent SQLite Response Cache & Multi-Key Rotation:
1. Local OpenAI-compatible vLLM client (Qwen 4B base, thinking disabled).
2. Google Gemini API client (`gemini-3.1-flash-lite-preview`) with 10-key pool rotation,
   per-key cooldown on 429/503, and zero-thinking deterministic SQL generation.
"""
import hashlib
import json
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple


class PersistentResponseCache:
    def __init__(self, cache_db_path: Path):
        self.cache_db_path = Path(cache_db_path)
        self.cache_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.cache_db_path), check_same_thread=False)
        with self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS llm_cache ("
                "  cache_key TEXT PRIMARY KEY,"
                "  model TEXT,"
                "  response TEXT,"
                "  created_at REAL"
                ")"
            )

    @staticmethod
    def make_key(model: str, prompt: str) -> str:
        h = hashlib.sha256(f"{model}\n---\n{prompt}".encode("utf-8")).hexdigest()
        return h

    def get(self, model: str, prompt: str) -> Optional[str]:
        k = self.make_key(model, prompt)
        with self._lock:
            row = self._conn.execute("SELECT response FROM llm_cache WHERE cache_key = ?", (k,)).fetchone()
        return row[0] if row else None

    def set(self, model: str, prompt: str, response: str):
        k = self.make_key(model, prompt)
        with self._lock:
            with self._conn:
                self._conn.execute(
                    "INSERT OR REPLACE INTO llm_cache (cache_key, model, response, created_at) VALUES (?, ?, ?, ?)",
                    (k, model, response, time.time()),
                )


DEFAULT_VLLM_SYSTEM_PROMPT = (
    "You are an expert SQLite SQL generator. Output ONLY a single valid SQLite SQL query "
    "without any explanation or markdown."
)

STRICT_VLLM_SYSTEM_PROMPT = (
    "You are an expert SQLite database engineer. Your task is to translate a natural language question "
    "into a single, accurate, and executable SQLite query based on the provided database schema, "
    "value grounding, and hints.\n\n"
    "Strict Rules:\n"
    "1. SELECT Exactness: Only include the exact columns requested in the question, in the exact order "
    "they are mentioned. Do NOT add extra columns (like IDs or names) unless explicitly asked. Return "
    "separate columns (e.g., first name, last name) instead of concatenating them with `||` unless explicitly asked.\n"
    "2. Efficiency & Simplicity: Minimize SQL execution time while ensuring correctness. Avoid unnecessary "
    "JOINs, subqueries, or redundant clauses.\n"
    "3. SQLite Dialect Only: Use valid SQLite syntax (e.g., use strftime instead of YEAR/MONTH, LIKE instead of ILIKE).\n"
    "4. Grounding Faithfulness: Strictly use exact table names, column names, and string values from the "
    "provided schema and [Value Grounding].\n"
    "5. Output Format: Always enclose the final executable SQL query inside a single ```sql ... ``` code block."
)


class LocalVLLMClient:
    def __init__(
        self,
        base_url: str,
        model_name: str,
        cache: PersistentResponseCache,
        system_prompt: Optional[str] = None,
        api_key: str = "EMPTY",
        cache_model_name: Optional[str] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.cache_model_name = cache_model_name or model_name
        self.cache = cache
        self.api_key = api_key or "EMPTY"
        self.system_prompt = system_prompt or DEFAULT_VLLM_SYSTEM_PROMPT
        if self.system_prompt == DEFAULT_VLLM_SYSTEM_PROMPT:
            self._cache_model_key = f"vllm:{self.cache_model_name}"
        else:
            sys_sig = hashlib.sha256(self.system_prompt.encode("utf-8")).hexdigest()[:8]
            self._cache_model_key = f"vllm:{self.cache_model_name}:sys_{sys_sig}"

    def complete_one(self, prompt: str) -> str:
        cached = self.cache.get(self._cache_model_key, prompt)
        if cached is not None:
            return cached

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        data = json.dumps(payload).encode("utf-8")
        url = f"{self.base_url}/v1/chat/completions"

        last_err = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    url,
                    data=data,
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
                )
                with urllib.request.urlopen(req, timeout=180) as r:
                    resp = json.loads(r.read().decode("utf-8"))
                    txt = resp["choices"][0]["message"]["content"] or ""
                    txt = txt.strip()
                    if txt:
                        self.cache.set(self._cache_model_key, prompt, txt)
                    return txt
            except Exception as e:
                last_err = e
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"vLLM call failed after retries: {last_err}")

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> str:
        """Multi-turn chat completion with persistent SQLite caching (for Self-Refine)."""
        msg_blob = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        cache_model = f"vllm_chat:{self.cache_model_name}:t{temperature:.2f}"
        cached = self.cache.get(cache_model, msg_blob)
        if cached is not None:
            return cached

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        data = json.dumps(payload).encode("utf-8")
        url = f"{self.base_url}/v1/chat/completions"

        last_err = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    url,
                    data=data,
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
                )
                with urllib.request.urlopen(req, timeout=180) as r:
                    resp = json.loads(r.read().decode("utf-8"))
                    txt = resp["choices"][0]["message"]["content"] or ""
                    txt = txt.strip()
                    if txt:
                        self.cache.set(cache_model, msg_blob, txt)
                    return txt
            except Exception as e:
                last_err = e
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"vLLM chat call failed after retries: {last_err}")

    def complete_batch(self, prompts: List[str], max_workers: int = 16, desc: str = "") -> List[str]:
        results = [""] * len(prompts)
        done = 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            fut_to_idx = {ex.submit(self.complete_one, p): i for i, p in enumerate(prompts)}
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                results[idx] = fut.result()
                done += 1
                if done % 200 == 0 or done == len(prompts):
                    el = time.time() - t0
                    print(f"[{desc}] {done}/{len(prompts)} ({done/max(0.1,el):.1f} q/s)", flush=True)
        return results


class GeminiKeyPoolClient:
    def __init__(self, env_file: Path, model_name: str, cache: PersistentResponseCache):
        self.model_name = model_name
        self.cache = cache
        self.keys: List[Tuple[str, str]] = self._load_keys(env_file)
        self._lock = threading.Lock()
        self._rr_idx = 0
        self._cooldown_until: Dict[str, float] = {kname: 0.0 for kname, _ in self.keys}
        self._dead_keys: set = set()

    @staticmethod
    def _load_keys(env_file: Path) -> List[Tuple[str, str]]:
        env = {}
        with open(env_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    env[k.strip()] = v.strip()
        out = []
        names = ["GEMINI_API_KEY"] + [f"GEMINI_API_KEY_{i}" for i in range(2, 20)]
        for kn in names:
            if kn in env and env[kn]:
                out.append((kn, env[kn]))
        if not out:
            raise ValueError(f"No GEMINI_API_KEY* found in {env_file}")
        return out

    def _acquire_key(self) -> Tuple[str, str]:
        while True:
            now = time.time()
            with self._lock:
                alive = [(kn, kv) for kn, kv in self.keys if kn not in self._dead_keys]
                if not alive:
                    raise RuntimeError("All Gemini API keys are exhausted (daily quota reached on all keys).")
                n = len(alive)
                for offset in range(n):
                    idx = (self._rr_idx + offset) % n
                    kn, kv = alive[idx]
                    if self._cooldown_until.get(kn, 0.0) <= now:
                        self._rr_idx = (idx + 1) % n
                        # Gentle pacing per key (~1.5s spacing across 10 keys -> ~6-7 req/s total)
                        self._cooldown_until[kn] = now + 1.2
                        return kn, kv
                soonest = min(self._cooldown_until.get(kn, 0.0) for kn, _ in alive)
            sleep_s = max(0.2, min(5.0, soonest - time.time()))
            time.sleep(sleep_s)

    def complete_one(self, prompt: str) -> str:
        cache_model_tag = f"gemini:{self.model_name}"
        cached = self.cache.get(cache_model_tag, prompt)
        if cached is not None:
            return cached

        sys_inst = (
            "You are an expert SQLite SQL generator. "
            "Output ONLY a single valid SQLite SQL query without any explanation or markdown."
        )
        payload = {
            "systemInstruction": {"parts": [{"text": sys_inst}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 512,
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
        data = json.dumps(payload).encode("utf-8")

        last_err = None
        for attempt in range(25):
            kname, key = self._acquire_key()
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={key}"
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    resp = json.loads(r.read().decode("utf-8"))
                    parts = resp.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                    txt = "".join(p.get("text", "") for p in parts if not p.get("thought", False)).strip()
                    if not txt and parts:
                        txt = parts[-1].get("text", "").strip()
                    if txt:
                        self.cache.set(cache_model_tag, prompt, txt)
                        return txt
                    last_err = f"Empty response on {kname}: {resp}"
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="ignore")
                last_err = f"{kname} HTTP {e.code}: {body[:180]}"
                with self._lock:
                    if e.code == 429:
                        low_b = body.lower()
                        if "perday" in low_b or "per_day" in low_b or "GenerateRequestsPerDay" in body:
                            print(f"[WARN] {kname} hit daily RPD quota; retiring key for this run.", flush=True)
                            self._dead_keys.add(kname)
                        else:
                            # Per-minute RPM limit -> cool down this key for 20s
                            self._cooldown_until[kname] = time.time() + 20.0
                    elif e.code in (400, 401, 403):
                        if "thinkingBudget" in body:
                            # Fallback without thinkingConfig if rejected
                            payload["generationConfig"].pop("thinkingConfig", None)
                            data = json.dumps(payload).encode("utf-8")
                        else:
                            self._dead_keys.add(kname)
                    elif e.code >= 500:
                        self._cooldown_until[kname] = time.time() + 8.0
            except Exception as e:
                last_err = f"{kname} err: {e}"
                with self._lock:
                    self._cooldown_until[kname] = time.time() + 5.0

        raise RuntimeError(f"Gemini pool failed after 25 attempts. Last error: {last_err}")

    def complete_batch(self, prompts: List[str], max_workers: int = 8, desc: str = "") -> List[str]:
        results = [""] * len(prompts)
        done = 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            fut_to_idx = {ex.submit(self.complete_one, p): i for i, p in enumerate(prompts)}
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                results[idx] = fut.result()
                done += 1
                if done % 50 == 0 or done == len(prompts):
                    el = time.time() - t0
                    print(f"[{desc}] {done}/{len(prompts)} ({done/max(0.1,el):.2f} q/s)", flush=True)
        return results
