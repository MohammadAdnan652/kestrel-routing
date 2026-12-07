"""Kestrel routing service. Standard library HTTP server, no API key needed.

    python app.py            -> http://localhost:8000

POST /route   {"request_text": "...", "product_family": "...", "channel": "...", "warranty_status": "..."}
GET  /health
GET  /        the agent screen (static/index.html)

Optional: set ANTHROPIC_API_KEY and ROUTER_LLM=1 to ask Claude for a second
opinion on low-confidence requests only. Without a key the service runs
normally and says the second opinion is unavailable.
"""
from __future__ import annotations

import json
import os
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib

ROOT = Path(__file__).parent
MODEL = joblib.load(ROOT / "model.joblib")
INDEX = (ROOT / "static" / "index.html").read_bytes()
FIELDS = {"request_text", "product_family", "channel", "warranty_status"}


def llm_second_opinion(record: dict, result: dict) -> dict:
    if os.environ.get("ROUTER_LLM") != "1":
        return {"used": False, "note": "LLM second opinion is switched off (default: no per-request cost)."}
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return {"used": False, "note": "No ANTHROPIC_API_KEY set; using the local model only."}
    teams = "Repairs, Installs & Demo, Filters & Consumables, Billing, Returns & Replacement, Warranty Claims, Product Advice"
    prompt = (
        f"Kestrel Home service desk. Teams: {teams}. Billing only when the payment itself is the problem. "
        f"Request ({record.get('product_family')}, {record.get('warranty_status')}): {record.get('request_text')!r}. "
        "Reply with only the team name."
    )
    body = json.dumps({"model": os.environ.get("ROUTER_LLM_MODEL", "claude-haiku-4-5"), "max_tokens": 20,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, headers={
        "x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            text = json.loads(r.read())["content"][0]["text"].strip()
        return {"used": True, "team": text}
    except Exception as e:  # network, auth, quota: never break routing
        return {"used": False, "note": f"LLM unavailable ({type(e).__name__}); local model answer stands."}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, payload, ctype="application/json"):
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, INDEX, "text/html; charset=utf-8")
        if self.path == "/health":
            return self._send(200, {"status": "ok"})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/route":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            record = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(record, dict):
                raise ValueError
        except ValueError:
            return self._send(400, {"error": "Body must be a JSON object."})
        if not str(record.get("request_text", "")).strip():
            return self._send(422, {"error": "request_text is required."})
        record = {k: str(record.get(k, "") or "") for k in FIELDS}
        result = MODEL.explain(record)
        if result["needs_check"]:
            result["second_opinion"] = llm_second_opinion(record, result)
        self._send(200, result)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"Kestrel router on http://localhost:{port}")
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
