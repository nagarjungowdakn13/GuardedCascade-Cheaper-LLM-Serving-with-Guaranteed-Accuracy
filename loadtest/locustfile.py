"""Experiment (e2): throughput and latency of the GuardedCascade API under load.

    uv sync --extra loadtest
    uv run locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 \
        --headless -u 32 -r 4 -t 5m --csv <out>/locust --html <out>/locust.html

Environment: GC_LT_PROFILE (profile name), GC_LT_API_KEY (bearer token), GC_LT_PROMPTS
(a text file with one prompt per line; defaults to a built-in mix).
"""

from __future__ import annotations

import os
import random
from pathlib import Path

from locust import HttpUser, between, task

_DEFAULT = [
    "What is 17 * 23? Answer with a number.",
    "Name the capital of Australia.",
    "A train travels 120 km in 1.5 hours. What is its average speed in km/h?",
    "Which planet is known as the Red Planet? A) Venus B) Mars C) Jupiter D) Saturn",
    "Write a Python function that returns the factorial of n.",
    "If a shirt costs $40 after a 20% discount, what was the original price?",
]


def _prompts() -> list[str]:
    p = os.environ.get("GC_LT_PROMPTS")
    if p:
        return [x for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
    return _DEFAULT


PROMPTS = _prompts()
PROFILE = os.environ.get("GC_LT_PROFILE")
API_KEY = os.environ.get("GC_LT_API_KEY")


class CascadeUser(HttpUser):
    wait_time = between(0.0, 0.5)

    @task
    def chat(self) -> None:
        body: dict[str, object] = {
            "messages": [{"role": "user", "content": random.choice(PROMPTS)}],
            "max_tokens": 256,
        }
        if PROFILE:
            body["gc_profile"] = PROFILE
        headers = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}
        with self.client.post(
            "/v1/chat/completions", json=body, headers=headers, catch_response=True,
            name="chat",
        ) as resp:  # fmt: skip
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return
            meta = resp.json().get("guardedcascade", {})
            # Encode the answering stage in the request name so locust reports it separately.
            self.environment.events.request.fire(
                request_type="STAGE",
                name=str(meta.get("answered_by", "?")),
                response_time=1000.0 * float(meta.get("latency_s", 0.0)),
                response_length=0,
                exception=None,
                context={},
            )
