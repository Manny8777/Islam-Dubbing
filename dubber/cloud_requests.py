"""Bounded cloud calls; apply their results on the calling thread in input order."""
from concurrent.futures import ThreadPoolExecutor
import time

from .backends import ChatLLM

CLOUD_WORKERS = 4


def workers_for(model):
    if (model or '').startswith('subscription:'):
        return 1  # Subscription requests have their own provider-wide lane and account limits.
    return CLOUD_WORKERS if ChatLLM.is_claude(model) or ChatLLM.is_google(model) else 1


def ordered_requests(call, requests, model, log=print, label="cloud"):
    requests = list(requests)
    workers = min(workers_for(model), len(requests))
    if workers < 2:
        return [call(request) for request in requests]
    log(f"Sending {len(requests)} {label} requests with up to {workers} running at once…")
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cloud-request") as pool:
        replies = list(pool.map(call, requests))
    log(f"Completed {len(requests)} {label} requests in {time.perf_counter() - started:.1f}s.")
    return replies
