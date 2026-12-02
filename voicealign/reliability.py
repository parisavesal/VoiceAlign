"""Bounded provider retries with safe diagnostics and no secret-bearing logs."""
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
import math, random, time
import httpx

@dataclass(frozen=True)
class RetryPolicy:
    retries: int = 0
    base_delay: float = 2.0
    max_wait: float = 65.0
    def __post_init__(self):
        if self.retries < 0 or not math.isfinite(self.base_delay) or not math.isfinite(self.max_wait) or self.base_delay <= 0 or self.max_wait <= 0:
            raise ValueError('Invalid retry policy.')


def retry_after_seconds(response):
    value = response.headers.get('retry-after')
    if not value:
        return None
    try:
        delay = float(value)
    except ValueError:
        try:
            dt = parsedate_to_datetime(value)
            if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
            delay = (dt - datetime.now(timezone.utc)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0.0, delay) if math.isfinite(delay) else None


def diagnostics(exc):
    """Use only status, stage, allow-listed error code and retry delay."""
    cause = exc
    while cause is not None:
        if isinstance(cause, httpx.HTTPStatusError):
            resp = cause.response
            path = resp.request.url.path
            stage = 'stt' if path.endswith('transcriptions') else 'llm' if path.endswith(('completions','responses')) else 'tts_or_other'
            info = {'http_status': resp.status_code, 'stage':stage}
            value = resp.headers.get('retry-after','')
            if value and len(value)<80 and all(c.isdigit() or c in ' .,:-ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz' for c in value):
                info['retry_after'] = value
            try:
                code = resp.json().get('error',{}).get('code')
                if isinstance(code,str) and code in {'rate_limit_exceeded','insufficient_quota','invalid_api_key','model_not_found','billing_hard_limit_reached'}: info['provider_error_code']=code
            except (ValueError, AttributeError): pass
            return info
        if isinstance(cause, httpx.RequestError): return {'connection_error':True}
        cause = cause.__cause__
    return {}


def post_with_retry(client, url, headers, policy, on_retry, sleep=time.sleep, jitter=random.random, **kwargs):
    """Retry at the HTTP stage, not the entire speech turn. Never shorten Retry-After."""
    for attempt in range(policy.retries+1):
        try:
            response=client.post(url,headers=headers,**kwargs)
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as exc:
            status=exc.response.status_code
            info=diagnostics(exc)
            if status not in {429,500,502,503,504} or info.get('provider_error_code') in {'insufficient_quota','billing_hard_limit_reached'} or attempt>=policy.retries: raise
            required=retry_after_seconds(exc.response)
        except (httpx.ConnectError,httpx.ConnectTimeout) as exc:
            if attempt>=policy.retries: raise
            required=None; info={'connection_error':True}
        # Bounded waits; stop rather than repeatedly hitting a long/daily quota.
        delay=max(required or 0, min(policy.max_wait,policy.base_delay*2**attempt*(1+0.25*jitter())))
        if delay>policy.max_wait: raise httpx.HTTPStatusError('Retry-After exceeds wait budget',request=response.request,response=response)
        on_retry(info,delay)
        sleep(delay)
