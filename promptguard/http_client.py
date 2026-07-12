import json

import urllib3


HTTP_POOL = urllib3.PoolManager(retries=False)


class HTTPStatusError(Exception):
    def __init__(self, status: int, body: str):
        self.status = status
        self.body = body
        super().__init__(f"HTTP {status}: {body[:200]}")


def post_json(url: str, payload: dict, headers: dict, timeout: int) -> dict:
    response = HTTP_POOL.request(
        "POST",
        url,
        body=json.dumps(payload).encode("utf-8"),
        headers=headers,
        timeout=timeout,
        retries=False,
    )
    body = response.data.decode("utf-8", errors="replace")
    if response.status < 200 or response.status >= 300:
        raise HTTPStatusError(response.status, body)
    return json.loads(body)
