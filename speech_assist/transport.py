"""HTTP transport without retries of paid requests."""
import json
import urllib.error
import urllib.request
import uuid

def post(url: str, key: str, body: bytes, content_type: str,
         scheme: str = "Bearer") -> object:
    if not url.startswith("https://"):
        raise ValueError("API endpoint must use HTTPS")
    request = urllib.request.Request(url, body, {
        "Authorization": f"{scheme} {key}", "Content-Type": content_type}, method="POST")
    # Avoid forwarding credentials to a redirect target. No automatic retries of paid requests.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=120) as response:
            text = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        raise ValueError(f"API HTTP {error.code}; check access, region, balance and format") from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise ValueError("API connection failed or timed out; request was not retried") from None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def multipart(fields: dict, audio: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + audio + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"
