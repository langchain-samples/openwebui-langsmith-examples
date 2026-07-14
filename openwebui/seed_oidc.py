"""Register + activate the OIDC pipes in Open WebUI (idempotent).
Same admin-API flow as seed_function.py, scoped to the OIDC functions. Kept separate so
the base seed_function.py (3 pipes) stays untouched."""
import json
import os
import time
import urllib.error
import urllib.request

BASE = os.environ["OPEN_WEBUI_URL"].rstrip("/")
EMAIL = os.environ["WEBUI_ADMIN_EMAIL"]
PASSWORD = os.environ["WEBUI_ADMIN_PASSWORD"]
NAME = os.environ.get("WEBUI_ADMIN_NAME", "Admin")

# (function id, display name, mounted file path, description) for each OIDC pipe.
PIPES = [
    (
        "langgraph_oidc_store_report",
        "OIDC Store Report Agent (LangGraph)",
        "/seed/oidc_storeagent_pipe.py",
        ("Deep agent behind Keycloak SSO; OWUI forwards the verified OAuth token, "
         "the Agent Server validates it and isolates Store files by the IdP sub"),
    ),
    (
        "langgraph_oidc_identity",
        "OIDC Identity Agent (plain LangGraph)",
        "/seed/oidc_langgraph_pipe.py",
        ("Plain LangGraph agent on the SAME OIDC server; OWUI forwards the verified OAuth "
         "token, the server injects the verified identity, and the shared whoami tool reports it"),
    ),
]


def _post(path, payload, token=None):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(req) as r:
        return r.status, json.loads(r.read().decode() or "{}")


def wait_health():
    for _ in range(60):
        try:
            with urllib.request.urlopen(BASE + "/health") as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise SystemExit("open-webui /health never came up")


def get_token():
    try:
        return _post("/api/v1/auths/signin", {"email": EMAIL, "password": PASSWORD})[1]["token"]
    except urllib.error.HTTPError as e:
        if e.code in (400, 401, 403):
            return _post("/api/v1/auths/signup",
                         {"name": NAME, "email": EMAIL, "password": PASSWORD})[1]["token"]
        raise


def register(token, fid, fname, fpath, desc):
    with open(fpath) as f:
        content = f.read()
    payload = {"id": fid, "name": fname, "content": content, "meta": {"description": desc}}
    try:
        _post("/api/v1/functions/create", payload, token)
        print("created", fid)
    except urllib.error.HTTPError as e:
        if e.code == 400:
            _post(f"/api/v1/functions/id/{fid}/update", payload, token)
            print("updated", fid)
        else:
            raise
    _, body = _post(f"/api/v1/functions/id/{fid}/toggle", {}, token)
    if body.get("is_active") is False:
        _, body = _post(f"/api/v1/functions/id/{fid}/toggle", {}, token)
    print(fid, "is_active:", body.get("is_active"))


def main():
    wait_health()
    token = get_token()
    for fid, fname, fpath, desc in PIPES:
        register(token, fid, fname, fpath, desc)
    print("SEED OIDC OK")


if __name__ == "__main__":
    main()
