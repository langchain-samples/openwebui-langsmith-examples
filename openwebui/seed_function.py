"""One-shot: register + activate the LangGraph pipe functions in Open WebUI via the admin API.

Auth flow: try signin; if the admin doesn't exist yet, signup (the FIRST user
becomes admin atomically). Then create + toggle each function active.
Idempotent: a 400 'already exists' on create is treated as success.
"""

import json
import os
import time
import urllib.error
import urllib.request

BASE = os.environ["OPEN_WEBUI_URL"].rstrip("/")
EMAIL = os.environ["WEBUI_ADMIN_EMAIL"]
PASSWORD = os.environ["WEBUI_ADMIN_PASSWORD"]
NAME = os.environ.get("WEBUI_ADMIN_NAME", "Admin")

# (function_id, display name, mounted pipe path, description)
FUNCTIONS = [
    ("langgraph_weather_agent", "Weather Agent (LangGraph)", "/seed/langgraph_pipe.py",
     "Routes chat to a LangGraph Agent Server with unified LangSmith tracing"),
    ("langgraph_deep_report", "Deep Report Agent (LangGraph)", "/seed/deepagent_pipe.py",
     "Runs a deep agent that writes a report file and returns it as a downloadable attachment"),
    ("langgraph_store_report", "Store Report Agent (LangGraph)", "/seed/storeagent_pipe.py",
     "Deep agent with a durable per-conversation Store filesystem; stateless messages, files mirrored to Open WebUI"),
    ("langgraph_docs_qa", "Docs Q&A Agent (LangGraph)", "/seed/docs_pipe.py",
     "LangChain-ecosystem doc Q&A agent (plain LangGraph); its turns are auto-scored by the project's LangSmith online evaluators (see seeding/)"),
]


def _post(path, payload, token=None):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(req) as resp:
        return resp.status, json.loads(resp.read().decode() or "{}")


def wait_for_health():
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
        _, body = _post("/api/v1/auths/signin", {"email": EMAIL, "password": PASSWORD})
        return body["token"]
    except urllib.error.HTTPError as e:
        if e.code in (400, 401, 403):
            _, body = _post(
                "/api/v1/auths/signup",
                {"name": NAME, "email": EMAIL, "password": PASSWORD},
            )
            return body["token"]
        raise


def register(token, function_id, name, pipe_path, description):
    with open(pipe_path) as f:
        content = f.read()
    payload = {"id": function_id, "name": name, "content": content,
               "meta": {"description": description}}
    try:
        status, _ = _post("/api/v1/functions/create", payload, token)
        print(f"created {function_id}: {status}")
    except urllib.error.HTTPError as e:
        if e.code == 400:
            # already exists → update content so re-seeding pushes changes
            _post(f"/api/v1/functions/id/{function_id}/update", payload, token)
            print(f"updated {function_id}")
        else:
            raise
    # Ensure the function ends up active (toggle flips state; flip back if it went inactive).
    _, body = _post(f"/api/v1/functions/id/{function_id}/toggle", {}, token)
    if body.get("is_active") is False:
        _, body = _post(f"/api/v1/functions/id/{function_id}/toggle", {}, token)
    print(f"{function_id} is_active:", body.get("is_active"))


def main():
    wait_for_health()
    token = get_token()
    for function_id, name, pipe_path, description in FUNCTIONS:
        register(token, function_id, name, pipe_path, description)
    print("SEED OK")


if __name__ == "__main__":
    main()
