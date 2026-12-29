"""Launcher preflight. Avoid loading a second model on a busy laptop."""
import http.client
import json
import os
from pathlib import Path


def check(port=8000):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        try:
            connection.connect()
        except ConnectionRefusedError:
            return 0
        connection.request("GET", "/health")
        response = connection.getresponse()
        status = json.loads(response.read(16384))
        desired = os.getenv("FND_MODEL") or Path(__file__).with_name("active_model.txt").read_text().strip()
        if desired == "phase2":
            desired = "clip_ensemble"
        if (response.status == 200 and isinstance(status, dict) and
                status.get("model_loaded") is True and status.get("num_classes") == 6
                and status.get("variant") == desired):
            print(f"An active {desired} server is already running at http://127.0.0.1:{port}/app/")
            return 2
    except (OSError, ValueError, http.client.HTTPException):
        pass
    finally:
        connection.close()
    print(f"Port {port} is occupied or the model is still loading. Check http://127.0.0.1:{port}/health")
    return 1


if __name__ == "__main__":
    raise SystemExit(check())
