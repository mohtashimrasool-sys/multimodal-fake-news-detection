"""Run with python smoke_test.py. Uses isolated storage and the real checkpoint."""
import base64
import http.client
import io
import json
import os
from pathlib import Path
import secrets
import socket
import tempfile
import threading
import time
from unittest.mock import patch

import torch
import uvicorn
from PIL import Image

os.environ["FND_SECRET"] = secrets.token_hex(32)
import main
import db


def request(path, status=200, token="", body=None, method=None):
    headers = {}
    if token:
        headers["Authorization"] = "Bearer " + token
    if isinstance(body, dict):
        body = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    elif body:
        headers["Content-Type"] = "multipart/form-data; boundary=test123"
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    client.request(method or ("POST" if body else "GET"), path, body, headers)
    response = client.getresponse()
    data = response.read()
    if path.endswith("/image") and response.status == 200 and data.startswith(b"\x89PNG"):
        assert response.getheader("Content-Type") == "image/png"
    client.close()
    assert response.status == status, (path, response.status, data[:200])
    print(status, path)
    return json.loads(data) if "application/json" in response.getheader("Content-Type","") else data


def form(text, image):
    return (b'--test123\r\nContent-Disposition: form-data; name="text"\r\n\r\n'
            + text.encode() + b'\r\n--test123\r\nContent-Disposition: form-data; name="image"; '
            b'filename="sample.png"\r\n\r\n' + image + b'\r\n--test123--\r\n')


def check():
    from startup_check import check as check_port
    assert check_port(port) == 2
    health = request("/health")
    if os.environ.get("FND_REQUIRE_CALIBRATION") == "1":
        assert health["calibrated_news"]
    assert health["model_loaded"] and health["variant"] == main.config.VARIANT
    for path in ("", "login.html", "signup.html", "history.html", "about.html", "analytics.html", "analytics.js",
                 "style.css", "auth.js", "history.js", "script.js", "logo.svg"):
        assert request("/app/" + path)
    user = dict(name="Tester", email="first@example.org", password="test1234")
    request("/signup", 201, body=user)
    request("/signup", 409, body=user)
    request("/login", 401, body=dict(user,password="wrong"))
    a = request("/login", body=user)["token"]
    b = request("/signup", 201, body=dict(user,email="second@example.org"))["token"]
    request("/me", token=a)
    request("/fact-check", 401, body={"query": "two keywords"})
    request("/fact-check", 400, a, {"query": "  "})
    request("/fact-check", 400, a, {"query": "two keywords", "source": "example.org"})
    with patch("factcheck.download", side_effect=TimeoutError):
        assert request("/fact-check", 200, a, {"query": "two keywords"})["status"] == "unavailable"
    request("/history", 401)
    request("/analytics",401)
    assert request("/analytics",token=a)["total"] == 0
    buf = io.BytesIO()
    Image.new("RGB",(300,200),"blue").save(buf,"PNG")
    png = buf.getvalue()
    request("/predict", 401, body=form("test",png))
    for data in (form(" ",png), form("a"*2001,png), form("test",b"bad")):
        request("/predict",400,a,data)
    request("/predict",413,a,form("test",b"x"*(10485760+1)))
    for text, truncated in [("city park",False),("city "*90,True)]:
        result = request("/predict",200,a,form(text,png))
        assert result["history_saved"] and result["text_truncated"] == truncated
        assert result["low_confidence"] == (result["confidence"] < result["warning_threshold"])
        probs = result["class_probabilities"]
        assert len(probs)==6 and abs(sum(probs.values())-1)<0.001
        assert max(probs.values())==result["confidence"]==probs[result["class_name"]]
    stats = request("/analytics?days=7",token=a)
    assert stats["total"] == sum(stats["counts"]) == sum(stats["daily"].values()) == 2
    assert 0 <= stats["average"] <= 1
    assert request("/analytics",token=b)["total"] == 0
    first = request("/history?limit=1",token=a)
    assert first["next_before"]==2 and first["items"][0]["text_truncated"]
    last = request("/history?limit=1&before=2",token=a)
    assert last["next_before"] is None and not last["items"][0]["text_truncated"]
    assert not request("/history",token=b)["items"]
    assert request("/history/1/image",token=a)==png
    request("/history/1/image",404,b)
    with patch.object(db,"save_analysis",side_effect=RuntimeError("test")), patch.object(main.logger,"exception"):
        assert not request("/predict",200,a,form("test",png))["history_saved"]
    assert len(list(main.UPLOAD_DIR.iterdir()))==len(db.list_history(1))==2
    plain = request("/predict",200,b,form("city park",png).replace(b"sample.png", b"sample.jpg"))
    assert request("/history/3/image",token=b) == png
    fields = b'--test123\r\nContent-Disposition: form-data; name="explain_result"\r\n\r\ntrue\r\n'
    prefix = "Breaking: " if health["variant"] == "clip_ensemble" else ""
    annotated = request("/predict",200,b,fields + form(prefix + "city park",png))
    assert annotated["ignored_prefix"] == prefix.strip()
    saved = request("/history",token=b)["items"][0]
    assert saved["text"] == prefix + "city park" and saved["ignored_prefix"] == prefix.strip()
    assert annotated["class_probabilities"] == plain["class_probabilities"]
    assert annotated["variant"] == health["variant"]
    assert request("/history",token=b)["items"][0]["variant"] == health["variant"]
    info = annotated["explanation"]
    assert [t["word"] for t in info["tokens"]] == ["city","park"]
    assert all(abs(t["delta_pp"]) <= 100 for t in info["tokens"])
    if health["variant"] == "clip_ensemble":
        # Independently re-run each word deletion and allow for rounded API scores.
        predictor = main.app.state.predictor
        for token, remaining in zip(info["tokens"], ["park", "city"]):
            reduced = predictor.predict(remaining, png)
            score = reduced["class_probabilities"][plain["class_name"]]
            assert abs(token["delta_pp"] - 100*(plain["confidence"]-score)) < .011
        single = predictor.predict("city", png, explain_result=True)
        assert len(single["explanation"]["tokens"]) == 1
        assert predictor.predict("city park", png)["class_probabilities"] == plain["class_probabilities"]
    with Image.open(io.BytesIO(base64.b64decode(info["overlay"].split(",")[1]))) as overlay:
        assert overlay.size == (224,224)
        overlay.verify()
    assert request("/analytics",token=a)["total"] == 2
    request("/history",401,method="DELETE")
    request("/history/1",401,method="DELETE")
    request("/history/1",404,b,method="DELETE")
    assert request("/history/1/image",token=a) == png
    assert request("/history/1",200,a,method="DELETE") == {"deleted":1,"image_cleanup_failures":0}
    request("/history/1/image",404,a)
    request("/history/1",404,a,method="DELETE")
    assert request("/analytics",token=a)["total"] == 1
    assert len(list(main.UPLOAD_DIR.iterdir())) == 3
    assert request("/history",200,b,method="DELETE")["deleted"] == 2
    assert request("/history",200,b,method="DELETE")["deleted"] == 0
    assert request("/history",token=b)["items"] == []
    assert request("/analytics",token=b)["total"] == 0
    assert request("/history/2/image",token=a) == png
    assert len(list(main.UPLOAD_DIR.iterdir())) == 1
    with db.get_db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM results").fetchone()[0] == 1


if __name__ == "__main__":
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as folder, socket.socket() as sock:
        db.DB_PATH = Path(folder)/"test.db"
        main.UPLOAD_DIR = Path(folder)/"uploads"
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(main.app,log_level="warning"))
        worker = threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
        worker.start()
        try:
            deadline = time.monotonic()+120
            while not server.started:
                if not worker.is_alive() or time.monotonic()>deadline:
                    raise RuntimeError("Test startup failed")
                time.sleep(0.1)
            check()
        finally:
            server.should_exit = True
            worker.join(15)
    print("All smoke tests passed.")
