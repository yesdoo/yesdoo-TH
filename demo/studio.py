"""Local-only yesdoo TH demo. Run python download.py base before starting."""

import os, sys, hashlib, json, threading, time, traceback
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

ROOT = Path(__file__).resolve().parent
MODEL = ROOT.parent
os.chdir(MODEL)
sys.path.insert(0, str(MODEL))
os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    OMP_NUM_THREADS="4",
    VECLIB_MAXIMUM_THREADS="4",
)
HOST = "127.0.0.1"
PORT = int(os.getenv("YESDOO_PORT", "8765"))
ORIGIN = f"http://{HOST}:{PORT}"
status = {"ready": False, "error": False}
busy = threading.Lock()


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load():
    global infer
    try:
        from adapter import init, apply, scale, wav, Encoder
        from gate import THRESHOLD, features, probabilities, gate_weights
        from beam5 import decode5
        from decoding import decode
        from evaluate import pieces
        from index_fit import folder
        from download import M
        import torch

        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        spec = read(MODEL / "selection.json")
        d = MODEL / "evidence/gate-study"
        lock = read(d / "lock.json")
        if (
            sha(folder(M) / "model.safetensors")
            != "140cd6849cea900970d4e355edb45625f2e8e289378328ae46e4a3f50ad61b94"
        ):
            raise ValueError("base")
        for f, h in [
            (MODEL / "adapter.safetensors", spec["sha256"]),
            (d / "gate.safetensors", lock["digest"]),
            (MODEL / "gate.py", lock["code"]),
            (MODEL / "evidence/lock.json", lock["primary_lock"]),
        ]:
            if sha(f) != h:
                raise ValueError(f.name)
        m, t = init()
        apply(m, MODEL / "adapter.safetensors")
        bank = gate_weights(d / "gate.safetensors")
        enc = Encoder(m)

        @torch.no_grad()
        def run(raw, b, mode):
            x = wav(raw)
            if len(x) > 16000 * 180:
                raise ValueError("audio length")
            if abs(x).max() < 0.0005:
                raise ValueError("silent")
            start = time.perf_counter()
            it = pieces(x)
            h = enc([next(it)])
            p = probabilities(features(h), bank)
            use = bool((p >= THRESHOLD).item()) if mode == "auto" else mode == "always"
            scale(m, spec["strength"] if use else 0.0)
            fn = decode5 if b == 5 else decode
            y = [fn(m, t, h)[0]]
            for w in it:
                y.append(fn(m, t, enc([w]))[0])
            return dict(
                text="".join(y).strip(),
                active=use,
                score=float(p.item()),
                seconds=round(time.perf_counter() - start, 2),
                duration=round(len(x) / 16000, 2),
                beams=b,
            )

        infer = run
        status["ready"] = True
        print("READY", ORIGIN, flush=True)
    except Exception:
        status["error"] = True
        traceback.print_exc()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, value, kind="application/json; charset=utf-8", code=200):
        body = (
            value
            if isinstance(value, bytes)
            else json.dumps(value, ensure_ascii=False).encode()
        )
        self.send_response(code)
        for k, v in [
            ("Cache-Control", "no-store"),
            ("X-Content-Type-Options", "nosniff"),
            ("X-Frame-Options", "DENY"),
            ("Referrer-Policy", "no-referrer"),
            (
                "Content-Security-Policy",
                "default-src 'self'; connect-src 'self'; media-src 'self' blob:; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
            ),
            ("Content-Type", kind),
            ("Content-Length", str(len(body))),
        ]:
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if self.headers.get("Host") != f"{HOST}:{PORT}":
            return self.send({}, code=403)
        if self.path == "/":
            return self.send(
                (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8"
            )
        if self.path == "/status":
            return self.send(dict(status, busy=busy.locked(), app="yesdoo-TH"))
        return self.send({}, code=404)

    def do_POST(self):
        if (
            self.headers.get("Origin") != ORIGIN
            or self.headers.get("Host") != ORIGIN[7:]
            or self.headers.get("X-Voice-Lab") != "1"
        ):
            return self.send({}, code=403)
        if self.path == "/quit" and not busy.locked():
            self.send({"ok": True})
            threading.Thread(target=self.server.shutdown).start()
            return
        if self.path not in ["/decode/5", "/decode/1"]:
            return self.send({}, code=404)
        if not status["ready"]:
            return self.send({"error": "รอให้โมเดลพร้อมก่อนครับ"}, code=503)
        sz = self.headers.get("Content-Length", "")
        if not sz.isdecimal() or not 44 <= int(sz) <= 5800000:
            return self.send({"error": "เลือกเสียงไม่เกิน 3 นาที"}, code=413)
        if not busy.acquire(False):
            return self.send({"error": "กำลังถอดเสียงอีกคลิปอยู่"}, code=409)
        try:
            self.connection.settimeout(30)
            raw = self.rfile.read(int(sz))
            if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
                raise ValueError("wav")
            mode = self.headers.get("X-Mode", "auto")
            if mode not in ("auto", "base", "always"):
                raise ValueError("mode")
            self.send(infer(raw, int(self.path[-1]), mode))
        except Exception as err:
            print("audio error", type(err).__name__, flush=True)
            self.send({"error": "ตรวจไม่พบเสียงที่อ่านได้ ลองอัดใหม่หรือใช้ไฟล์ WAV"}, code=422)
        finally:
            busy.release()


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print("Open", ORIGIN, "in a local browser", flush=True)
    threading.Thread(target=load, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
