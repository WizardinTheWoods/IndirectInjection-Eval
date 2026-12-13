"""Modal trigger app for the TaskTracker experiments (docs/TaskTracker_Spec.md).

Deploy once from a machine with the Modal CLI:   modal deploy modal_app/ii_eval_app.py
After that, everything is driven over HTTPS (the web endpoint below), so the
deploying machine is not needed again. Each job clones this repo at the
requested git ref and runs one script from scripts/, so code changes only
need a git push, not a redeploy.

Modal resources used
  Volume  ii-eval      persistent storage, mounted at /vol (outputs, logs, HF cache)
  Secret  ii-hf        HF_TOKEN=<Hugging Face read token>
  Secret  ii-trigger   TRIGGER_KEY=<random string>; every request must send
                       "Authorization: Bearer <TRIGGER_KEY>"

HTTP API (all routes need the bearer key)
  POST /run      {"script": "x.py", "args": [...], "hw": "cpu|l4|l40s", "ref": "<branch>"}
                 -> {"call_id", "job_id"}; log at /vol/logs/<job_id>.log
  GET  /status/<call_id>  -> {"state": "running"} or {"state": "done", "result": {...}}
  POST /cancel/<call_id>
  GET  /ls?path=<dir under /vol>
  GET  /file?path=<file under /vol>   (streams the file)
"""
import hmac
import os
import re
import subprocess
import threading
import time

import modal

REPO = "https://github.com/WizardinTheWoods/IndirectInjection-Eval.git"
DEFAULT_REF = "claude/ecstatic-keller-y1bij4"
VOL_PATH = "/vol"

app = modal.App("ii-eval")
vol = modal.Volume.from_name("ii-eval", create_if_missing=True)
hf_secret = modal.Secret.from_name("ii-hf")
trigger_secret = modal.Secret.from_name("ii-trigger")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch", "transformers", "accelerate", "safetensors", "scikit-learn",
        "pandas", "pyarrow", "numpy", "huggingface_hub", "matplotlib",
        "flash-linear-attention", "fastapi[standard]",
    )
    .env({"HF_HOME": f"{VOL_PATH}/hf_cache", "VOL": VOL_PATH})
)

JOB_KW = dict(image=image, volumes={VOL_PATH: vol}, secrets=[hf_secret], timeout=24 * 3600)


def _run(job_id, script, args, ref):
    """Clone the repo at ref and run scripts/<script> with args; log to the Volume."""
    os.makedirs(f"{VOL_PATH}/logs", exist_ok=True)
    log_path = f"{VOL_PATH}/logs/{job_id}.log"
    import tempfile
    repo = tempfile.mkdtemp(prefix="repo-")  # warm containers are reused: never clone into a fixed path
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", ref, REPO, repo], check=True)
    commit = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    done = threading.Event()

    def committer():  # make the log and partial outputs visible to other containers
        while not done.wait(60):
            try:
                vol.commit()
            except Exception:
                pass

    threading.Thread(target=committer, daemon=True).start()
    t0 = time.time()
    with open(log_path, "a") as log:
        log.write(f"# job {job_id} script={script} args={args} ref={ref} commit={commit}\n")
        log.flush()
        p = subprocess.run(["python", f"scripts/{script}", *args], cwd=repo, stdout=log, stderr=subprocess.STDOUT)
    done.set()
    vol.commit()
    with open(log_path) as f:
        tail = f.readlines()[-20:]
    return {"job_id": job_id, "exit_code": p.returncode, "commit": commit,
            "seconds": round(time.time() - t0), "log_tail": "".join(tail)}


@app.function(cpu=8, memory=32768, **JOB_KW)
def run_cpu(job_id, script, args, ref):
    return _run(job_id, script, args, ref)


@app.function(gpu="L4", cpu=4, memory=32768, **JOB_KW)
def run_l4(job_id, script, args, ref):
    return _run(job_id, script, args, ref)


@app.function(gpu="L40S", cpu=8, memory=65536, **JOB_KW)
def run_l40s(job_id, script, args, ref):
    return _run(job_id, script, args, ref)


RUNNERS = {"cpu": run_cpu, "l4": run_l4, "l40s": run_l40s}
SCRIPT_RE = re.compile(r"^[A-Za-z0-9_\-]+\.py$")
REF_RE = re.compile(r"^[A-Za-z0-9_\-./]+$")


@app.function(image=image, volumes={VOL_PATH: vol}, secrets=[trigger_secret])
@modal.asgi_app()
def api():
    from fastapi import Body, FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse

    web = FastAPI()
    key = os.environ["TRIGGER_KEY"]

    @web.middleware("http")
    async def auth(request: Request, call_next):
        got = request.headers.get("authorization", "")
        if not hmac.compare_digest(got, f"Bearer {key}"):
            from fastapi.responses import JSONResponse
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)

    def safe(path):
        full = os.path.normpath(os.path.join(VOL_PATH, path.lstrip("/")))  # normpath: /vol may be a symlink
        if not (full == VOL_PATH or full.startswith(VOL_PATH + "/")):
            raise HTTPException(400, "path outside volume")
        return full

    @web.post("/run")
    def run(body: dict = Body(...)):
        script, args = body.get("script", ""), [str(a) for a in body.get("args", [])]
        hw, ref = body.get("hw", "cpu"), body.get("ref", DEFAULT_REF)
        if not SCRIPT_RE.match(script) or hw not in RUNNERS or not REF_RE.match(ref):
            raise HTTPException(400, "bad script, hw or ref")
        import uuid
        job_id = time.strftime("%Y%m%d-%H%M%S-") + script[:-3] + "-" + uuid.uuid4().hex[:6]  # unique per job
        call = RUNNERS[hw].spawn(job_id, script, args, ref)
        return {"call_id": call.object_id, "job_id": job_id}

    @web.get("/status/{call_id}")
    def status(call_id: str):
        call = modal.FunctionCall.from_id(call_id)
        try:
            return {"state": "done", "result": call.get(timeout=0)}
        except TimeoutError:
            return {"state": "running"}
        except Exception as e:
            return {"state": "failed", "error": f"{type(e).__name__}: {e}"}

    @web.post("/cancel/{call_id}")
    def cancel(call_id: str):
        modal.FunctionCall.from_id(call_id).cancel()
        return {"cancelled": call_id}

    @web.get("/ls")
    def ls(path: str = ""):
        vol.reload()
        full = safe(path)
        if not os.path.isdir(full):
            raise HTTPException(404, "not a directory")
        return [{"name": n, "dir": os.path.isdir(os.path.join(full, n)),
                 "bytes": os.path.getsize(os.path.join(full, n))} for n in sorted(os.listdir(full))]

    @web.get("/file")
    def file(path: str):
        vol.reload()
        full = safe(path)
        if not os.path.isfile(full):
            raise HTTPException(404, "no such file")
        return FileResponse(full)

    return web
