"""The GPU stage on Modal: weights and outputs on the Volume "crystal-vol", one model per GPU call.

    modal run modal_app.py::download_weights                          # CPU only: all weights + WikiText
    modal run modal_app.py::preflight                                 # L40S, Qwen2.5-0.5B pipeline check
    modal run --detach modal_app.py::full_run --models llama31_8b    # one model per call
    modal run modal_app.py::spend                                     # money so far, per-step timings
    modal run --detach modal_app.py::full_run --models qwen25_7b
    modal run --detach modal_app.py::full_run --models gemma2_9b
    modal run modal_app.py::finalize                                  # CPU only: cross-model analysis + archive
    modal volume get crystal-vol archive/ .                           # fetch the archives

Everything the run writes lives on the Volume (HF_HOME, acts/, results/, lenses/, the WikiText
cache), so a rerun of the same command resumes: scripts/gpu_run.sh skips each step whose
outputs are complete. The Volume is committed after every finished step, every 10 minutes and
at exit. HF_TOKEN comes from the Modal secret "huggingface" and is never printed or written.

Money: every call writes its estimated cost to spend.tsv on the Volume while it runs. full_run
starts only if the budget left covers it, and stops itself (resumably) at the smaller of the
model's ceiling and the budget left. Run one call at a time: two calls writing the Volume at
once can overwrite each other's commits.

GPU calls run only steps that need the GPU (CPU_STEPS=0); the CPU-only analysis that
gpu_run.sh would otherwise run with the GPU idle (aggregate, split-half, reliability, primary
metric, stats) runs in `finalize` on a CPU container, after all three models.
"""

from __future__ import annotations

import datetime as dt
import os
import shutil
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path

import modal

# ---- settings ---------------------------------------------------------------------------
GPU = "H100"  # full_run; "A100-80GB" and "L40S" also work (see GPU_USD_PER_HOUR)
PREFLIGHT_GPU = "L40S"  # preflight.py fails below 24 GiB; L4 / A10G report < 24 GiB, L40S is the cheapest above
MODELS = ("llama31_8b", "qwen25_7b", "gemma2_9b")
PROXY = "qwen25_05b_proxy"
# Forward batch per model on an 80 GB GPU. Faster, but not bit-identical to the models.yaml
# sizes (16, 16, 8): see the BATCH notes in the commit / README. "" keeps models.yaml.
BATCH = "llama31_8b=64 qwen25_7b=64 gemma2_9b=64"

# Budget. GPU prices are Modal's Dec 2026 list prices; the CPU and memory rates are assumptions
# ($0.0000131 per core-second, $0.00000222 per GiB-second). Costs are estimates from wall time.
BUDGET_USD = 11.40
RESERVE_USD = 0.30  # kept back for finalize and rounding
GPU_USD_PER_HOUR = {"H100": 4.29, "A100-80GB": 2.69, "L40S": 1.99}
CPU_USD_PER_CORE_HOUR = 0.0472
MEM_USD_PER_GIB_HOUR = 0.0080
STARTUP_S = 90  # billed container start before the function body runs (image load, CUDA init)
# Per-call ceiling for full_run, about 1.25x the upper end of each model's estimate: a slower
# run than that stops and resumes on the next call, after you have seen why
CEILING_USD = {"llama31_8b": 3.20, "qwen25_7b": 3.00, "gemma2_9b": 5.00}
STALL_MINUTES = 30  # no output for this long = hung: stop instead of billing until the 24 h timeout
COMMIT_EVERY_S = 600  # also commit the Volume this often, so a lost container loses at most 10 min of shards
# Same patterns as the download step in scripts/gpu_run.sh, so that step finds everything cached
WEIGHT_PATTERNS = ["*.json", "*.safetensors", "*.model"]

# container sizes: (cores, GiB used for the cost estimate)
FULL_CPU, FULL_MEM_GIB = 2.0, 16  # memory: 8 GiB reserved, up to 32 GiB at peaks (see full_run_job)
PREFLIGHT_CPU, PREFLIGHT_MEM_GIB = 2.0, 8
DOWNLOAD_CPU, DOWNLOAD_MEM_GIB = 2.0, 4
FINALIZE_CPU, FINALIZE_MEM_GIB = 2.0, 16

REPO = Path(__file__).resolve().parent
ROOT = Path("/root/SANSKRITI")  # the repo inside the container
VOL = Path("/vol")
# repo path -> Volume directory: every output and cache of the run
ON_VOLUME = {"acts": "acts", "results": "results", "lenses": "lenses", "data/raw": "data_raw"}
ARCHIVE_DIR = VOL / "archive"
LEDGER = "spend.tsv"  # on the Volume: one line per call, updated while it runs


def usd_per_hour(gpu: str | None, cpu: float, mem_gib: float) -> float:
    return (GPU_USD_PER_HOUR[gpu] if gpu else 0.0) + cpu * CPU_USD_PER_CORE_HOUR + mem_gib * MEM_USD_PER_GIB_HOUR


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _git_env() -> dict:
    """Provenance for scripts/package_results.py, which has no .git inside the container."""
    if not modal.is_local():
        return {}
    return {
        "CRYSTAL_GIT_COMMIT": _git("rev-parse", "HEAD") or "unknown",
        "CRYSTAL_GIT_BRANCH": _git("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
        "CRYSTAL_GIT_DIRTY": "1" if _git("status", "--porcelain", "--untracked-files=no") else "0",
    }


image = (
    modal.Image.debian_slim(python_version="3.13")
    # requirements.txt as pinned, including torch==2.7.1+cu128 from the PyTorch index
    .pip_install_from_requirements(
        str(REPO / "requirements.txt"), extra_index_url="https://download.pytorch.org/whl/cu128"
    )
    # gpu_run.sh calls .venv/bin/python: point it at the image's interpreter, which has the pins
    .run_commands(f'mkdir -p {ROOT}/.venv/bin && ln -s "$(command -v python)" {ROOT}/.venv/bin/python')
    .env({"HF_HOME": str(VOL / "hf"), "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", **_git_env()})
    .add_local_dir(
        REPO,
        str(ROOT),
        copy=True,
        ignore=[
            ".git",
            ".venv",
            "**/__pycache__",
            ".pytest_cache",
            ".ruff_cache",
            "acts",
            "models",
            "data/raw",
            "data/cache",
            "paper",
            "lenses/*.pt",
            "results_*.tar.gz",
        ],
    )
)

app = modal.App("crystal-gpu-run", image=image)
vol = modal.Volume.from_name("crystal-vol", create_if_missing=False)
hf_secret = modal.Secret.from_name("huggingface")


# ---- spend ledger -------------------------------------------------------------------------
_CALL: dict = {}


def _start_call(fn: str, usd_h: float) -> None:
    now = dt.datetime.now(dt.timezone.utc)
    _CALL.update(id=uuid.uuid4().hex[:8], fn=fn, usd_h=usd_h, t0=time.time(), start=now.strftime("%Y-%m-%dT%H:%M:%SZ"))
    _record_spend()


def _record_spend() -> None:
    """Write this call's line of spend.tsv (wall time since start + STARTUP_S, at its hourly rate)."""
    if not _CALL:
        return
    s = time.time() - _CALL["t0"] + STARTUP_S
    line = f"{_CALL['id']}\t{_CALL['fn']}\t{_CALL['start']}\t{s:.0f}\t{s / 3600 * _CALL['usd_h']:.3f}\n"
    p = VOL / LEDGER
    lines = p.read_text().splitlines(keepends=True) if p.exists() else ["call\tfunction\tstart_utc\tseconds\tusd\n"]
    lines = [x for x in lines if not x.startswith(_CALL["id"] + "\t")] + [line]
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(lines))
    os.replace(tmp, p)


def _ledger_lines() -> list[list[str]]:
    """spend.tsv read from the Volume (local side), without its header; [] before the first call."""
    try:
        data = b"".join(vol.read_file(LEDGER)).decode()
    except modal.exception.NotFoundError:
        return []
    return [x.split("\t") for x in data.splitlines()[1:] if x.strip()]


def billed_usd(rows: list[list[str]] | None = None) -> float:
    """Modal's own billed cost for this app (every resource, egress included) since the first
    ledger entry, from `modal billing report`. It lags by up to an hour; 0.0 if unavailable."""
    import json
    import sys

    rows = _ledger_lines() if rows is None else rows
    if not rows:
        return 0.0
    start = min(r[2] for r in rows)[:10]
    # an explicit end: with the default ('now') the report comes back empty
    end = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=1)).strftime("%Y-%m-%d")
    modal_cli = str(Path(sys.executable).with_name("modal"))
    try:
        out = subprocess.run(
            [modal_cli, "billing", "report", "--start", start, "--end", end, "-r", "h", "--json"],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        ).stdout
        return sum(float(r["cost"]) for r in json.loads(out) if r.get("description") == app.name)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return 0.0


def spent_usd() -> float:
    """The larger of the ledger (current to the last commit) and Modal's bill (exact, but lagging)."""
    rows = _ledger_lines()
    return max(sum(float(x[4]) for x in rows), billed_usd(rows))


# ---- helpers (run in the container) ------------------------------------------------------
def _link_volume() -> None:
    """Make acts/, results/, lenses/ and data/raw/ symlinks into the Volume; the files the repo
    tracks there (results/ingest.py, pilot tables) are copied in first."""
    for rel, name in ON_VOLUME.items():
        src, dst = ROOT / rel, VOL / name
        dst.mkdir(parents=True, exist_ok=True)
        if src.is_symlink():
            continue
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
            shutil.rmtree(src)
        src.parent.mkdir(parents=True, exist_ok=True)
        src.symlink_to(dst)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)


def _commit(why: str) -> None:
    """Record spend and commit the Volume. A failure is logged, never raised: it must not stop
    the loop that watches a paid run (the next commit, or the one at exit, retries)."""
    t0 = time.time()
    try:
        _record_spend()
        vol.commit()
        print(f"[modal] volume committed ({why}, {time.time() - t0:.0f}s)", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[modal] volume commit failed ({why}): {type(e).__name__}: {e}", flush=True)


def _stop(proc: subprocess.Popen) -> None:
    """SIGTERM the whole process group (bash and its python step), SIGKILL after 60 s."""
    for sig, wait in ((signal.SIGTERM, 60), (signal.SIGKILL, 30)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def _run_and_commit(cmd: list[str], env: dict, max_seconds: float | None = None) -> int:
    """Run cmd in the repo with its output streamed, committing the Volume after every step
    gpu_run.sh logs as finished, every COMMIT_EVERY_S seconds, and at the end. Stops the run if
    it prints nothing for STALL_MINUTES or runs longer than max_seconds."""
    log = ROOT / "results" / "gpu_run_log.tsv"

    def n_steps() -> int:
        try:
            with open(log) as f:
                return sum(1 for _ in f)
        except OSError:
            return 0

    proc = subprocess.Popen(
        cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
    )
    last_out = [time.time()]

    def pump():
        for line in proc.stdout:
            last_out[0] = time.time()
            print(line, end="", flush=True)

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    t0 = last_commit = time.time()
    seen = n_steps()
    stopped = ""
    while proc.poll() is None:
        time.sleep(10)
        n = n_steps()
        if n != seen:
            seen = n
            _commit("step finished")
            last_commit = time.time()
        elif time.time() - last_commit > COMMIT_EVERY_S:
            _commit("periodic")
            last_commit = time.time()
        if time.time() - last_out[0] > STALL_MINUTES * 60:
            stopped = f"no output for {STALL_MINUTES} min"
        elif max_seconds is not None and time.time() - t0 > max_seconds:
            stopped = f"spending limit for this call reached after {max_seconds / 60:.0f} min"
        if stopped:
            print(f"[modal] stopping the run: {stopped}. Rerun the same command to resume.", flush=True)
            _stop(proc)
            break
    reader.join(timeout=30)
    _commit("end of run")
    rc = proc.wait()
    print(f"[modal] exit code {rc} after {(time.time() - t0) / 60:.1f} min", flush=True)
    return 1 if stopped else rc


def _env(**extra: str) -> dict:
    return {**os.environ, **extra}


def _stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")


# ---- remote functions ---------------------------------------------------------------------
@app.function(
    volumes={VOL: vol},
    secrets=[hf_secret],
    cpu=DOWNLOAD_CPU,
    memory=DOWNLOAD_MEM_GIB * 1024,
    timeout=4 * 3600,
    max_containers=1,
)
def download_weights_job():
    """CPU only: every model the run and the preflight load, and WikiText-103 for the tuned lens."""
    import sys

    from huggingface_hub import snapshot_download

    _link_volume()
    _start_call("download_weights", usd_per_hour(None, DOWNLOAD_CPU, DOWNLOAD_MEM_GIB))
    sys.path.insert(0, str(ROOT))
    from crystal.io import model_config

    for key in (*MODELS, PROXY):
        repo = model_config(key)["id"]
        t0 = time.time()
        path = Path(snapshot_download(repo, allow_patterns=WEIGHT_PATTERNS))
        gb = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9
        print(f"{key}: {repo} {gb:.1f} GB in HF cache ({time.time() - t0:.0f}s)", flush=True)
        _commit(key)

    # the same call as run/tune_lens.py text_batches (cache_dir resolves to data/raw/hf, on the Volume)
    from datasets import load_dataset

    for split in ("train", "validation"):
        ds = load_dataset(
            "Salesforce/wikitext", "wikitext-103-raw-v1", split=split, cache_dir=str(ROOT / "data/raw/hf")
        )
        print(f"wikitext-103 {split}: {len(ds)} rows", flush=True)
    _commit("wikitext")


@app.function(
    gpu=PREFLIGHT_GPU,
    volumes={VOL: vol},
    secrets=[hf_secret],
    cpu=PREFLIGHT_CPU,
    memory=PREFLIGHT_MEM_GIB * 1024,
    timeout=3600,
    scaledown_window=2,
    max_containers=1,
)
def preflight_job() -> int:
    """scripts/preflight.py on the proxy. --skip-disk: every large file goes to the Volume, which
    has no fixed size, so the free-space check on the container disk does not apply here."""
    _link_volume()
    _start_call("preflight", usd_per_hour(PREFLIGHT_GPU, PREFLIGHT_CPU, PREFLIGHT_MEM_GIB))
    subprocess.run(["df", "-h", "/", str(VOL)], check=False)
    return _run_and_commit([".venv/bin/python", "scripts/preflight.py", "--skip-disk"], _env())


@app.function(
    gpu=GPU,
    volumes={VOL: vol},
    secrets=[hf_secret],
    cpu=FULL_CPU,
    # 8 GiB reserved, up to 32 GiB used while a model is read into RAM before it moves to the GPU
    # (gemma2_9b: ~19 GB in bf16) and while depth tables concatenate one order's activations
    # (load_acts holds the shards and their concatenation, ~12 GB for gemma2_9b)
    memory=(8192, 32768),
    timeout=86400,
    scaledown_window=2,
    max_containers=1,
)
def full_run_job(model: str, max_usd: float) -> int:
    _link_volume()
    usd_h = usd_per_hour(GPU, FULL_CPU, FULL_MEM_GIB)
    _start_call(f"full_run {model}", usd_h)
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    print(f"[modal] nvidia-smi: {smi}", flush=True)
    try:
        driver_major = int(smi.split(",")[1].strip().split(".")[0])
    except (IndexError, ValueError):
        driver_major = 0
    if driver_major < 570:  # torch 2.7.1+cu128 needs driver 570+
        print(f"[modal] GPU driver below 570 ({smi!r}): stopping before any work", flush=True)
        _commit("driver check")
        return 3
    max_s = max_usd / usd_h * 3600 - STARTUP_S
    print(f"[modal] {model} on {GPU}: stops itself after {max_s / 60:.0f} min (${max_usd:.2f})", flush=True)
    env = _env(
        MODELS=model,
        ARCHIVE="1",
        SKIP_SETUP="1",
        CPU_STEPS="0",
        BATCH=BATCH,
        ARCHIVE_NAME=str(ARCHIVE_DIR / f"results_{_stamp()}_{model}.tar.gz"),
        # every file is on the Volume after download_weights: a cache miss fails fast instead of
        # downloading at GPU prices
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
    )
    return _run_and_commit(["bash", "scripts/gpu_run.sh"], env, max_seconds=max_s)


@app.function(
    volumes={VOL: vol},  # no secret: nothing here needs the token
    cpu=FINALIZE_CPU,
    memory=FINALIZE_MEM_GIB * 1024,
    timeout=6 * 3600,
    max_containers=1,
)
def finalize_job() -> int:
    """CPU only, after all three models: aggregate, split-half, reliability, primary metric,
    stats, and the final archive."""
    _link_volume()
    _start_call("finalize", usd_per_hour(None, FINALIZE_CPU, FINALIZE_MEM_GIB))
    env = _env(
        MODELS=" ".join(MODELS),
        ARCHIVE="1",
        SKIP_SETUP="1",
        GPU_STEPS="0",
        ARCHIVE_NAME=str(ARCHIVE_DIR / f"results_{_stamp()}_final.tar.gz"),
        HF_HUB_OFFLINE="1",
    )
    return _run_and_commit(["bash", "scripts/gpu_run.sh"], env)


# ---- local entrypoints: `modal run modal_app.py::<name>` ----------------------------------
@app.local_entrypoint()
def download_weights():
    download_weights_job.remote()


@app.local_entrypoint()
def preflight():
    left = BUDGET_USD - spent_usd()
    print(f"budget left before preflight: ${left:.2f}")
    rc = preflight_job.remote()
    print("preflight exit code", rc)


@app.local_entrypoint()
def full_run(models: str, max_usd: float = 0.0):
    """One model per call: --models llama31_8b | qwen25_7b | gemma2_9b. The call stops itself at
    min(the model's ceiling, budget left - reserve); --max-usd sets the limit explicitly instead."""
    keys = models.split()
    if len(keys) != 1 or keys[0] not in MODELS:
        raise SystemExit(f"--models takes exactly one of {MODELS} (one model per GPU call), got {models!r}")
    m = keys[0]
    spent = spent_usd()
    left = BUDGET_USD - spent - RESERVE_USD
    cap = max_usd if max_usd > 0 else min(CEILING_USD[m], left)
    print(f"spent so far ${spent:.2f} of ${BUDGET_USD:.2f}; this call may spend up to ${cap:.2f}")
    if cap < 0.50:
        raise SystemExit("not enough budget left for a GPU call; nothing started (see `modal run modal_app.py::spend`)")
    rc = full_run_job.remote(m, cap)
    print(f"{m}: exit code {rc}; spent so far ${spent_usd():.2f}")


@app.local_entrypoint()
def finalize():
    rc = finalize_job.remote()
    print("finalize exit code", rc)


@app.local_entrypoint()
def spend():
    """No container: the cost ledger and per-step durations, read from the Volume."""
    rows = _ledger_lines()
    for r in rows:
        print(f"{r[1]:<24} {r[2]}  {int(r[3]) / 60:6.1f} min  ${float(r[4]):.2f}")
    total = sum(float(r[4]) for r in rows)
    billed = billed_usd(rows)
    left = BUDGET_USD - max(total, billed)
    print(f"ledger ${total:.2f}, Modal bill ${billed:.2f} (lags up to 1 h); left ${left:.2f} of ${BUDGET_USD:.2f}")
    try:
        log = b"".join(vol.read_file("results/gpu_run_log.tsv")).decode()
    except modal.exception.NotFoundError:
        return
    per = {}
    for line in log.splitlines()[1:]:
        _, model, step, sec = line.split("\t")
        per.setdefault(model, []).append((step, int(sec)))
    for model, steps in per.items():
        print(f"\n{model}: {sum(s for _, s in steps) / 60:.1f} min in logged steps")
        for step, sec in steps:
            print(f"  {step:<40} {sec / 60:6.1f} min")
