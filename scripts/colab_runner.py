#@title Set up the HYDROSIGHT runner
GPU_DETECTION = False #@param {type:"boolean"}
PARALLEL_RF_FOLDS = False #@param {type:"boolean"}

if "_hydrosight_stop" in globals():
    _hydrosight_stop()

import base64
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from google.colab import userdata
from IPython.display import display


def show_output(data):
    html = data.get("text/html", "")
    if "<table" in html.lower():
        style = """<style>
        .hydro-table {overflow:auto; max-height:430px; margin:6px 0 12px}
        .hydro-table table {border:0; border-collapse:separate; border-spacing:0;
                            font:13px/1.4 system-ui; font-variant-numeric:tabular-nums}
        .hydro-table :is(td,th) {padding:5px 10px; border:0; text-align:right;
                                 white-space:nowrap}
        .hydro-table thead {position:sticky; top:0; z-index:1}
        .hydro-table thead th {background:#10566b; color:white}
        .hydro-table tbody tr:nth-child(even) {background:rgba(82,153,183,.12)}
        .hydro-table tbody tr:hover {background:rgba(82,153,183,.25)}
        .hydro-table tr > :first-child {text-align:left}
        </style>"""
        data = {**data, "text/html": f'{style}<div class="hydro-table">{html}</div>'}
    display(data, raw=True)


def secret(name):
    try:
        return userdata.get(name)
    except userdata.TimeoutException:
        return userdata.get(name)


def checkout():
    home = Path("/content/hydrosight")
    home.mkdir(exist_ok=True)
    branch = "main"
    repo = "https://github.com/cpoiato/HYDROSIGHT.git"
    token = secret("HYDROSIGHT_GITHUB_TOKEN")
    auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_COUNT": "1",
           "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
           "GIT_CONFIG_VALUE_0": f"Authorization: Basic {auth}"}
    remote = subprocess.check_output(
        ["git", "ls-remote", "--exit-code", repo, f"refs/heads/{branch}"], env=env, text=True)
    expected = remote.split()[0]
    if len(expected) != 40 or any(c not in "0123456789abcdef" for c in expected):
        raise RuntimeError("Invalid HYDROSIGHT revision.")
    project = home / expected
    if not project.exists():
        print("Retrieving the HYDROSIGHT branch...")
        subprocess.run(["git", "clone", "--single-branch", "--branch", branch, repo, str(project)],
                       check=True, env=env)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=project, text=True).strip()

    if git("branch", "--show-current") != branch or git("remote", "get-url", "origin") != repo:
        raise RuntimeError("Unexpected HYDROSIGHT checkout.")
    git("diff", "--quiet", "HEAD", "--")
    revision = git("rev-parse", "HEAD")
    if revision != expected:
        raise RuntimeError("HYDROSIGHT revision changed during setup. Run the setup cell again.")
    print("HYDROSIGHT revision:", revision)
    return home, project, revision


def open_store(selection=None):
    from google.colab import drive

    home, project, revision = selection if selection is not None else checkout()
    drive.mount("/content/drive")
    root = Path("/content/drive/MyDrive")
    if not root.is_dir():
        raise RuntimeError("Private Drive unavailable. Reconnect before running.")
    mode = "gpu" if GPU_DETECTION else "cpu"
    lock = hashlib.sha256((project / "uv.lock").read_bytes()).hexdigest()
    # Keep the historical private namespace in one external compatibility module.
    from runpy import run_path
    store = run_path(str(project / "scripts/colab_paths.py"))["results_root"](root) / revision / lock / mode
    store.mkdir(parents=True, exist_ok=True)
    print("Private results:", store)
    return home, project, store


def render(line):
    if line.startswith("HYDROSIGHT_DISPLAY "):
        show_output(json.loads(line.split(" ", 1)[1]))
    else:
        print(line, end="", flush=True)


def save_chunk(folder, name, value):
    temp = folder / (name + ".tmp")
    temp.write_text(json.dumps(value), encoding="utf-8")
    temp.replace(folder / name)


def replay(folder):
    digest = hashlib.sha256()
    for expected, path in enumerate(sorted(folder.glob("cell-*.json")), 1):
        if path.name != f"cell-{expected:05}.json":
            return False
        data = path.read_bytes()
        digest.update(data)
        for line in json.loads(data):
            render(line)
    marker = folder / "complete.json"
    return marker.is_file() and json.loads(marker.read_bytes()) == digest.hexdigest()


TRAINING_NOTEBOOKS = frozenset(range(9, 16))


def prepare_run(number, *, force=False, interactive=False, confirm=False):
    if type(number) is not int or not 1 <= number <= 16:
        raise ValueError("Select a notebook from 1 to 16.")
    if force and number not in TRAINING_NOTEBOOKS:
        raise ValueError("Force retraining is restricted to training notebooks.")
    if number == 15:
        export = store.parents[2] / (
            "87213fe655eb779f25cc671ba2353c148702287f/"
            "a17312de8f6bcf0b61fca3b584f5ea3006690e1412b349aa43a8e5413c22033a/"
            "gpu/14/20261230T024810951369Z/nb14_mlflow_evidence.json")
        if not export.is_file():
            export = store.parents[2] / "nb14_mlflow_evidence.json"
        if not export.is_file():
            raise FileNotFoundError(f"Place the reviewed Notebook 14 export at {store.parents[2] / 'nb14_mlflow_evidence.json'}.")
    review = False
    if number == 16:
        output = store.parents[3] / "nb16-cat-v1"
        review = output.exists()
        if review and not (output / "complete.json").is_file():
            raise RuntimeError("Incomplete final validation; preserve the directory for inspection.")
        if not review and not confirm:
            raise RuntimeError("No saved final validation. Explicit final evaluation authorization is required.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    attempts = store / "interactive" if interactive else store
    attempt = attempts / f"{number:02}" / stamp
    attempt.parent.mkdir(parents=True, exist_ok=True)
    attempt.mkdir()

    tools = home / "uv-0.13.15"
    uv = tools / "bin/uv"
    if not uv.exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target",
                        str(tools), "uv==0.13.15"], check=True)
    venv = home / ("gpu" if GPU_DETECTION else "cpu")
    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(venv),
           "PATH": f"{venv}/bin:{uv.parent}:{os.environ['PATH']}",
           "HYDROSIGHT_GPU_DETECTION": str(int(GPU_DETECTION)),
           "HYDROSIGHT_COLAB_WORKER": "1", "PYTHONNOUSERSITE": "1",
           "MPLBACKEND": "module://matplotlib_inline.backend_inline"}
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "AWS_SESSION_TOKEN"):
        env.pop(key, None)
    print("Checking the isolated environment. The first installation takes longer.")
    command = [str(uv), "sync", "--locked", "--no-dev", "--no-install-project",
               "--python", (project / ".python-version").read_text().strip()]
    if GPU_DETECTION:
        command.extend(["--extra", "gpu-detection"])
    subprocess.run(command, cwd=project, check=True, env=env)
    python = str(venv / "bin/python")
    subprocess.run([str(uv), "pip", "check", "--python", python], check=True, cwd=project, env=env)
    if number == 16:
        env["NB16_OUTPUT"] = str(output)
        env["NB16_CONFIRM_FINAL_EVALUATION"] = str(int(confirm and not review))
    previous = attempt / "previous-cache"
    for key in ("HYDROSIGHT_R2_READ_ACCESS_KEY_ID", "HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY"):
        env.pop(key, None)
        if not review:
            env[key] = secret(key)
    cache = store / "training" / f"{number:02}"
    if force:
        print("Full rerun. Starting with an empty notebook cache.")
        if cache.exists():
            cache.rename(previous)
    cache.mkdir(parents=True, exist_ok=True)
    env["HYDROSIGHT_CANDIDATE_CACHE_DIR"] = str(cache)
    if number == 13:
        env["HYDROSIGHT_PARALLEL_RF_FOLDS"] = str(int(PARALLEL_RF_FOLDS))
    if number == 14:
        env["NB14_EXPORT_PATH"] = str(attempt / "nb14_mlflow_evidence.json")
    if number == 15:
        env["NB14_EXPORT_PATH"] = str(export)
    command = [python, "-u", "scripts/run_colab.py", str(number)]
    return command, env, attempt, previous


def run_notebook(number, *, force=False, confirm=False):
    command, env, attempt, previous = prepare_run(number, force=force, confirm=confirm)
    with subprocess.Popen(command, cwd=project, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as process:
        try:
            digest = hashlib.sha256()
            chunk = []
            count = 0
            for line in process.stdout:
                if line.strip() == "HYDROSIGHT_CELL_END":
                    count += 1
                    name = f"cell-{count:05}.json"
                    save_chunk(attempt, name, chunk)
                    digest.update(json.dumps(chunk).encode())
                    chunk.clear()
                else:
                    for key in ("HYDROSIGHT_R2_READ_ACCESS_KEY_ID", "HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY"):
                        if env.get(key):
                            line = line.replace(env[key], "[redacted]")
                    render(line)
                    chunk.append(line)
        except BaseException:
            process.terminate()
            raise
        if process.wait():
            raise RuntimeError(f"Notebook {number:02} stopped. See the last cell output above.")
    if not count:
        raise RuntimeError("Missing cell checkpoints. Check the HYDROSIGHT revision.")
    save_chunk(attempt, "complete.json", digest.hexdigest())
    if previous.exists():
        import shutil
        try:
            shutil.rmtree(previous)
        except OSError:
            print("New cache active. The previous cache could not be fully removed.")

class DirectSession:
    """A single notebook's editable cells, running in the same worker as 00."""

    def __init__(self, number, selection, *, gpu=False, parallel_rf=False, confirm=False):
        global home, project, store, GPU_DETECTION, PARALLEL_RF_FOLDS
        GPU_DETECTION, PARALLEL_RF_FOLDS = gpu, parallel_rf
        home, project, store = open_store(selection)
        command, env, self.attempt, _ = prepare_run(number, interactive=True, confirm=confirm)
        self.secrets = tuple(env.get(k) for k in (
            "HYDROSIGHT_R2_READ_ACCESS_KEY_ID", "HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY"))
        self.process = subprocess.Popen([*command, "--interactive"], cwd=project, env=env,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, bufsize=1)
        self.count = 0
        try:
            for line in self.process.stdout:
                if line.strip() == "HYDROSIGHT_READY":
                    break
                self.show(line)
            else:
                raise RuntimeError("The isolated notebook worker did not start.")
        except BaseException:
            self.close()
            raise

    def show(self, line):
        for secret_value in self.secrets:
            if secret_value:
                line = line.replace(secret_value, "[redacted]")
        render(line)
        return line

    def run_cell(self, source):
        from uuid import uuid4
        if self.process.poll() is not None:
            raise RuntimeError("The worker stopped. Rerun the first notebook cell.")
        request = uuid4().hex
        chunk = []
        try:
            self.process.stdin.write(json.dumps({"id": request, "source": source}) + "\n")
            self.process.stdin.flush()
            for line in self.process.stdout:
                if line.startswith("HYDROSIGHT_RESULT "):
                    result = json.loads(line.split(" ", 1)[1])
                    if result.get("id") == request:
                        self.count += 1
                        save_chunk(self.attempt, f"cell-{self.count:05}.json", chunk)
                        if not result["ok"]:
                            raise ValueError("Cell failed inside the locked worker. Correct it and retry.")
                        return
                chunk.append(self.show(line))
        except KeyboardInterrupt:
            self.close()
            raise
        raise RuntimeError("The worker stopped. Rerun the first notebook cell.")

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def attach_direct_session(shell, session):
    """Forward subsequent notebook cells verbatim to the one persistent worker.

    The setup cell and explicit host-only cells stay in the host. The numbered
    notebook's Python cells are unchanged and retain state in the worker.
    """
    stop_direct_session(shell)

    def redirect(lines):
        source = "".join(lines)
        if source.lstrip().startswith(("# Initialize the HYDROSIGHT checkout",
                                      "# HYDROSIGHT host",
                                      "#@title Set up the HYDROSIGHT runner",
                                      "#@title Set up the course runner")):
            return lines
        return [f"_hydrosight_session.run_cell({source!r})\n"]

    shell.user_ns["_hydrosight_session"] = session
    shell.input_transformers_cleanup.append(redirect)
    shell.user_ns["_hydrosight_redirect"] = redirect
    shell.user_ns["_hydrosight_stop"] = lambda: stop_direct_session(shell)
    print("Isolated notebook ready. Run the remaining cells normally.")


def stop_direct_session(shell):
    shell.user_ns.pop("_hydrosight_stop", None)
    redirect = shell.user_ns.pop("_hydrosight_redirect", None)
    if redirect in shell.input_transformers_cleanup:
        shell.input_transformers_cleanup.remove(redirect)
    session = shell.user_ns.pop("_hydrosight_session", None)
    if session is not None:
        session.close()
