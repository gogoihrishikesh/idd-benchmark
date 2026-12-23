"""Checkpoints -> Hugging Face, small result files -> GitHub.

Runs as a separate process (python -m idd.storage ...) so that network clients are never
forked into the training workers and a failed upload cannot kill training.
A repo id starting with "local:" uses a folder instead of Hugging Face (for testing).
"""
import os, shutil, subprocess, sys, tempfile, time
from pathlib import Path

SMALL = ["config.json", "results.json", "history.csv", "per_class_iou.csv", "confusion.npy",
         "train.log", "curves.png", "predictions.png"]
EVERYTHING = SMALL + ["best.pt", "last.pt"]


def retry(fn, what, tries=3):
    for i in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:
            print(f"{what} failed (try {i}/{tries}): {type(e).__name__}: {e}", flush=True)
            if i == tries:
                raise
            time.sleep(10 * i)


def _api():
    from huggingface_hub import HfApi
    return HfApi(token=os.environ.get("HF_TOKEN"))


def upload(repo, run, run_dir, names=EVERYTHING):
    run_dir = Path(run_dir)
    names = [n for n in names if (run_dir / n).exists()]
    if repo.startswith("local:"):
        out = Path(repo[6:]) / run
        out.mkdir(parents=True, exist_ok=True)
        for n in names:
            shutil.copy(run_dir / n, out / n)
        return
    api = _api()
    retry(lambda: api.create_repo(repo, private=True, exist_ok=True), "create_repo")
    retry(lambda: api.upload_folder(repo_id=repo, folder_path=str(run_dir), path_in_repo=run,
                                    allow_patterns=names, commit_message=f"{run}: checkpoint"), "upload")


def download(repo, run, run_dir, names=EVERYTHING):
    """Fetch a run's files. No such run is fine; any other error is raised, so a run never silently restarts."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if repo.startswith("local:"):
        src = Path(repo[6:]) / run
        for n in names:
            if (src / n).exists():
                shutil.copy(src / n, run_dir / n)
        return
    from huggingface_hub import hf_hub_download
    api = _api()
    retry(lambda: api.create_repo(repo, private=True, exist_ok=True), "create_repo")
    files = retry(lambda: api.list_repo_files(repo), "list files")
    for n in names:
        if f"{run}/{n}" in files:
            p = retry(lambda: hf_hub_download(repo, f"{run}/{n}", token=os.environ.get("HF_TOKEN")), f"download {n}")
            shutil.copy(p, run_dir / n)


def git(repo_dir, *args, check=True):
    return subprocess.run(["git", "-C", str(repo_dir), *args], check=check, capture_output=True, text=True, timeout=300)


def bar(label, done, total, note=""):
    """One progress line, redrawn in place."""
    filled = int(24 * done / total)
    end = "\n" if done >= total else ""
    print(f"\r  {label:<22} [{'#' * filled}{'-' * (24 - filled)}] {note:<28}", end=end, flush=True)


def push_github(repo_dir, paths, message, tries=4):
    """Commit the given paths and push. Each run has its own folder, so rebasing does not conflict."""
    repo_dir = Path(repo_dir)
    label = "GitHub"
    bar(label, 1, 4, "committing")
    if not git(repo_dir, "config", "user.email", check=False).stdout.strip():
        git(repo_dir, "config", "user.name", "idd-runner")
        git(repo_dir, "config", "user.email", "idd-runner@users.noreply.github.com")
    git(repo_dir, "add", "--", *paths)
    if git(repo_dir, "diff", "--cached", "--quiet", check=False).returncode != 0:
        git(repo_dir, "commit", "-m", message)
    for i in range(1, tries + 1):
        bar(label, 2, 4, "syncing")
        if git(repo_dir, "pull", "--rebase", "--autostash", check=False).returncode == 0:
            bar(label, 3, 4, "pushing")
            if git(repo_dir, "push", "origin", "HEAD", check=False).returncode == 0:
                bar(label, 4, 4, "pushed")
                return True
        git(repo_dir, "rebase", "--abort", check=False)
        time.sleep(5 * i)
    print("\n  WARNING: could not push to GitHub. The files are still in the run folder.", flush=True)
    return False


def publish_results(repo_dir, run, run_dir):
    dest = Path(repo_dir) / "results" / run
    dest.mkdir(parents=True, exist_ok=True)
    for n in SMALL:
        if (Path(run_dir) / n).exists():
            shutil.copy(Path(run_dir) / n, dest / n)
    return push_github(repo_dir, [f"results/{run}"], f"results: {run}")


def call(action, repo, run, run_dir, timeout=1800, label=None):
    """Run upload/download in a child process, showing one line. Returns True on success."""
    root = Path(__file__).resolve().parents[1]
    label = label or f"Hugging Face {action}"
    env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1")
    start, step = time.time(), 0
    with tempfile.TemporaryFile("w+") as output:
        proc = subprocess.Popen([sys.executable, "-m", "idd.storage", action, repo, run, str(run_dir)],
                                cwd=root, env=env, stdout=output, stderr=subprocess.STDOUT)
        while proc.poll() is None and time.time() - start < timeout:
            step = step % 22 + 1            # moving marker: the library gives no byte count here
            bar(label, step, 24, f"working {int(time.time() - start)}s")
            time.sleep(3)
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        ok = proc.returncode == 0
        bar(label, 1, 1, f"{'done' if ok else 'FAILED'} in {int(time.time() - start)}s")
        if not ok:
            output.seek(0)
            print("".join(output.readlines()[-8:]), flush=True)
    return ok


if __name__ == "__main__":
    action, repo, run, run_dir = sys.argv[1:5]
    {"upload": upload, "download": download}[action](repo, run, run_dir)
