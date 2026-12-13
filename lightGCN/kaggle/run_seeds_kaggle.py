"""Multi-seed LightGCN on Kaggle (GPU T4 x2): retrain the three LightGCN variants the reranker uses
(L0 = standard BPR, S = liked > random other user's disliked, H = liked > own disliked) on the valid history
and on the test history, once per seed, and save their embeddings for the local LightGBM runs.

Locked settings (chosen on seed-2026 validation, results_new/valid_conv): lr 1e-2, batch 65,536,
epochs L0 80 / S 35 / H 80 (each variant's best valid epoch). Only --seed changes between runs, so the spread
measures training randomness. Every job is evaluated once, at its last epoch (no checkpoint selection).

Resumable: a job whose embedding already exists in /kaggle/working, or in a previous run's output added
as an input of this notebook, is skipped (copied over). New jobs stop being launched once the next one would
not finish before MAX_HOURS, so the run ends cleanly inside Kaggle's 12 h limit.

Env overrides: SEEDS="2026,2027"  MAX_HOURS=11  SLOTS_PER_GPU=2  OUT=/kaggle/working/seeds  (EPOCHS_OVERRIDE=1 for smoke tests)"""
import glob, json, os, shutil, subprocess, sys, time

T0 = time.time()
SEEDS = [int(s) for s in os.environ.get("SEEDS", ",".join(str(s) for s in range(2026, 2036))).split(",")]
MAX_H = float(os.environ.get("MAX_HOURS", "11"))
SLOTS = int(os.environ.get("SLOTS_PER_GPU", "2"))
OUT = os.environ.get("OUT", "/kaggle/working/seeds")
EPOCHS = {"L0": 80, "S": 35, "H": 80}
if os.environ.get("EPOCHS_OVERRIDE"):          # smoke tests only
    EPOCHS = {v: int(os.environ["EPOCHS_OVERRIDE"]) for v in EPOCHS}
LR, BS = "1e-2", "65536"

def find_bundle():
    here = os.path.dirname(os.path.abspath(__file__))
    for root in [here] + sorted(glob.glob("/kaggle/input/**/", recursive=True)):
        if all(os.path.exists(os.path.join(root, f)) for f in ("train_eval.py", "valid_data.npz", "test_data.npz", "cache")):
            return root
    sys.exit("bundle not found: add the dataset with train_eval.py, *_data.npz, cache/, splits/")

B = find_bundle()
n_gpu = int(os.environ["GPU_COUNT"]) if os.environ.get("GPU_COUNT") else \
    len([l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines() if l.startswith("GPU")])
assert n_gpu > 0, "no GPU: set Accelerator = GPU T4 x2 in the notebook settings"
os.makedirs(f"{OUT}/logs", exist_ok=True)
el = lambda: (time.time() - T0) / 3600
def log(*a): print(f"[{el():5.2f} h]", *a, flush=True)
log(f"bundle {B}; {n_gpu} GPU x {SLOTS} slots; seeds {SEEDS}")

jobs = [(s, st, v) for s in SEEDS for st in ("valid", "test") for v in ("L0", "S", "H")]
def out_dir(s, st): return f"{OUT}/seed{s}/{st}"
def done(s, st, v): return all(os.path.exists(f"{out_dir(s, st)}/lgcn_{v}{x}") for x in ("_emb.npz", ".json"))

# resume from earlier runs whose output was added as an input of this notebook
for s, st, v in jobs:
    if done(s, st, v): continue
    for prev in glob.glob(f"/kaggle/input/**/seed{s}/{st}/lgcn_{v}_emb.npz", recursive=True):
        src = os.path.dirname(prev); os.makedirs(out_dir(s, st), exist_ok=True)
        for f in glob.glob(f"{src}/lgcn_{v}*"): shutil.copy(f, out_dir(s, st))
        if done(s, st, v): log("resumed", s, st, v, "from", src); break
todo = [j for j in jobs if not done(*j)]
log(f"{len(jobs) - len(todo)} of {len(jobs)} jobs already done, {len(todo)} to run")

def launch(job, gpu):
    s, st, v = job
    cmd = [sys.executable, f"{B}/train_eval.py", "--data", f"{B}/{st}_data.npz", "--cache", f"{B}/cache",
           "--splits", f"{B}/splits", "--evaldir", B, "--out", out_dir(s, st), "--stage", st,
           "--model", "lgcn", "--variant", v, "--lr", LR, "--bs", BS, "--epochs", str(EPOCHS[v]),
           "--seed", str(s), "--eval_every", "1000", "--save_emb"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    f = open(f"{OUT}/logs/seed{s}_{st}_{v}.txt", "w")
    return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env), f, time.time()

running = {}                     # slot -> (job, proc, logfile, start)
sec_per_epoch = []               # measured wall time per epoch of finished jobs (with the same concurrency)
failed = []
slots = [g for g in range(n_gpu) for _ in range(SLOTS)]
while todo or running:
    for slot, (job, p, f, t) in list(running.items()):
        if p.poll() is None: continue
        f.close(); del running[slot]
        if p.returncode == 0 and done(*job):
            sec_per_epoch.append((time.time() - t) / EPOCHS[job[2]])
            log(f"done {job} in {(time.time() - t) / 60:.1f} min ({sec_per_epoch[-1]:.1f} s/epoch)")
        else:
            failed.append(job); log(f"FAILED {job} (code {p.returncode}), see logs/seed{job[0]}_{job[1]}_{job[2]}.txt")
    for slot in range(len(slots)):
        if slot in running or not todo: continue
        need = max(sec_per_epoch) * EPOCHS[todo[0][2]] * 1.15 / 3600 if sec_per_epoch else 0
        if el() + need > MAX_H:
            log(f"stop launching: next job needs ~{need:.2f} h, {MAX_H - el():.2f} h left; rerun with this output as input")
            todo = []; break
        job = todo.pop(0); running[slot] = (job, *launch(job, slots[slot])); log(f"start {job} on GPU {slots[slot]}")
    if el() > MAX_H + 0.6:                                   # hard stop so Kaggle can still save the output
        for job, p, f, t in running.values(): p.kill(); log("killed", job)
        break
    time.sleep(10)

rows = []
for s in SEEDS:
    for v in EPOCHS:
        js = f"{out_dir(s, 'test')}/lgcn_{v}.json"
        if os.path.exists(js):
            r = json.load(open(js)); rows.append(f"{s},{v},{r['HR@10']:.4f},{r['NDCG@10']:.4f},{r['MRR']:.4f}")
open(f"{OUT}/lgcn_test_metrics.csv", "w").write("seed,variant,HR@10,NDCG@10,MRR\n" + "\n".join(rows) + "\n")
left = [j for j in jobs if not done(*j)]
log(f"finished: {len(jobs) - len(left)} of {len(jobs)} jobs done; failed {failed}; not done {left}")
