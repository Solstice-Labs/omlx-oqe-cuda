# Wait until the shared GPU has room for a job of `need_gb` without endangering the EXL3 lineup on the same card
# (2026-12-07 rule): while EXL3 is still running, require need + 14 GB free (room for an EXL3 conversion starting
# meanwhile); after it, need + 4 GB.
import subprocess, time, os
EXL_LOG = os.path.join(os.environ.get("WORK", "."), "logs", "EXL3_PROGRESS.log")
def _free_mib():
    return int(subprocess.run("nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits", shell=True,
                              capture_output=True, text=True).stdout.split()[0])
def _exl_done():
    try: return "EXL3_LINEUP_DONE" in open(EXL_LOG).read()
    except OSError: return True
def dir_gb(p):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs if f.endswith(".safetensors")) / 1e9
def wait(need_gb, what):
    last = 0
    while True:
        done, free = _exl_done(), _free_mib() / 1024
        if free >= need_gb + (4 if done else 14):
            print(f"[gpu_gate] {what}: go (need {need_gb:.0f} GB, free {free:.0f} GB, exl3_done={done})", flush=True); return
        if time.time() - last > 1800:
            print(f"[gpu_gate] {what}: waiting (need {need_gb:.0f} GB, free {free:.0f} GB, exl3_done={done})", flush=True); last = time.time()
        time.sleep(60)
