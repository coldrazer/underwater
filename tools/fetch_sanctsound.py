"""Pick SanctSound audio files rich in ship detections and reduce them to minute bands.

For each chosen deployment: read its ships detection CSV, list its 3 h audio
files, keep the N files with the most detected ship minutes, download one at a
time, reduce with sanctsound_minutes.py, delete the audio.
Output dir gets <file>.npz plus ships_<deployment>.csv copies.
"""
import csv, io, os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sanctsound_minutes import file_start
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
BUCKET = "gs://noaa-passive-bioacoustic/sanctsound"


def sh(*a):
    return subprocess.run(a, check=True, capture_output=True, text=True).stdout


def ts(s):
    return datetime.strptime(s.strip()[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


def main(out, per_dep, deps):
    os.makedirs(out, exist_ok=True)
    csvs = [l.strip() for l in open(os.path.join(out, "..", "ship_csvs.txt")) if l.strip()] \
        if os.path.exists(os.path.join(out, "..", "ship_csvs.txt")) else \
        sh("gsutil", "ls", "-r", f"{BUCKET}/products/detections/**_ships.csv").split()
    tmp = os.environ.get("SS_TMP", "/tmp/ss_audio"); os.makedirs(tmp, exist_ok=True)
    for dep in deps:                       # e.g. mb02_01
        try:
            _one(dep, csvs, out, per_dep, tmp)
        except Exception as ex:  # keep going: some deployments lack audio
            print('skip', dep, repr(ex)[:200], flush=True)


def _one(dep, csvs, out, per_dep, tmp):
    if True:
        site = dep.split("_")[0]
        src = [c for c in csvs if f"sanctsound_{dep}_ships/" in c.lower()]
        if not src:
            print("no ships csv", dep, flush=True); return
        txt = sh("gsutil", "cat", src[0]).lstrip("﻿")
        open(os.path.join(out, f"ships_{dep}.csv"), "w").write(txt)
        iv = [(ts(r["ISOStartTime"]), ts(r["ISOEndTime"])) for r in csv.DictReader(io.StringIO(txt))]
        files = sh("gsutil", "ls", f"{BUCKET}/audio/{site}/sanctsound_{dep}/audio/").split()
        files = sorted([f for f in files if f.endswith(".flac") and file_start(f)], key=file_start)
        starts = [file_start(f) for f in files]
        score = []
        for i, (f, s) in enumerate(zip(files, starts)):
            e = min(s + 6 * 3600, starts[i + 1] if i + 1 < len(starts) else s + 3 * 3600)
            mins = sum(max(0, min(b, e) - max(a, s)) for a, b in iv) / 60
            n = sum(1 for a, b in iv if a >= s and b <= e)
            score.append((n, mins, f))
        # prefer files with several whole passages, spread through the deployment
        cand = sorted([x for x in score if x[0] >= 1], key=lambda x: -x[0])[: per_dep * 4]
        cand = sorted(cand, key=lambda x: x[2])[:: max(1, len(cand) // per_dep)][:per_dep]
        for n, mins, f in cand:
            name = os.path.basename(f)[:-5]
            dst = os.path.join(out, name + ".npz")
            if os.path.exists(dst):
                continue
            local = os.path.join(tmp, os.path.basename(f))
            try:
                sh("gsutil", "-q", "cp", f, local)
                sh(sys.executable, "-I", os.path.join(HERE, "sanctsound_minutes.py"), local, dst)
                print("ok", dep, name, n, round(mins), flush=True)
            except subprocess.CalledProcessError as ex:
                print("fail", dep, name, ex.stderr[-300:], flush=True)
            finally:
                if os.path.exists(local):
                    os.remove(local)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
