"""Download a small FSOCO subset (5 labelled images per team) from Kaggle, gently enough to avoid HTTP 429.

    KAGGLE_API_TOKEN=KGAT_... python3 fetch_fsoco_kaggle.py data/fsoco_kaggle
"""
import collections, json, os, random, sys, time, urllib.parse, urllib.request
from pathlib import Path
T = os.environ["KAGGLE_API_TOKEN"]; OUT = Path(sys.argv[1]); BASE = "https://www.kaggle.com/api/v1/datasets"
SLUG = "krupalshah123/fsoco-training-data"

def get(url, raw=False):
    for i in range(8):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": f"Bearer {T}", "User-Agent": "kaggle-cli"}), timeout=60)
            return r.read() if raw else json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429: raise
            time.sleep(5 * 2 ** i)
    raise RuntimeError("still rate limited")

lst = OUT / "filelist.txt"
if lst.exists():
    names = lst.read_text().split("\n")
else:
    names, tok = [], None
    while True:
        d = get(f"{BASE}/list/{SLUG}?pageSize=200" + (f"&pageToken={urllib.parse.quote(tok)}" if tok else ""))
        names += [f["name"] for f in d.get("datasetFiles", [])]
        tok = d.get("nextPageTokenNullable")
        print("listed", len(names), flush=True)
        if not tok: break
        time.sleep(1.5)
    lst.write_text("\n".join(names))
labels = {n for n in names if "/labels/" in n}
team = collections.defaultdict(list)
for n in names:
    if "/images/" in n:
        lab = n.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        if lab in labels:
            team[Path(n).stem.split("_")[0]].append((n, lab))
random.seed(0)
pick = [p for t, v in sorted(team.items()) for p in random.sample(v, min(5, len(v)))]
print(f"{len(names)} files, {len(team)} teams, downloading {len(pick)} images", flush=True)
for d in ("images", "labels"): (OUT / d).mkdir(parents=True, exist_ok=True)
for k, (img, lab) in enumerate(pick):
    for src, sub in ((img, "images"), (lab, "labels")):
        dst = OUT / sub / Path(src).name
        if not dst.exists():
            dst.write_bytes(get(f"{BASE}/download/{SLUG}?fileName={urllib.parse.quote(src)}", raw=True))
            time.sleep(0.4)
    if k % 25 == 0: print("downloaded", k, flush=True)
print("done", flush=True)
