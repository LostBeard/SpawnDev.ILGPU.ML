"""After a GitHub Pages deploy: every _framework file the site serves must have the size the gh-pages commit holds.

Why (2026-12-13): the deploy of 7495714a went green (workflow and "pages build and deployment"), the gh-pages tree held every file
whole, and Pages still SERVED 33 of the 113 framework assets as 0 bytes (Content-Length 0, ETag "...-0", cache-busted too). A
fresh visitor got "Failed to start platform: Failed to fetch" on every page (index.html's loadBootResource inflates the .gz copy);
a browser with the previous build cached did not, so the first demo pages driven after the deploy passed. Fix when this fails:
    gh api -X POST repos/LostBeard/SpawnDev.ILGPU.ML/pages/builds      (then run this again)

    py -3.13 tools/demo-smoke/verify_pages_assets.py [--repo LostBeard/SpawnDev.ILGPU.ML] [--base https://lostbeard.github.io/SpawnDev.ILGPU.ML/]
Exit 0 when every served file matches; 1 with the list otherwise. Run it BEFORE driving the pages (demo_page_run.py).
"""
import argparse, concurrent.futures, json, subprocess, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="LostBeard/SpawnDev.ILGPU.ML")
ap.add_argument("--base", default="https://lostbeard.github.io/SpawnDev.ILGPU.ML/")
ap.add_argument("--prefix", default="_framework/", help="tree paths to check (default: the Blazor framework folder)")
args = ap.parse_args()

tree = json.loads(subprocess.run(["gh", "api", f"repos/{args.repo}/git/trees/gh-pages?recursive=1"], capture_output=True, text=True, check=True).stdout)
if tree.get("truncated"): sys.exit("the gh-pages tree listing is truncated: check by folder")
files = [(t["path"], t["size"]) for t in tree["tree"] if t["type"] == "blob" and t["path"].startswith(args.prefix)]
stamp = str(int(time.time()))


def served(path_size):
    path, size = path_size
    url = args.base + path + "?verify=" + stamp                                          # past the edge cache: what Pages itself holds
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"Accept-Encoding": "identity", "User-Agent": "spawndev-pages-verify"})
            with urllib.request.urlopen(req, timeout=60) as r:
                n = 0
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    n += len(b)
                return path, size, r.status, n
        except Exception as e:
            err = e
            time.sleep(2)
    return path, size, f"error {err}", -1


bad = []
with concurrent.futures.ThreadPoolExecutor(8) as ex:
    for path, size, status, n in ex.map(served, files):
        if status != 200 or n != size: bad.append((path, size, status, n))
print(f"{len(files)} files under {args.prefix} checked against gh-pages: {len(files) - len(bad)} match")
for path, size, status, n in sorted(bad): print(f"  MISMATCH {path}: gh-pages {size} bytes, served {status} {n} bytes")
if bad:
    print(f"RESULT: FAIL ({len(bad)} files). Rebuild Pages: gh api -X POST repos/{args.repo}/pages/builds, then run this again.")
    sys.exit(1)
print("RESULT: PASS")
