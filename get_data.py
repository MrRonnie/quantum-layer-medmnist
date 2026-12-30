import hashlib, os, sys, time, urllib.error, urllib.request
import medmnist

NAMES = sys.argv[1:] or ["bloodmnist", "pneumoniamnist"]
ROOT = os.path.join(os.path.expanduser("~"), ".medmnist")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def get(url, path, want):
    fails, fresh, top = 0, 0, 0
    while fails < 30:
        have = os.path.getsize(path) if os.path.exists(path) else 0
        whole = False
        try:
            q = urllib.request.Request(url, headers={"User-Agent": "dataset-downloader/1.0", "Range": f"bytes={have}-"})
            with urllib.request.urlopen(q, timeout=60) as r:
                go_on = r.status == 206 and r.headers.get("Content-Range", "").startswith(f"bytes {have}-")
                if have and not go_on:
                    print("\n  the server can't continue the file, starting it again", flush=True)
                    have = 0
                total = (
                    int(r.headers["Content-Range"].split("/")[-1])
                    if go_on
                    else int(r.headers.get("Content-Length") or 0)
                )
                shown = 0
                with open(path, "ab" if go_on else "wb") as f:
                    while b := r.read1(1 << 18):
                        f.write(b)
                        have += len(b)
                        if have > top:
                            top, fails = have, 0
                        if time.time() - shown > 1:
                            shown = time.time()
                            print(f"\r  {have / 1e6:.0f} of {total / 1e6:.0f} MB   ", end="", flush=True)
            whole = have >= total if total else True
        except urllib.error.HTTPError as e:
            whole = e.code == 416
            if not whole:
                print(f"\n  server answer {e.code}", flush=True)
        except Exception as e:
            print(f"\n  connection lost at {have / 1e6:.0f} MB ({type(e).__name__}), going on ...", flush=True)
        if whole:
            print("\n  checking the file ...", flush=True)
            if md5(path) == want:
                return True
            fresh += 1
            if fresh > 1:
                return False
            print("  the file is damaged, downloading it once more", flush=True)
            os.remove(path)
            top = 0
            continue
        fails += 1
        time.sleep(min(30, 2 * fails))
    return False


if __name__ == "__main__":
    os.makedirs(ROOT, exist_ok=True)
    bad = []
    for n in NAMES:
        path, want = os.path.join(ROOT, f"{n}_224.npz"), medmnist.INFO[n]["MD5_224"]
        print(n, flush=True)
        if get(medmnist.INFO[n]["url_224"], path, want):
            print("  OK", flush=True)
        else:
            bad.append(n)
    print("\nNOT finished: " + ", ".join(bad) + ". Run the same command again." if bad else "\nAll files are ready.")
    sys.exit(bool(bad))
