"""Fast, SHA-256-verified IR-VL328 downloader using Git-LFS batch API + direct CDN download."""
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter

JOB = Path(__file__).resolve().parent
DATA = JOB / "data"
OFFICIAL = JOB / "official_files.json"
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
WORKERS = int(os.environ.get("IRVL_WORKERS", "64"))
BATCH_SIZE = 100

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def check_existing(path: Path, meta: dict) -> bool:
    if not path.is_file():
        return False
    expected_bytes = meta.get("bytes")
    if expected_bytes is not None and path.stat().st_size != expected_bytes:
        return False
    expected_sha = meta.get("source_lfs_sha256")
    if expected_sha and sha256_file(path) != expected_sha:
        return False
    return True

def resolve_lfs_urls(sess: requests.Session, repo: str, items: list) -> dict:
    """Resolve oid -> download href in batches of 100 via Git-LFS batch API."""
    url = f"{ENDPOINT}/datasets/{repo}.git/info/lfs/objects/batch"
    headers = {"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"}
    oid_to_href = {}
    unique_objs = {}
    for _, meta in items:
        oid = meta["source_lfs_sha256"]
        unique_objs[oid] = meta["bytes"]
    obj_list = [{"oid": oid, "size": sz} for oid, sz in unique_objs.items()]
    print(f"Resolving {len(obj_list)} unique LFS objects in {(len(obj_list)+BATCH_SIZE-1)//BATCH_SIZE} batch calls...", flush=True)
    for start in range(0, len(obj_list), BATCH_SIZE):
        chunk = obj_list[start:start + BATCH_SIZE]
        for attempt in range(1, 8):
            try:
                r = sess.post(url, json={"operation": "download", "transfers": ["basic"], "objects": chunk}, headers=headers, timeout=30)
                if r.status_code == 429 or r.status_code >= 500:
                    wait = float(r.headers.get("Retry-After", 2 * attempt))
                    time.sleep(min(max(wait, 1.0), 15.0))
                    continue
                r.raise_for_status()
                for obj in r.json().get("objects", []):
                    dl = obj.get("actions", {}).get("download", {})
                    if "href" in dl:
                        oid_to_href[obj["oid"]] = (dl["href"], dl.get("header") or {})
                break
            except Exception as e:
                if attempt == 7:
                    raise RuntimeError(f"LFS batch failed at offset {start}: {e}")
                time.sleep(2 * attempt)
        if (start // BATCH_SIZE + 1) % 25 == 0 or start + BATCH_SIZE >= len(obj_list):
            print(f"  LFS resolved: {len(oid_to_href)}/{len(obj_list)}", flush=True)
        time.sleep(0.15)
    return oid_to_href

def main():
    source = json.loads(OFFICIAL.read_text(encoding="utf-8"))
    repo = source["dataset"]
    rev = source["revision"]
    files = source["files"]
    DATA.mkdir(parents=True, exist_ok=True)

    todo_lfs = []
    todo_plain = []
    already = 0
    for rel, meta in sorted(files.items()):
        dst = DATA / rel
        if check_existing(dst, meta):
            already += 1
        elif meta.get("source_lfs_sha256"):
            todo_lfs.append((rel, meta))
        else:
            todo_plain.append((rel, meta))
    print(f"Total: {len(files)} | already verified: {already} | todo LFS: {len(todo_lfs)} | todo plain: {len(todo_plain)}", flush=True)

    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=WORKERS + 16, pool_maxsize=WORKERS + 16)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)

    # Download any plain files first (e.g. README.md)
    for rel, meta in todo_plain:
        dst = DATA / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        r = sess.get(f"{ENDPOINT}/datasets/{repo}/resolve/{rev}/{rel}", timeout=30)
        r.raise_for_status()
        dst.write_bytes(r.content)
        already += 1

    # Download LFS files in waves of 3000 so presigned URLs never expire
    wave_size = 3000
    t0 = time.time()
    done_total = 0
    bytes_total = 0

    for wstart in range(0, len(todo_lfs), wave_size):
        wave = todo_lfs[wstart:wstart + wave_size]
        oid_to_href = resolve_lfs_urls(sess, repo, wave)

        def fetch_one(item):
            rel, meta = item
            oid = meta["source_lfs_sha256"]
            expected_bytes = meta["bytes"]
            href, hdrs = oid_to_href[oid]
            dst = DATA / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            last_err = None
            for attempt in range(1, 7):
                try:
                    r = sess.get(href, headers=hdrs, timeout=45)
                    if r.status_code == 429 or r.status_code >= 500:
                        time.sleep(min(2.0 * attempt, 10.0))
                        continue
                    r.raise_for_status()
                    content = r.content
                    if len(content) != expected_bytes:
                        raise ValueError(f"Size mismatch {rel}: {len(content)} != {expected_bytes}")
                    if sha256_bytes(content) != oid:
                        raise ValueError(f"SHA256 mismatch {rel}")
                    tmp = dst.with_name(dst.name + f".part.{os.getpid()}")
                    tmp.write_bytes(content)
                    tmp.replace(dst)
                    return len(content)
                except Exception as e:
                    last_err = e
                    time.sleep(min(2.0 * attempt, 10.0))
            raise RuntimeError(f"Failed {rel}: {last_err}")

        errors = []
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(fetch_one, item) for item in wave]
            for fut in as_completed(futs):
                try:
                    n = fut.result()
                    done_total += 1
                    bytes_total += n
                    if done_total % 500 == 0 or done_total == len(todo_lfs):
                        dt = time.time() - t0
                        rate = done_total / max(dt, 1e-6)
                        mbps = bytes_total / 1048576 / max(dt, 1e-6)
                        eta = (len(todo_lfs) - done_total) / max(rate, 1e-6)
                        print(f"Progress: {already + done_total}/{len(files)} (+{done_total} in {dt:.1f}s, {rate:.1f} f/s, {mbps:.2f} MB/s, ETA {eta/60:.1f} min)", flush=True)
                except Exception as e:
                    errors.append(str(e))
                    print(f"ERROR: {e}", flush=True)
                    if len(errors) >= 20:
                        break
        if errors:
            raise SystemExit(f"Wave aborted with {len(errors)} errors; first: {errors[0]}")

    verified_bytes = 0
    for rel, meta in sorted(files.items()):
        p = DATA / rel
        if not p.is_file():
            raise ValueError(f"Missing file: {rel}")
        sz = p.stat().st_size
        if meta.get("bytes") is not None and sz != meta["bytes"]:
            raise ValueError(f"Size mismatch: {rel}")
        verified_bytes += sz
    receipt = {
        "complete": True,
        "dataset": repo,
        "revision": rev,
        "endpoint": ENDPOINT,
        "method": "git_lfs_batch_direct_cdn_sha256_verified",
        "file_count": len(files),
        "bytes": verified_bytes,
    }
    (JOB / "download_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"ALL {len(files)} FILES DOWNLOADED AND SHA-256 VERIFIED ({verified_bytes} B)!", flush=True)

if __name__ == "__main__":
    main()
