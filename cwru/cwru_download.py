"""Download the full CWRU bearing dataset from the official pages and write a manifest.

Usage: python3 cwru_download.py <dest_dir>
Writes <dest_dir>/<set>/<label>__<id>.mat, manifest.csv and SHA256SUMS. Re-runs skip existing files.
"""
import csv, hashlib, html, http.client, os, re, sys, time, urllib.error, urllib.request
from pathlib import Path

BASE = "https://engineering.case.edu/bearingdatacenter/"
PAGES = {  # set name -> (page, sampling rate Hz, fault location)
    "normal": ("normal-baseline-data", 48000, "none"),
    "12k_DE": ("12k-drive-end-bearing-fault-data", 12000, "drive_end"),
    "48k_DE": ("48k-drive-end-bearing-fault-data", 48000, "drive_end"),
    "12k_FE": ("12k-fan-end-bearing-fault-data", 12000, "fan_end"),
}
UA = {"User-Agent": "Mozilla/5.0"}


def get(url):
    for attempt in range(5):  # the server drops long transfers now and then
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()
        except Exception as e:
            print(f"retry {attempt + 1} {url}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"giving up on {url}")


def download_mat(url, out, attempts=20):
    """Keep partial transfers and resume them when the server supports Range.

    A server that ignores Range restarts the partial file, never appends a second
    copy. Only a complete response with a MATLAB signature becomes a final file.
    """
    partial = out.with_name(out.name + '.part')

    def publish():
        with partial.open('rb') as handle:
            if handle.read(6) != b'MATLAB':
                raise ValueError(f'{url} is not a MAT file; retained {partial} for inspection')
        os.link(partial, out)  # never replace an existing completed download
        partial.unlink()

    for attempt in range(attempts):
        start = partial.stat().st_size if partial.exists() else 0
        headers = dict(UA)
        if start:
            headers['Range'] = f'bytes={start}-'
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
                status = response.status
                mode = 'wb'
                if status == 206:
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                    if not match or int(match[1]) != start:
                        raise ValueError('Server returned an inconsistent Content-Range')
                    total = int(match[3])
                    mode = 'ab'
                elif status == 200:
                    length = response.headers.get('Content-Length')
                    if length is None:
                        raise ValueError('Missing Content-Length: cannot verify download completeness')
                    total = int(length)
                    if start:
                        print(f'Server ignored Range; restarting {out.name}', flush=True)
                else:
                    raise ValueError(f'Unexpected HTTP status {status}')
                with partial.open(mode) as handle:
                    while True:
                        try:
                            block = response.read(256 << 10)
                        except http.client.IncompleteRead as exc:
                            handle.write(exc.partial)
                            raise
                        if not block:
                            break
                        handle.write(block)
                if partial.stat().st_size != total:
                    raise IOError(f'Incomplete transfer: {partial.stat().st_size}/{total} bytes')
                publish()
                return
        except Exception as exc:
            # A job interrupted after receiving all bytes may resume with Range
            # at EOF. Accept that only when the server confirms the exact size.
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 416:
                match = re.fullmatch(r'bytes \*/(\d+)', exc.headers.get('Content-Range', ''))
                if match and start == int(match[1]):
                    publish()
                    return
            print(f'retry {attempt + 1}/{attempts} {url}: {exc}; partial bytes '
                  f'{partial.stat().st_size if partial.exists() else 0}', flush=True)
            if attempt + 1 < attempts:
                time.sleep(min(30, 5 * (attempt + 1)))
    raise RuntimeError(f'giving up on {url}; partial download retained at {partial}')


def parse_label(label):
    """IR007_0 / B014_2 / OR007@6_1 / Normal_3 -> (cls, diameter_mils, or_position, load_hp)."""
    m = re.fullmatch(r"(IR|B|OR)(\d{3})(?:@(\d+))?_(\d)", label)
    if m:
        return m.group(1), int(m.group(2)), m.group(3) or "", int(m.group(4))
    m = re.fullmatch(r"Normal_(\d)", label)
    assert m, f"unrecognised label {label!r}"
    return "N", 0, "", int(m.group(1))


def main(dest):
    dest = Path(dest)
    rows = []
    for set_name, (page, fs, loc) in PAGES.items():
        page_html = get(BASE + page).decode("utf-8", "replace")
        links = re.findall(r'<a[^>]+href="([^"]+/files/([^"/]+)\.mat)"[^>]*>(.*?)</a>', page_html, re.S)
        assert links, f"no .mat links on {page}"
        for url, file_id, text in links:
            label = html.unescape(re.sub(r"<[^>]+>", "", text)).strip()
            cls, diam, pos, load = parse_label(label)
            out = dest / set_name / f"{label.replace('@', 'at')}__{file_id}.mat"
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                download_mat(url, out)
                time.sleep(0.3)  # be polite to the university server
            sha = hashlib.sha256(out.read_bytes()).hexdigest()
            rows.append([set_name, label, file_id, cls, diam, pos, load, fs, loc,
                         str(out.relative_to(dest)), out.stat().st_size, sha, url])
            print(rows[-1][9], flush=True)
    with open(dest / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("set label file_id cls diameter_mils or_position load_hp fs_hz fault_location "
                   "path bytes sha256 url".split())
        w.writerows(rows)
    (dest / "SHA256SUMS").write_text("".join(f"{r[11]}  {r[9]}\n" for r in rows))
    print(f"{len(rows)} files, {sum(r[10] for r in rows) / 1e6:.0f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
