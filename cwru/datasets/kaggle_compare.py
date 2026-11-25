"""Confronta la copia Kaggle di Paderborn (dippatel03/paderborn-db) con quella di Zenodo senza scaricarla tutta:
legge l'indice dello zip con richieste HTTP parziali (dimensione e CRC32 di ogni file), calcola il CRC32 dei file
locali, ed estrae solo la cartella KA08. Uso: python3 kg_compare.py <cartella files di Zenodo> <cartella di uscita>"""
import io, json, os, sys, zipfile, zlib, urllib.request
from multiprocessing import Pool

API = "https://www.kaggle.com/api/v1/datasets/download/dippatel03/paderborn-db"
BLOCK = 8 << 20


class HttpFile(io.RawIOBase):
    def __init__(self):
        self.pos, self.cache = 0, {}
        self.resolve()
        r = self.get(0, 0)
        self.size = int(r.headers["Content-Range"].split("/")[1])

    def resolve(self):  # l'URL firmato scade: si richiede di nuovo quando serve
        self.url = urllib.request.urlopen(urllib.request.Request(API, headers={"User-Agent": "curl/8", "Range": "bytes=0-0"}), timeout=120).geturl()

    def get(self, a, b):
        for attempt in range(4):
            try:
                return urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}"}), timeout=300)
            except Exception as e:
                err = e
                self.resolve()
        raise err

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n < 0: n = self.size - self.pos
        out = bytearray()
        while n > 0 and self.pos < self.size:
            k = self.pos // BLOCK
            if k not in self.cache:
                if len(self.cache) > 4: self.cache.clear()
                self.cache[k] = self.get(k * BLOCK, min(self.size, (k + 1) * BLOCK) - 1).read()
            piece = self.cache[k][self.pos - k * BLOCK:self.pos - k * BLOCK + n]
            out += piece; self.pos += len(piece); n -= len(piece)
        return bytes(out)


def crc(path):
    c = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(4 << 20)
            if not b: break
            c = zlib.crc32(b, c)
    return c, os.path.getsize(path)


def main():
    zen, out = sys.argv[1], sys.argv[2]
    z = zipfile.ZipFile(HttpFile())
    remote = {i.filename: (i.CRC, i.file_size) for i in z.infolist() if not i.is_dir()}
    json.dump(remote, open(os.path.join(out, "kaggle-index.json"), "w"))
    print(f"Kaggle: {len(remote)} file, {sum(s for _, s in remote.values()) / 1e9:.2f} GB, {sum(n.endswith('.mat') for n in remote)} .mat", flush=True)
    local = sorted(os.path.relpath(os.path.join(d, f), zen) for d, _, fs in os.walk(zen) for f in fs)
    with Pool(8) as p:
        got = dict(zip(local, p.map(crc, [os.path.join(zen, n) for n in local], chunksize=16)))
    same = [n for n in local if remote.get(n) == got[n]]
    diff = [n for n in local if n in remote and remote[n] != got[n]]
    only_z = [n for n in local if n not in remote]
    only_k = sorted(n for n in remote if n not in got)
    print(f"Zenodo: {len(local)} file; identici (dimensione e CRC32): {len(same)}; diversi: {len(diff)}; solo Zenodo: {len(only_z)}; solo Kaggle: {len(only_k)}")
    print("diversi:", diff[:20]); print("solo Zenodo:", only_z[:20])
    print("solo Kaggle, cartelle:", sorted({n.split('/')[0] for n in only_k}), "fuori da KA08:", [n for n in only_k if not n.startswith("KA08/")][:20])
    for n in sorted(n for n in remote if n.startswith("KA08/")):
        dst = os.path.join(out, n)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with z.open(n) as src, open(dst, "wb") as f:  # zipfile verifica il CRC32 a fine lettura
            while True:
                b = src.read(4 << 20)
                if not b: break
                f.write(b)
        assert crc(dst) == remote[n], n
    print("KA08 estratta:", len(os.listdir(os.path.join(out, "KA08"))), "file, CRC32 verificato")


if __name__ == "__main__":
    main()
