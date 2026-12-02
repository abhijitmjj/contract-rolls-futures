"""Fetch and verify the frozen pysystemtrade three-point curves, stored as lossless gzip."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import argparse
import gzip
import hashlib
import json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path(__file__).parent/'data')
    p.add_argument('--fetch',action='store_true')
    args=p.parse_args()
    manifest=json.loads((args.data/'manifest.json').read_text())
    def verify(m):
        path=args.data/m['file']
        if not args.fetch and path.exists():
            content=gzip.decompress(path.read_bytes())
        else:
            with urlopen(m['source'],timeout=120) as resp: content=resp.read()
        h=hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
        if h!=m['git_blob_sha1'] or len(content)!=m['bytes']: raise ValueError(m['asset'])
        if args.fetch or not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(gzip.compress(content,compresslevel=6,mtime=0))
        return m['asset'],len(content)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for a,n in pool.map(verify,manifest['instruments']): print(a,n,flush=True)

if __name__=='__main__': main()
