from pathlib import Path
import argparse,subprocess,tempfile
from preflight import emit
from bench import ROOT, fingerprint
from properties import Properties

def main(gpu):
    adjacency=[[0,1,2],[2],[0]]+[[i-1] for i in range(3,35)]
    urls=[b'site/a',b'site/aa',b'']+[b'site/'+str(i).encode() for i in range(3,35)]
    urls[-1]=b'\x80\x00end'
    with tempfile.TemporaryDirectory() as d:
        f=Path(d);emit(f,adjacency,urls)
        subprocess.run([str(ROOT/'build/url_pack'),str(f),'16'],check=True)
        l=Properties(f,2)
        if gpu: l.upload_urls()
        for ix in [[],list(range(10,34)),[0,2,34]]:
            ref=None
            for l.placement in ['plain','host']+(['device'] if gpu else []):
                n,e,t=l.query('raw',ix,1,100)
                cur=fingerprint(n),fingerprint(e)
                assert ref is None or cur==ref
                ref=cur
                for row in n.to_pylist(): assert row['url']==urls[row['id']]
    print('complete URL outputs passed')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true')
    main(p.parse_args().gpu)
