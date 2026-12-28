"""Small paired diagnostic for the real checkpoint. No sealed or watch answers enter the arm."""
import run,sys,os,time,json,gc,ctypes,tempfile
import bench,torch
from art_server.duet_trainer_v11 import timing,method
from pathlib import Path
def clean():
    gc.collect()
    try:ctypes.CDLL('libc.so.6').malloc_trim(0)
    except (OSError,AttributeError):pass

def spill(L):
    # Anonymous scratch file for the frozen embedding, making it reclaimable.
    # Skip on systems without Linux unlink semantics. Values unchanged.
    if sys.platform!='linux':return
    p=L.head_w
    with tempfile.NamedTemporaryFile(dir='.') as file:
        file.truncate(p.numel()*p.element_size())
        m=torch.from_file(file.name,shared=True,size=p.numel(),dtype=p.dtype).view_as(p)
        m.copy_(p.detach())
        p.data=m
    clean()

def prep(L,n=8,w=4,offset=0):
    raw=json.load(open(bench.CH+'../../assets/everyday.json'))[offset:offset+n+w]
    items=[dict(q=r['q'],term=r['a'][0],forms=r['a'],rivals=[],cid='everyday/'+r['q']) for r in raw]
    scored=bench.ask(L,items,True)
    return [[r for r in s if r['right']] for s in (scored[:n],scored[n:])]
