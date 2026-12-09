"""Subdivide the x-outer evaluation on the unresolved prime-5 cell."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction as F
from pathlib import Path

from certify_odd_prime import digest, save
from check_odd_prime import rational, read
from eighth_richer_p5 import CONFIG, OUT, PIN, configuration, integrate, patchfile

NOTE = Path('eighth_richer_p5_refinement.txt')
DEST = OUT/'refinement_p5_10'
NAME = 'p5_10'
PARTS = 8


def pieces(parent):
    left, right = map(F,parent['x'])
    assert (left,right) == (F(1,5),F(1,2))
    cuts = [left+(right-left)*i/PARTS for i in range(PARTS+1)]
    return [dict(parent,x=list(map(str,(a,b)))) for a,b in zip(cuts,cuts[1:])]


def tags(parent):
    return dict(config=digest(CONFIG), coarse_hash=digest(patchfile('x',parent)),
                refinement_hash=digest(NOTE), driver_hash=digest(__file__))


def verify(parent):
    data = []
    hashes = {}
    fields = tags(parent)
    prev = F(parent['x'][0])
    for i,sub in enumerate(pieces(parent)):
        path = DEST/f'x_{i:02d}.json'
        rec = read(path)
        assert all(rec[k] == v for k,v in fields.items())
        assert (rec['candidate_sha256'],rec['patch'],rec['bits'],rec['x_tiles'],rec['order']) == (PIN,sub,384,1,'x')
        assert rec['calls'] > 0 and rec['index'] == i
        left,right = map(F,sub['x'])
        assert prev == left < right
        prev = right
        lo,hi = [rational(rec[k]) for k in ('lower','upper')]
        assert lo <= hi
        data.append((lo,hi))
        hashes[str(path.relative_to(OUT))] = digest(path)
    assert prev == F(parent['x'][1])
    total = tuple(sum(row[i] for row in data) for i in (0,1))
    old = read(patchfile('x',parent))
    coarse = [rational(old[k]) for k in ('lower','upper')]
    assert coarse[1]-coarse[0] > 10**10
    assert coarse[0] <= total[0] <= total[1] <= coarse[1] and total[1]-total[0] < F('1e-13')
    return total, dict(**fields,parts=PARTS,subpatch_hashes=hashes,coarse_bounds=list(map(str,coarse)),
                       refined_bounds=list(map(str,total)),raw_width=str(total[1]-total[0]))


def run():
    config = read(CONFIG)
    assert config == configuration()
    parent, = [p for p in config['geometry']['patches'] if p['name'] == NAME]
    fields = tags(parent)
    DEST.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = {}
        for i,sub in enumerate(pieces(parent)):
            if not (DEST/f'x_{i:02d}.json').exists():
                jobs[pool.submit(integrate,sub,'x',384,1)] = i
        for future in as_completed(jobs):
            i = jobs[future]
            save(DEST/f'x_{i:02d}.json',dict(**future.result(),**fields,index=i))
            print('Subinterval',i,flush=True)
    total,_ = verify(parent)
    print('Refined raw width',float(total[1]-total[0]))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    run()
