"""Measure blind D0 recovery on uncut, verified stored H-Q PNGs as an extra control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from importlib.metadata import version
import json
import os
import sys
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
import cv2
import numpy as np

HERE=Path(__file__).resolve().parents[2]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def init(project):
    global codec
    sys.path.insert(0,str(project/'src'))
    from paper_a import codec
    from paper_a.compute import cuda_enabled
    if cuda_enabled():
        raise RuntimeError('Use the CPU H-Q path.')
    cv2.setNumThreads(1)


def worker(item):
    path, row=item
    if digest(path)!=row['marked_sha256']:
        raise ValueError(f'Unexpected marked PNG hash for {path.name}')
    img=cv2.imread(str(path),cv2.IMREAD_COLOR)
    config=codec.CodecConfig(delta=row['delta'])
    # Search the full grid here too. Neither the origin nor the payload is supplied.
    bank=codec.collect(img, config, 'search')
    pred,_=codec.baseline(bank,'D0')
    if len(pred)!=48 or not np.all(bank['counts']>0):
        raise ValueError('No full payload prediction')
    decoded=np.packbits(pred.astype(np.uint8)).tobytes().hex().upper()
    errors=(int(decoded,16)^int(row['message'],16)).bit_count()
    return dict(source_id=row['source_id'],method=row['rule']+'D0',
                marked_sha256=row['marked_sha256'],message=row['message'],
                decoded=decoded, errors=errors, exact=int(errors==0),
                phase=list(map(int,bank['offset'])), area=1.0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=HERE)
    parser.add_argument('--marked',type=Path)
    parser.add_argument('--out',type=Path,default=HERE/'outputs/revision/external')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    folder=args.marked or (args.project/'outputs'/'hq_release_validation'/'marked')
    hq=args.project/'data'/'hq'
    panel=json.loads((hq/'quality.json').read_text(encoding='utf8'))
    if len(panel)!=1696:
        raise ValueError('Expected 2 x 848 marked images')
    tasks=[(folder/Path(t['marked_path']).name,t) for t in panel]
    settings=dict(design='Post hoc full image control', runner_sha256=digest(__file__),
                  files={n:digest(args.project/'src'/'paper_a'/n)
                         for n in ['codec.py','legacy_codec.py','compute.py']},
                  torch=version('torch'),quality_sha256=digest(hq/'quality.json'))
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'control_design.json').write_text(json.dumps(settings,indent=2)+'\n',encoding='utf8')
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,
                             initargs=(args.project,)) as pool, \
         (args.out/'uncropped.jsonl').open('x',encoding='utf8',newline='\n') as stream:
        for i,row in enumerate(pool.map(worker,tasks,chunksize=4),1):
            print(json.dumps(row,separators=(',',':')),file=stream)
            if i%100==0 or i==len(tasks):
                stream.flush()
                print(f'Decoded {i}/{len(tasks)}',flush=True)


if __name__=='__main__':
    main()
