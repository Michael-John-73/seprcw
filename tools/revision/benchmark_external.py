"""Run two stock watermarking methods on the released H-Q cohort (post hoc)."""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import inspect
import json
import platform

import cv2
import numpy as np
import pywt
from imwatermark import WatermarkEncoder, WatermarkDecoder
from imwatermark.dwtDctSvd import EmbedDwtDctSvd
from imwatermark.maxDct import EmbedMaxDct
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

cv2.setNumThreads(1)
METHODS = {'dwtDct': EmbedMaxDct, 'dwtDctSvd': EmbedDwtDctSvd}
HERE = Path(__file__).resolve().parents[2]
AREA = (1., .8, .5)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def metadata(hq):
    return dict(
        design='Descriptive post hoc comparison on the 848 H-Q sources',
        software={'Python':platform.python_version(), 'OpenCV':cv2.__version__,
                  'PyWavelets':pywt.__version__, 'numpy':np.__version__,
                  'scikit-image':version('scikit-image'),
                  'invisible-watermark':version('invisible-watermark')},
        library_files_sha256={Path(inspect.getfile(c)).name:digest(inspect.getfile(c))
                              for c in [WatermarkEncoder, *METHODS.values()]},
        default_settings={m:dict(scales=c()._scales, block=c()._block)
                          for m,c in METHODS.items()},
        primary_areas=[.8,.5], control_area=1., payload_bits=48,
        native_minimum_pixels=65536, guard_outcome='failed ER and missing bits',
        inputs_sha256={s:digest(hq/s) for s in
                       ['rows.json','cohort.json','quality.json','messages.json']},
        runner_sha256=digest(__file__)
    )


def inputs(project):
    """Do not open original raw images. Match every prepared PNG against its manifest."""
    hq = project/'data'/'hq'
    read = lambda name: json.loads((hq/name).read_text(encoding='utf-8-sig'))
    cohort = read('cohort.json')
    assignments = read('messages.json')['assignments']
    cases = {(r['source_id'],r['rule'],r['area']):r for r in read('rows.json')}
    require(len(cases)==3392 and len(cohort)==len(assignments)==848,'H-Q sample size')
    items=[]
    for r in cohort:
        sid = r['source_id']
        msg = assignments[sid]
        require(len(msg)==12,'message length')
        boxes = [(0,0,r['height'],r['width'])]
        for area in AREA[1:]:
            one, two = (cases[sid,m,area] for m in ['E1','E2'])
            keys = ['source_id','domain','top','left','height','width','message']
            require(all(one[k]==two[k] for k in keys), f'unpaired {sid}')
            require(one['message']==msg and one['domain']==r['domain'],sid)
            boxes.append(tuple(one[k] for k in keys[2:6]))
        items.append((project/'datasets'/'hq'/r['path'],sid,r['sha256'],r['domain'],msg,boxes))
    require(len({t[1] for t in items})==848, 'duplicate sources')
    return items


def evaluate(item):
    path, sid, expected, domain, msg, boxes = item
    require(digest(path)==expected, f'PNG hash {sid}')
    image = cv2.imread(str(path),cv2.IMREAD_COLOR)
    require(image is not None and image.shape[:2]==boxes[0][2:],sid)
    bits = [int(x) for x in f'{int(msg,16):048b}']
    result=[]
    for method in METHODS:
        encoder = WatermarkEncoder()
        encoder.set_watermark('bits', bits)
        decoder = WatermarkDecoder('bits', 48)
        marked = encoder.encode(image.copy(), method)
        ok, png = cv2.imencode('.png',marked)
        require(ok,sid)
        stored = cv2.imdecode(png,cv2.IMREAD_COLOR)
        require(np.array_equal(marked,stored),f'PNG mismatch {sid}')
        record = dict(source_id=sid, domain=domain, method=method,
                      source_sha256=expected, message=msg,
                      png_sha256=sha256(png.tobytes()).hexdigest(),
                      psnr_db=float(peak_signal_noise_ratio(image,stored,data_range=255)),
                      ssim=float(structural_similarity(image,stored,data_range=255,
                                 channel_axis=-1,win_size=7,use_sample_covariance=True,
                                 gaussian_weights=False,K1=.01,K2=.03)),decodes=[])
        for area,(y,x,h,w) in zip(AREA,boxes):
            crop=stored[y:y+h,x:x+w].copy()
            require(crop.shape[:2]==(h,w),f'crop mismatch {sid}')
            row=dict(area=area,top=y,left=x,height=h,width=w)
            try:
                pred=decoder.decode(crop,method)
            except RuntimeError as exc:
                if h*w>=65536 or str(exc)!='image too small, should be larger than 256x256':
                    raise
                row.update(status='guard',decoded=None,errors=None,exact=0)
            else:
                require(len(pred)==48 and h*w>=65536, f'library change {sid}')
                pred_bits=[int(b) for b in pred]
                require(set(pred_bits)<={0,1},f'invalid bit {sid}')
                output=''.join(map(str,pred_bits))
                err=sum(a!=b for a,b in zip(bits,pred_bits))
                row.update(status='ok',decoded=f'{int(output,2):012X}',
                           errors=err,exact=int(err==0))
            record['decodes'].append(row)
        result.append(record)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=HERE)
    parser.add_argument('--out',type=Path,default=HERE/'outputs/revision/external')
    parser.add_argument('--workers',type=int,default=7)
    args=parser.parse_args()
    require(version('invisible-watermark')=='0.2.0','install invisible-watermark==0.2.0')
    tasks=inputs(args.project)
    opts=metadata(args.project/'data'/'hq')
    args.out.mkdir(parents=True,exist_ok=True)
    print(json.dumps(opts),flush=True)
    (args.out/'design.json').write_text(json.dumps(opts,indent=2)+'\n',encoding='utf8')
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
         (args.out/'rows.jsonl').open('x',encoding='utf8',newline='\n') as stream:
        for i,records in enumerate(pool.map(evaluate,tasks,chunksize=4),1):
            for r in records:
                print(json.dumps(r,separators=(',',':'),allow_nan=False),file=stream)
            if i%40==0 or i==len(tasks):
                stream.flush()
                print(f'Checked and evaluated {i}/{len(tasks)}',flush=True)


if __name__=='__main__':
    main()
