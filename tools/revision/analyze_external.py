"""Recount all bits and ER, then estimate exploratory paired differences."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parents[2]
BASELINES=('dwtDct','dwtDctSvd')
CARRIERS=('E1D0','E2D0')
PRIMARY=(.8,.5)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def paired(outcome, ids, domains, comparator):
    # Average per source before resampling. Keep domain weights fixed.
    diff={s:sum(outcome['E2D0',s,a][0]-outcome[comparator,s,a][0]
                for a in PRIMARY)/2 for s in ids}
    groups=[np.array([diff[s] for s in ids if domains[s]==d]) for d in ('ai','real')]
    require([len(g) for g in groups]==[424,424], 'stratum size')
    rng=np.random.default_rng(20261026)
    draws=[]
    for start in range(0,10000,256):
        n=min(10000-start,256)
        draws.extend(sum(.5*g[rng.integers(len(g),size=(n,len(g)))].mean(1) for g in groups))
    low,high=np.quantile(draws,[.025,.975])
    return dict(gain_pp=100*np.mean(list(diff.values())),low_pp=100*low,high_pp=100*high)


def summarize(records, keys, method):
    entries=[records[method,s,a] for s,a in keys]
    bits=[err for _,err in entries if err is not None]
    exact=sum(ok for ok,_ in entries)
    return dict(n=len(keys),exact=exact,ER_pct=100*exact/len(keys),
                no_output=len(keys)-len(bits),errors=sum(bits),bits=len(bits)*48,
                BER_given_output_pct=100*sum(bits)/(len(bits)*48))


def analyze(project,folder):
    design=read(folder/'design.json')
    # The input archive contains published numeric records only, never images.
    data={}
    archive=folder/'hq_inputs.zip'
    if project is None and archive.exists():
        with ZipFile(archive) as z:
            raw={name:z.read(name) for name in design['inputs_sha256']}
    else:
        hq=(project or HERE)/'data'/'hq'
        raw={name:(hq/name).read_bytes() for name in design['inputs_sha256']}
    for name,value in design['inputs_sha256'].items():
        require(hashlib.sha256(raw[name]).hexdigest()==value,f'metadata mismatch {name}')
        data[name]=json.loads(raw[name])
    sources={r['source_id']:r for r in data['cohort.json']}
    ids=sorted(sources)
    domains={s:sources[s]['domain'] for s in ids}
    messages=data['messages.json']['assignments']
    raw_quality=data['quality.json']
    stored={(r['rule']+'D0',r['source_id']):r for r in raw_quality}
    quality={k:(r['psnr'],r['ssim']) for k,r in stored.items()}
    boxes={(s,1.):(0,0,r['height'],r['width']) for s,r in sources.items()}
    outcomes={}

    def insert(m,s,a,exact,err):
        key=(m,s,a)
        require(key not in outcomes, 'duplicated observation')
        outcomes[key]=(exact,err)

    def verify(r,msg):
        require(len(r['decoded'])==12,'prediction length')
        err=(int(msg,16)^int(r['decoded'],16)).bit_count()
        require(r['errors']==err and r['exact']==int(err==0),'bit-level recount')

    coords=lambda r: tuple(r[k] for k in ('top','left','height','width'))
    for r in data['rows.json']:
        s,a,m=r['source_id'],r['area'],r['rule']+'D0'
        require(r['message']==messages[s] and r['coverage_valid'],'message or coverage')
        require(boxes.setdefault((s,a),coords(r))==coords(r),'reference crop mismatch')
        bits=f'{int(messages[s],16):048b}'
        pred=''.join(map(str,r['predicted_bits']))
        require(len(pred)==48 and set(pred)<={'0','1'},'payload bits')
        err=sum(u!=v for u,v in zip(bits,pred))
        require((err==0)==r['ER'] and abs(err/48-r['BER'])<1e-12,'H-Q recount')
        insert(m,s,a,r['ER'],err)
    for line in (folder/'rows.jsonl').read_text(encoding='utf8').splitlines():
        row=json.loads(line)
        m,s=row['method'],row['source_id']
        require(row['message']==messages[s] and m in BASELINES,'native message mismatch')
        require(sources[s]['sha256']==row['source_sha256'] and domains[s]==row['domain'],'source')
        quality[m,s]=(row['psnr_db'],row['ssim'])
        for r in row['decodes']:
            a=r['area']
            require(boxes[s,a]==coords(r),'native crop mismatch')
            if r['height']*r['width']<65536:
                require(r['status']=='guard' and r['decoded'] is None and r['errors'] is None
                        and r['exact']==0, 'native guard mismatch')
            else:
                require(r['status']=='ok','unexpected erasure')
                verify(r,messages[s])
            insert(m,s,a,r['exact'],r['errors'])
    for line in (folder/'uncropped.jsonl').read_text(encoding='utf8').splitlines():
        r=json.loads(line)
        m,s=r['method'],r['source_id']
        require(r['message']==messages[s] and r['area']==1., 'control message or area')
        require(stored[m,s]['marked_sha256']==r['marked_sha256'],'control PNG mismatch')
        verify(r,messages[s])
        insert(m,s,1.,r['exact'],r['errors'])
    all_keys=[(s,a) for s in ids for a in PRIMARY]
    common=[(s,a) for s,a in all_keys if np.prod(boxes[s,a][2:])>=65536]
    require(len(ids)==848 and len(outcomes)==848*4*3 and len(quality)==848*4, 'incomplete')
    require(len(common)==1660 and all(k in common for k in all_keys if k[1]==.8),'size restriction')
    sets={'uncropped':[(s,1.) for s in ids],'area_0.8':[(s,.8) for s in ids],
          'area_0.5':[(s,.5) for s in ids],'primary':all_keys,'common':common}
    results={}
    for m in BASELINES+CARRIERS:
        psnr,ssim=np.mean([quality[m,s] for s in ids],axis=0)
        results[m]=dict(psnr_db=psnr,ssim=ssim,
                        **{name:summarize(outcomes,keys,m) for name,keys in sets.items()})
    contrasts={m:paired(outcomes,ids,domains,m) for m in BASELINES+('E1D0',)}
    np.testing.assert_allclose(list(contrasts['E1D0'].values()),
                               [42.98349056603774,39.97641509433962,45.99056603773585])
    return dict(methods=results, E2D0_minus_comparator=contrasts,
                bootstrap='Exploratory nominal 95% paired source percentile intervals, '
                          'stratified by domain, 10000 draws, seed 20261026, unadjusted',
                files_sha256={n:digest(folder/n) for n in
                              ['rows.jsonl','uncropped.jsonl','design.json','control_design.json']})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path)
    parser.add_argument('--out',type=Path,help='Evidence directory; defaults to the released records when verifying')
    parser.add_argument('--verify',action='store_true',help='Check an existing summary without writing')
    args=parser.parse_args()
    if args.out is None:
        if not args.verify:
            parser.error('Supply --out for generated summaries, or use --verify for the release.')
        args.out = HERE / 'data/revision/external'
    result=analyze(args.project,args.out)
    target=args.out/'summary.json'
    if args.verify:
        require(read(target)==result,'summary mismatch')
        print('All released comparisons verified.')
    else:
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
        print(target.read_text(encoding='utf8'))
