"""Evaluate three held-out playback speeds on all 30 scenes. Start with manifest and pilot_reference."""

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=['manifest', 'pilot_reference', 'prepare', 'score', 'cpu_audit', 'boundary', 'report'])
    parser.parse_args()


import os, sys, json, hashlib, subprocess, statistics
from pathlib import Path
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor, as_completed
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
OUT=Path('outputs_replay/speed_sync')
MAN=OUT/'sync_manifest.json'
WORK=OUT/'speed'
BASE=OUT/'unseen_speeds_30scene_v11'
SPEEDS=(95,103,108)
METHODS=('unified','legacy')
def read(p):
    return json.loads(Path(p).read_text())
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.pending.json')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
    tmp.replace(p)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def manifest():
    files=['results/benchmark_30scene/p0_fairness_v8.json','results/speed_sync/speed_search_results_v9b.json','results/stress_test/killer_results_v9.json']
    fair,ref,killer=map(read,files)
    assert ref['protocol']['keys']==fair['protocol']['wrong_keys']==[f'rendermark-v7-benchmark-wrong-{i:03}' for i in range(100)]
    scenes=[]
    for r in fair['scenes']:
        name=r['scene']
        gen='GLM' if name.startswith('glm_') else 'Qwen' if name.startswith('qwen_') else 'Manim'
        scenes.append(dict(scene=name,generator=gen,engine=r['engine'],payload_hex=r['payload_hex'],
                           masters={m:r['quality'][m]['marked_master'] for m in METHODS}))
    assert [sum(s['generator']==g for s in scenes) for g in ['GLM','Qwen','Manim']]==[8,8,14]
    controls=[]
    for r in killer['records']:
        if r['attack']!='native': continue
        c=next(c for c in killer['clean'] if (c['scene'],c['method'])==(r['scene'],r['method']))
        s=next(s for s in scenes if s['scene']==r['scene'])
        assert r['payload_hex']==s['payload_hex'] and r['master']==r['input']
        if r['method'] in METHODS: assert r['input']==s['masters'][r['method']]
        controls.append(dict(scene=r['scene'],method=r['method'],payload_hex=r['payload_hex'],master=r['input'],clean=c['input'],
                             native_score=r['score'],native_decoded=r['decoded_hex'],clean_score=c['score'],frames=int(r['video']['nb_frames'])))
    assert len(controls)==42
    th={m:ref['calibration'][k]['threshold'] for m,k in zip(METHODS,['unified_32768','legacy'])}
    assert list(th.values())==[3.426980482309,3.401013048745]
    cutoffs={k:v['threshold'] for k,v in killer['calibration'].items()}
    assert all(cutoffs[k]==v['threshold'] for k,v in fair['calibration'].items())
    paths={p['path']:p['sha256'] for s in scenes for p in s['masters'].values()}
    paths.update({c[k]['path']:c[k]['sha256'] for c in controls for k in ('master','clean')})
    for p,h in paths.items(): assert sha(p)==h,p
    save(MAN,dict(references={p:sha(p) for p in files},scenes=scenes,controls=controls,speed_thresholds=th,cutoffs=cutoffs,wrong_keys=ref['protocol']['keys']))
    (OUT/'sync_masters.txt').write_text('\n'.join(paths)+'\n')
    print(len(paths),sum(Path(p).stat().st_size for p in paths),sum(c['frames'] for c in controls))
if __name__=='__main__' and sys.argv[1]=='manifest':
    manifest()
    sys.exit()

def cases():
    for s in read(MAN)['scenes']:
        for m in METHODS:
            for u in SPEEDS:
                yield s,m,u,WORK/s['scene'].replace('/','__')/m/str(u)
def prepare(job):
    import numpy as np,cv2
    from benchmark_io import ffmpeg,video_info,decode_video
    from rendermark.speed_search_v9 import cache_traces
    cv2.setNumThreads(1)
    s,m,u,p=job
    p.parent.mkdir(parents=True,exist_ok=True)
    src=s['masters'][m]
    master=Path(src['path'])
    assert sha(master)==src['sha256']
    v=p.with_suffix('.mp4')
    trace=p.with_suffix('.npz')
    meta=p.with_suffix('.meta.json')
    if meta.exists():
        data=read(meta)
        assert data['master']==src and data['sha256']==sha(v) and data['trace_sha256']==sha(trace)
        return
    args=['-threads','2','-i',str(master),'-an','-vf',f'format=yuv444p,setpts=PTS/{u/100:.2f},fps=30','-c:v','libx264','-preset','medium','-crf','28','-pix_fmt','yuv420p','-threads','3',str(v)]
    ffmpeg(args)
    info=video_info(v)
    assert (info['width'],info['height'],info['fps'],info['pix_fmt'])==(1280,720,30,'yuv420p')
    frames,fps=decode_video(v)
    assert len(frames)==info['nb_frames']
    cache=cache_traces(frames,fps,objects=m=='unified')
    np.savez(trace,**{k:v for k,v in vars(cache).items() if v is not None})
    save(meta,dict(master=src,argv=args,sha256=sha(v),trace_sha256=sha(trace),video=info))
    print('ready',p,flush=True)
def prepare_all():
    import time
    pending=list(cases())
    with ProcessPoolExecutor(max_workers=9) as pool:
        deadline=time.monotonic()+3600
        futures=[]
        while pending:
            for j in pending[:]:
                s,m,u,p=j
                if (ROOT/s['masters'][m]['path']).exists():
                    futures.append(pool.submit(prepare,j))
                    pending.remove(j)
            for f in futures:
                if f.done(): f.result()
            if pending:
                if time.monotonic()>deadline: raise TimeoutError(pending[0])
                time.sleep(3)
        for f in as_completed(futures): f.result()
if __name__=='__main__' and sys.argv[1]=='prepare':
    prepare_all()
    sys.exit()

def score_all():
    import numpy as np,torch,time
    from rendermark import speed_search_cuda as cuda
    from rendermark.packet import MultiBitPacketConfig
    from rendermark.codec import bits_to_bytes
    assert torch.cuda.is_available()
    # Reuse exactly the CUDA search grid and the original global-only v7 z convention.
    class GlobalOnly(cuda.Synchronizer):
        def score_pair(self,cache,idx,keys):
            w,scale,raw,phase,peak=cuda._global(cache,idx,self.layout,cuda.v9._signs(keys))
            gn=self.global_null(w,scale)
            z=raw
            if gn is not None:
                null=np.round(gn.cpu().numpy(),12)
                obs=np.round(raw,12)
                p=(len(null)+1-cuda._ranks(null,obs))/(len(null)+1)
                constant=(null.min()==obs)&(null.max()==obs)
                z=np.where(constant,0.,-cuda.ref.ndtri(np.minimum(p,1-1/(len(null)+1))))
            score=cuda.v9.PilotScores(z,peak,np.zeros_like(phase,bool),phase)
            return {cuda.DRAWS:score,cuda.PREFIX:score}
    engines={'unified':cuda.engine('cuda'),'legacy':GlobalOnly('cuda')}
    keys=(MultiBitPacketConfig().key,*read(MAN)['wrong_keys'])
    assert len(keys)==101 and cuda.DRAWS==32768
    pending=list(cases())
    deadline=time.monotonic()+5400
    checked=False
    while pending:
        for job in pending[:]:
            s,m,u,p=job
            if not p.with_suffix('.meta.json').exists(): continue
            pending.remove(job)
            dest=p.with_suffix('.score.json')
            trace=p.with_suffix('.npz')
            if dest.exists():
                assert read(dest)['trace_sha256']==sha(trace)
                continue
            with np.load(trace) as z:
                cache=cuda.Traces(**dict(z))
            t=time.monotonic()
            result,n=engines[m].search(cache,keys)
            locks=result[cuda.DRAWS]
            bits,phase=cuda.decode(cache,keys[0],locks[0])
            if m=='legacy' and not checked:
                old=cuda.v9.search(cache,keys,methods=('legacy',))['legacy']
                assert all((a.score,a.phase,a.speed)==(b.score,b.phase,b.speed) for a,b in zip(old,locks)),(old[0],locks[0])
                print('CPU reference matched 101 legacy locks',flush=True)
                checked=True
            save(dest,dict(**asdict(locks[0]),wrong_scores=[l.score for l in locks[1:]],wrong_speeds=[l.speed for l in locks[1:]],
                           decoded_hex=bits_to_bytes(bits).hex(),decoded_phase=int(phase),trace_sha256=sha(trace),distinct_lengths=n))
            print('scored',p,round(time.monotonic()-t,2),flush=True)
        if pending:
            if time.monotonic()>deadline: raise TimeoutError(pending[0])
            time.sleep(2)
if __name__=='__main__' and sys.argv[1]=='score':
    score_all()
    sys.exit()

def pilot_reference():
    d={}
    for m,f in zip(METHODS,['results/speed_sync/speed_search_results_v9b.json','results/speed_sync/speed_search_results_v9.json']):
        rows=[{k:r[k] for k in ('scene','attack','speed','score','decoded_hex','verified_exact','input')} for r in read(f)['records']
              if r['method']==m and r['attack'] in [f'crf28_speed_{u:03d}' for u in SPEEDS]]
        assert len(rows)==18
        d[m]=dict(source=f,sha256=sha(f),rows=rows)
    save(OUT/'sync_pilot_reference.json',d)
def stats(rows):
    n=len(rows)
    wrong=sum(r['wrong_exceeds'] for r in rows)
    nw=sum(len(r['wrong_scores']) for r in rows)
    assert nw==100*n
    right=sum(32-r['bit_errors'] for r in rows)
    abs_milli=sum(r['error_milli'] for r in rows)
    return dict(n=n,detected=sum(r['detected'] for r in rows),exact=sum(r['exact'] for r in rows),
                verified_exact=sum(r['verified_exact'] for r in rows),correct_bits=right,bits=n*32,
                bit_accuracy=right/(n*32),speed_mae=abs_milli/(n*1000),absolute_error_sum_milli=abs_milli,
                wrong_exceeds=wrong,wrong_n=nw,wrong_fpr=wrong/nw)
def cpu_check(job):
    import numpy as np
    from rendermark import speed_search_v9b as ref
    from rendermark.packet import MultiBitPacketConfig
    from rendermark.codec import bits_to_bytes
    s,m,u,p=job
    keys=(MultiBitPacketConfig().key,*read(MAN)['wrong_keys'])
    with np.load(p.with_suffix('.npz')) as z:cache=ref.v9.Traces(**dict(z))
    if m=='unified':
        cpu=ref.search(cache,keys)[0][ref.DRAWS]
    else:
        cpu=ref.v9.search(cache,keys,methods=('legacy',))['legacy']
    bits,phase=ref.v9.decode(cache,keys[0],cpu[0])
    cuda=read(p.with_suffix('.score.json'))
    zs=[cuda['score'],*cuda['wrong_scores']]
    ss=[cuda['speed'],*cuda['wrong_speeds']]
    th=read(MAN)['speed_thresholds'][m]
    return dict(scene=s['scene'],method=m,ratio=u/100,trace_sha256=cuda['trace_sha256'],
                score_cpu=cpu[0].score,score_cuda=zs[0],decoded_cpu=bits_to_bytes(bits).hex(),decoded_cuda=cuda['decoded_hex'],
                max_abs_score_delta=max(abs(z-k.score) for z,k in zip(zs,cpu)),
                identical_scores=sum(z==k.score for z,k in zip(zs,cpu)),
                identical_speeds=sum(z==k.speed for z,k in zip(ss,cpu)),
                identical_decisions=sum((round(z,12)>th)==(round(k.score,12)>th) for z,k in zip(zs,cpu)),keys=len(keys))
def cpu_audit(boundary=False):
    original=read(OUT/'sync_pilot_reference.json')
    jobs=[]
    for s,m,u,p in cases():
        ref=next((r for r in original[m]['rows'] if r['scene']==s['scene'] and r['attack']==f'crf28_speed_{u:03d}'),None)
        new=read(p.with_suffix('.score.json'))
        if boundary:
            th=read(MAN)['speed_thresholds'][m]
            if any(abs(round(z,12)-th)<=0.03 for z in [new['score'],*new['wrong_scores']]):jobs.append((s,m,u,p))
            continue
        if ref is None:continue
        if any(new[k]!=ref[k] for k in ('score','speed','decoded_hex')):jobs.append((s,m,u,p))
    with ProcessPoolExecutor(max_workers=6 if boundary else 4) as pool:
        results=list(pool.map(cpu_check,jobs))
    print(results)
    save(WORK/('boundary.json' if boundary else 'cpu_audit.json'),results)
def report():
    import torch,scipy,numpy as np
    data=read(MAN)
    ref=read(OUT/'sync_pilot_reference.json')
    records=[]
    for s,m,u,p in cases():
        meta=read(p.with_suffix('.meta.json'))
        r=read(p.with_suffix('.score.json'))
        assert meta['master']==s['masters'][m] and meta['sha256']==sha(p.with_suffix('.mp4'))
        assert r['trace_sha256']==meta['trace_sha256']==sha(p.with_suffix('.npz'))
        th=data['speed_thresholds'][m]
        passed=round(r['score'],12)>th
        errors=bin(int(s['payload_hex'],16)^int(r['decoded_hex'],16)).count('1')
        de=abs(round(1000*r['speed'])-10*u)
        wrong=sum(round(v,12)>th for v in r['wrong_scores'])
        r.update(scene=s['scene'],method=m,engine=s['engine'],generator=s['generator'],payload_hex=s['payload_hex'],
                 master=meta.pop('master'),delivery=meta,attack=f'crf28_speed_{u:03d}',true_speed=u/100,
                 speed_abs_error=de/1000,error_milli=de,bit_errors=errors,bit_accuracy=1-errors/32,exact=errors==0,
                 verified_exact=passed and errors==0,detected=passed,decision_score=round(r['score'],12),wrong_exceeds=wrong)
        records.append(r)
    assert len({(r['method'],r['scene'],r['attack']) for r in records})==180
    table={}
    for m in METHODS:
        rows=[r for r in records if r['method']==m]
        groups={'all':stats(rows)}
        for u in SPEEDS:
            group=[r for r in rows if r['true_speed']==u/100]
            groups[f'{u/100:.2f}x']=stats(group)
            for g in ('GLM','Qwen','Manim'):
                groups[f'{u/100:.2f}x {g}']=stats([r for r in group if r['generator']==g])
        for g in ('GLM','Qwen','Manim','Probe 2 HTML'):
            groups[g]=stats([r for r in rows if g in (r['engine'],r['generator'])])
        table[m]=groups
        for old in ref[m]['rows']:
            row=next(r for r in rows if (r['scene'],r['attack'])==(old['scene'],old['attack']))
            old['clip_sha_matches']=row['delivery']['sha256']==old['input']['sha256']
            for field in ('speed','decoded_hex','verified_exact','score'):
                old[field+'_matches']=row[field]==old[field]
    shared=[s['scene'] for s in data['scenes'] if s['masters']['unified']['sha256']==s['masters']['legacy']['sha256']]
    protocol=dict(identical_master_pairs=shared,references=data['references'],wrong_keys=data['wrong_keys'],thresholds=data['speed_thresholds'],
                  decision='round(score, 12) > threshold, verified requires all 32 bits',global_draws=32768,object_draws=32768,
                  search='CUDA Synchronizer, global-only score_pair with legacy_z for RM-Global. Each key independently refines two coarse maxima.',
                  gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),scipy=scipy.__version__,numpy=np.__version__,
                  ffmpeg=subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0],
                  source_sha256={str(p):sha(p) for p in [Path(__file__).relative_to(ROOT),Path('experiments/global_features_v8.py'),Path('experiments/benchmark_io.py'),*sorted(Path('rendermark').glob('*.py'))]})
    audit_rows=read(WORK/'cpu_audit.json')
    boundary=read(WORK/'boundary.json')
    save(BASE.with_suffix('.json'),dict(protocol=protocol,summary=table,pilot_audit=ref,same_trace_cpu_audit=audit_rows,
                                      boundary_cpu_audit=boundary,records=records))
    lines=['# Unseen playback speeds on 30 scenes','',
           'Each of 30 frozen masters per receiver is delivered at three ratios using the Pilot FFmpeg command. Verification requires a strict p99 exceedance after 12-decimal rounding and all 32 bits correct. Mean absolute error is in playback-speed units.',
           '', 'The ratios are held out from calibration. The 100 wrong keys and 30 scenes repeat across conditions. The 9,000 trials per receiver measure transfer to unseen ratios and are correlated.','',
           f'{len(shared)} scenes have byte-identical marked masters across the two receivers. Both receivers were evaluated separately.','',protocol['ffmpeg']+' on '+protocol['gpu']+'.']
    for m,label in zip(METHODS,['RenderMark','RM-Global']):
        lines+=['',f"## {label} · frozen p99 {data['speed_thresholds'][m]:.12f}",'',
                '| Group | N | Detected | Exact | Verified | Correct bits | Bit accuracy | Speed MAE | Wrong-key FP | FPR |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for k,t in table[m].items():
            lines.append(f"| {k} | {t['n']} | {t['detected']} | {t['exact']} | {t['verified_exact']} | {t['correct_bits']}/{t['bits']} | {t['bit_accuracy']:.6%} | {t['speed_mae']:.9f} | {t['wrong_exceeds']}/{t['wrong_n']} | {t['wrong_fpr']:.6%} |")
        audit=ref[m]['rows']
        lines+=['','Six-scene pilot comparison across 18 clips. '+', '.join(f"{sum(r[f+'_matches'] for r in audit)}/18 {f.replace('_',' ')} matches" for f in ('clip_sha','score','speed','decoded_hex','verified_exact'))+'.']
    lines+=['','## Same-trace control','',
            'The pilot comparisons use freshly encoded cloud clips. The FFmpeg command matches Pilot but the delivery file hashes differ. Every pilot case with a changed score, speed or decoded message was rerun using the frozen CPU search on the very same cloud trace, including 100 wrong keys per clip. This separates implementation differences from changes in the input traces.','',
            '| Scene | Receiver | Ratio | CUDA z | CPU z | Same payload | Same scores / 101 | Same speeds / 101 | Same decisions / 101 |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in audit_rows:
        lines.append(f"| {r['scene']} | {r['method']} | {r['ratio']} | {r['score_cuda']:.12f} | {r['score_cpu']:.12f} | {r['decoded_cpu']==r['decoded_cuda']} | {r['identical_scores']} | {r['identical_speeds']} | {r['identical_decisions']} |")
    lines+=['','## Cutoff sensitivity check','',
            'The frozen CPU search also reran all 101 keys for each delivery where any rounded CUDA score was within 0.03 of its cutoff, including ties. This check does not alter the reported CUDA measurements.','',
            '| Receiver | Clips | Key trials | Equal scores | Equal speed | Equal decisions | Max absolute score delta |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        a=[r for r in boundary if r['method']==m]
        expected=sum(any(abs(round(v,12)-data['speed_thresholds'][m])<=.03 for v in [r['score'],*r['wrong_scores']]) for r in records if r['method']==m)
        assert len(a)==expected
        lines.append(f"| {m} | {len(a)} | {sum(r['keys'] for r in a)} | {sum(r['identical_scores'] for r in a)} | {sum(r['identical_speeds'] for r in a)} | {sum(r['identical_decisions'] for r in a)} | {max((r['max_abs_score_delta'] for r in a),default=0.):.9g} |")
    lines+=['','## Individual deliveries','','| Scene | Receiver | True | Estimated | Score | Correct bits | Verified | Wrong FP / 100 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append(f"| {r['scene']} | {r['method']} | {r['true_speed']:.2f} | {r['speed']:.3f} | {r['score']:.12f} | {32-r['bit_errors']} | {int(r['verified_exact'])} | {r['wrong_exceeds']} |")
    BASE.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print({m:table[m]['all'] for m in METHODS})
if __name__=='__main__':
    {'pilot_reference':pilot_reference,'report':report,'cpu_audit':cpu_audit,'boundary':lambda:cpu_audit(True)}[sys.argv[1]]()
