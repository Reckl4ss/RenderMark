"""Six-scene offline evaluation. Use .venv_gpu/bin/python -B with caffeinate -i."""
import run_stress_pilot_v9 as pilot  # activates offline guard
from run_stress_pilot_v9 import ROOT, v8, read, save, require, inputs, decision_score
import os, time, subprocess, math, sys, hashlib, json
from functools import lru_cache
from pathlib import Path
import numpy as np

OUT=ROOT/'outputs_v9_killer'
CK=ROOT/'ckpts_v9'
OLD=tuple(pilot.TH)
NEW=('trustmark_q','rivagan','dwtdctsvd')
METHODS=OLD+NEW
CONTROL=('rot180_crf28','hqdn3d_spatial_crf28','pip_overlay_crf28','hevc_crf30')
BM='bm3d_crf28'
VAE=('vae_regen_crf28','vae_regen_n01_crf28')
COMP='compressai_q3_crf28'
SR='realesrgan_wash_crf28'
WASH='unmarker_wash_crf28'
AI=(*VAE,COMP,SR,WASH)
ATTACKS=('native','crf28',*AI,BM,*CONTROL)
FILTER='bm3d=sigma=10:block=8:bstep=8:group=4:range=5:mstep=2:planes=7'
fp=v8.fingerprint

def folder(s,m):
    return OUT/'shots'/s.slug/m

def clean(s):
    p=v8.clean_master(s)
    require(fp(p)==inputs()[1][s.id]['quality']['unified']['clean_master'],p)
    return p

def master(s,m):
    if m in OLD: return pilot.master(s.id,m)
    p=folder(s,m)/'native.mp4'
    require(fp(p)==read(p.with_suffix('.json'))['input'],p)
    return p

def video(s,path):
    frames,fps=v8.decode_video(path)
    require(fps==30 and frames.shape==(s.config.num_frames,720,1280,3),path)
    return frames

def probe(s,path,native=False):
    if native:
        v8.validate_master(path,s.config.num_frames)
        d=v8.video_info(path)
        d.update(bytes=path.stat().st_size,bit_rate=int(pilot.cmd('ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=bit_rate','-of','csv=p=0',str(path))))
    else:
        d=pilot.probe(path)
        require((d['width'],d['height'],d['nb_frames'])==(1280,720,s.config.num_frames),path)
    return d

def encode(s,m,a,frames=None,params=None):
    src=master(s,m)
    dest=folder(s,m)/(a+'.mp4')
    meta=dest.with_suffix('.json')
    dest.parent.mkdir(parents=True,exist_ok=True)
    pending=dest.with_suffix('.pending.mp4')
    if a in CONTROL:
        options=pilot.encoding(a)
    else:
        vf='format=yuv444p'+(','+FILTER if a==BM else '')
        options=['-an','-vf',vf,'-c:v','libx264','-preset','medium','-crf','28','-pix_fmt','yuv420p','-threads','3']
    srcargs=['-threads','2','-i',str(src)] if a not in AI else ['-f','rawvideo','-pixel_format','rgb24','-video_size','1280x720','-framerate','30','-i','-']
    cmd=['ffmpeg','-nostdin','-v','error','-y','-filter_threads','3',*srcargs,*options,str(pending)]
    if meta.exists():
        row=read(meta)
        require(row['master']==fp(src) and row['input']==fp(dest) and row['argv']==cmd and row['parameters']==params,meta)
        return row
    t=time.monotonic()
    if a in AI: require(frames is not None and frames.shape==(s.config.num_frames,720,1280,3) and frames.dtype==np.uint8,a)
    subprocess.run(cmd,input=None if frames is None else memoryview(np.ascontiguousarray(frames)).cast('B'),check=True,timeout=600)
    pending.replace(dest)
    elapsed=time.monotonic()-t
    row=dict(master=fp(src),input=fp(dest),argv=cmd,parameters=params,encode_seconds=elapsed,video=probe(s,dest))
    save(meta,row)
    print(s.slug,m,a,round(elapsed,2),flush=True)
    return row

def bmtest():
    s=inputs()[0][0]
    row=encode(s,'unified',BM)
    n=s.config.num_frames
    x=pilot.sample(master(s,'unified'),n)
    y=pilot.sample(ROOT/row['input']['path'],n)
    psnr=pilot.psnr(x,y)
    test=dict(**row,psnr_db=psnr,frames=n,filter=FILTER)
    save(OUT/'bm3d_benchmark_v9.json',test)
    print(test)
    require(psnr>27 and row['encode_seconds']<180,test)

def embed(s,m,net):
    from stress_baselines_v9 import code
    p=folder(s,m)/'native.mp4'
    meta=p.with_suffix('.json')
    coded=code(m,s.payload,v8.KEY)
    spec=dict(clean=fp(clean(s)),payload_hex=v8.bits_to_bytes(s.payload).hex(),coded_bits=coded.tolist())
    if meta.exists():
        require(read(meta)['spec']==spec and master(s,m)==p,p)
        return
    x=video(s,clean(s))
    y=np.empty_like(x)
    net.embed(x[:net.batch],coded)
    t=time.monotonic()
    for i in range(0,len(x),net.batch):
        y[i:i+net.batch]=net.embed(x[i:i+net.batch],coded)
    ms=(time.monotonic()-t)*1000/len(x)
    del x
    v8.encode_master(p,y)
    require(np.array_equal(y,video(s,p)),p)
    save(meta,dict(spec=spec,input=fp(p),ms_per_frame=ms,batch=net.batch,video=probe(s,p,True)))
    print(s.slug,m,ms,flush=True)

def cpu_controls(m):
    for s in inputs()[0]:
        for a in ('crf28',*CONTROL,BM): encode(s,m,a)

@lru_cache(None)
def pilot_map():
    d=read(pilot.OUT/'pilot_results_v9.json')
    require(d['thresholds']==pilot.TH and [s['scene'] for s in d['scenes']]==list(pilot.IDS),'pilot')
    return {(r['scene'],r['method'],r['attack']):r for r in d['records']}

def lookup(s,m,a):
    if a=='clean': return clean(s),None
    frozen=None
    if m in OLD and a in CONTROL:
        frozen=pilot_map()[s.id,m,a]
        require(frozen['master']==fp(master(s,m)) and frozen['filter']==pilot.encoding(a)[2],a)
    elif m in OLD and a in ('native','crf28'):
        frozen=inputs()[1][s.id]['scores'][m][a]
    if frozen:
        p=ROOT/frozen['input']['path']
        require(fp(p)==frozen['input'],p)
        return p,frozen
    p=folder(s,m)/(a+'.mp4')
    if not p.with_suffix('.json').exists(): return None,None
    meta=read(p.with_suffix('.json'))
    require(meta['input']==fp(p) and (a=='native' or meta['master']==fp(master(s,m))),p)
    return p,None

def quality(s,m):
    p=folder(s,m)/'quality.json'
    if p.exists(): return read(p)
    src,wm=clean(s),master(s,m)
    if m in OLD:
        q=inputs()[1][s.id]['quality'][m]
        require(q['clean_master']==fp(src) and q['marked_master']==fp(wm),wm)
        r={name:q[name] for name in ('psnr_db','ssim','flat_var_mean','spatial_samples')}
        r['ms_per_frame']=None
        if m in pilot.NN: r['frozen_wall_ms_inc_io']=inputs()[1][s.id]['embeddings'][m]['embed_wall_seconds']*1000/s.config.num_frames
    else:
        import cv2
        cv2.setNumThreads(2)
        from eval_visual_suite_v7 import flat_mask,sample_indices,compute_ssim
        x,y=video(s,src),video(s,wm)
        idx=sample_indices(len(x))[0]
        sq=sum(cv2.norm(a,b,cv2.NORM_L2SQR) for a,b in zip(x,y))
        var=[]
        for i in idx:
            mask=flat_mask(x[i])
            luma=y[i]@np.array([.299,.587,.114])
            v=cv2.blur(luma*luma,(5,5))-cv2.blur(luma,(5,5))**2
            if mask.any(): var.append(float(np.maximum(v[mask]-1e-8,0).mean()))
        r=dict(psnr_db=10*math.log10(255**2*x.size/sq) if sq else 99.,ssim=compute_ssim(x[idx],y[idx],len(idx)),
               flat_var_mean=float(np.mean(var)),spatial_samples=idx.tolist(),ms_per_frame=read(wm.with_suffix('.json'))['ms_per_frame'])
    r.update(clean=fp(src),marked=fp(wm))
    save(p,r)
    return r

def keys(s):
    prefix = os.environ.get('RENDERMARK_PILOT_PREFIX', 'pilot-wrong')
    return [v8.KEY]+[f'{prefix}/{s.id}/{i}' for i in range(500)]

def new_scores(s,m,frames,net):
    from stress_baselines_v9 import evidence
    _,ix,count=np.unique([hashlib.sha256(x).hexdigest() for x in frames],return_index=True,return_counts=True)
    logits=np.concatenate([net.detect(frames[ix[i:i+net.batch]]) for i in range(0,len(ix),net.batch)])
    avg=np.average(logits,axis=0,weights=count)
    soft,sc=evidence(m,avg,s.payload,keys(s))
    return dict(score=float(sc[0]),wrong_scores=sc[1:].tolist(),decoded_hex=v8.bits_to_bytes(soft>0).hex(),
                raw_logits=avg.tolist(),soft_scores=soft.tolist(),unique_frames=len(ix))

def infer(s,m,frames,net):
    if m in NEW: return new_scores(s,m,frames,net)
    if m in pilot.RM:
        d=pilot.rm_rows(frames,30,s.config,np.zeros(32,dtype=np.uint8),requested=(m,))[m]
        return {k:d[k] for k in ('decoded_hex','score','selected_branch','raw_channel_llrs','global_p','object_p') if k in d}
    import torch
    with torch.inference_mode(): raw,n=v8.neural_logits(net[0],frames,net[1])
    soft=v8.combine_repetition(raw,v8.KEY)
    return dict(score=v8.repetition_score(raw,v8.KEY),decoded_hex=v8.bits_to_bytes(soft>0).hex(),
                raw_logits=raw.tolist(),soft_scores=soft.tolist(),unique_frames=n)

def model(m):
    if m in pilot.RM: return None
    import torch
    torch.set_num_threads(2)
    import stress_baselines_v9 as b
    if m in NEW: return dict(zip(NEW,(b.TrustMark,b.Riva,b.DWT)))[m]()
    return v8.load_neural_model(m,ROOT/'ckpts','mps')

def scorepath(s,m,a): return folder(s,m)/'scores'/(a+'.json')

def score_batch(m,attacks,available=False):
    net=None
    for s in inputs()[0]:
        ref=None
        if m in NEW and not (folder(s,m)/'native.json').exists() and available: continue
        for a in attacks:
            dest=scorepath(s,m,a)
            path,fr=lookup(s,m,a)
            if path is None and available: continue
            require(path is not None,(s.id,m,a))
            if dest.exists():
                require(read(dest)['input']==fp(path),dest)
                if not isinstance(read(dest).get('psnr_db'),str): continue
            if a=='native': quality(s,m)
            if fr:
                r={k:fr[k] for k in ('score','decoded_hex','raw_channel_llrs','raw_logits','soft_scores','selected_branch') if k in fr}
                r['reused']='v9_pilot' if a in CONTROL else 'v8_fairness'
            elif a=='clean' and m in OLD:
                f=inputs()[1][s.id]['clean'][m]
                require(f['source']==fp(path),path)
                r=dict(score=f['score'],reused='v8_fairness')
            else:
                if net is None: net=model(m)
                frames=video(s,path)
                r=infer(s,m,frames,net)
            if a in ('clean','native'): psnr=None
            elif fr and a in CONTROL and isinstance(fr['psnr_db'],float): psnr=fr['psnr_db']
            else:
                if ref is None: ref=pilot.sample(master(s,m),s.config.num_frames)
                yy=pilot.sample(path,s.config.num_frames) if fr else frames[np.rint(np.linspace(0,len(frames)-1,16)).astype(int)]
                psnr=pilot.psnr(ref,yy)
            if not fr and (a!='clean' or m in NEW): del frames
            r.update(scene=s.id,method=m,attack=a,input=fp(path),master=fp(master(s,m)),payload_hex=v8.bits_to_bytes(s.payload).hex(),
                     psnr_db=psnr,video=probe(s,path,a in ('native','clean')),decision_score=decision_score(r['score']))
            if a!='clean':
                errors=bin(int(r['payload_hex'],16)^int(r['decoded_hex'],16)).count('1')
                r.update(post_ecc_bit_accuracy=1-errors/32,exact=errors==0)
            save(dest,r)
            print('scored',s.slug,m,a,r.get('exact'),flush=True)
    if 'torch' in sys.modules:
        import torch
        del net
        torch.mps.empty_cache()

def attack_batch(group,methods=METHODS,scenes=None):
    import stress_attacks_v9 as engines
    import torch
    cls={COMP:engines.Factorized,SR:engines.ESRGAN,WASH:engines.Spectral,VAE[0]:engines.VAE}[group]
    names=VAE if group==VAE[0] else (group,)
    model_obj=None
    for s in scenes or inputs()[0]:
        seed=990000+1000*pilot.IDS.index(s.id)
        for m in methods:
            if m in NEW and not (folder(s,m)/'native.json').exists(): raise ValueError('Missing master')
            spec=dict(implementation=cls.__name__,seed_base=seed,precision='fp16' if group in (SR,VAE[0]) else 'fp32',
                      model=fp(next(CK.glob({COMP:'bmshj*.tar',SR:'Real*.pth',VAE[0]:'*.safetensors'}[group])))
                      if group!=WASH else fp(Path.home()/'.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth'),
                      protocol={COMP:'MSE Q3 GDN median round and decode',SR:'area x0.5, anime_6B x4, Lanczos4 x0.5',
                                WASH:'spectral gain 1 to 0.55 from 0.045 to 0.255 cycles/px, bilateral(7,25,2), Alex LPIPS <=0.02',
                                VAE[0]:'posterior mode z and z+0.10*N(0,1), unscaled latent, identical seed per scene and frame'}[group])
            if all((folder(s,m)/(a+'.json')).exists() for a in names):
                for a in names: encode(s,m,a,params=spec)
                continue
            if model_obj is None: model_obj=cls()
            if group==WASH: model_obj.values=[]
            x=video(s,master(s,m))
            output=[np.empty_like(x) for _ in names]
            by_hash={}
            t=time.monotonic()
            for i,frame in enumerate(x):
                sig=hashlib.sha256(frame).digest()
                if group!=VAE[0] and sig in by_hash:
                    output[0][i]=output[0][by_hash[sig]]
                else:
                    ys=model_obj(x[i:i+1],seed+i)
                    require(len(ys)==len(output),group)
                    for buf,arr in zip(output,ys):
                        require(arr.shape==x[i:i+1].shape and arr.dtype==np.uint8,group)
                        buf[i]=arr[0]
                    by_hash[sig]=i
                if i%20==0:
                    print('processing',s.slug,m,group,i,len(x),round(time.monotonic()-t,2),flush=True)
            elapsed=time.monotonic()-t
            stats=dict(elapsed_s=elapsed,unique_frames=len(by_hash),frames=len(x),driver_bytes=torch.mps.driver_allocated_memory())
            if group==WASH: stats['lpips_trials_accepted']=model_obj.values
            for a,buf in zip(names,output):
                stats[a+'_before_codec_db']=pilot.psnr(x[::12],buf[::12])
                encode(s,m,a,frames=buf,params=spec)
            save(folder(s,m)/'timing'/(group+'.json'),stats)
            del x,output,buf
            torch.mps.empty_cache()
    del model_obj
    torch.mps.empty_cache()

def wrong_calibration(rows):
    z=np.sort([decision_score(v) for row in rows for v in row['wrong_scores']])
    require(len(z)==len(rows)*500 and np.isfinite(z).all(),'calibration')
    rank=(99*len(z)+99)//100
    t=float(z[rank-1])
    return dict(threshold=t,wrong_n=len(z),rank=rank,wrong_exceeds=int((z>t).sum()),wrong_fpr=float((z>t).mean()),
                ties_at_threshold=int((z==t).sum()),clip_n=len(rows),attacks=sorted({r['attack'] for r in rows}),
                unique_keys=500*len({r['scene'] for r in rows}))

def audit(s,m,a,r):
    require((r['scene'],r['method'],r['attack'])==(s.id,m,a),a)
    require(r['payload_hex']==inputs()[1][s.id]['payload_hex'] and r['master']==fp(master(s,m)),s.id)
    require(fp(ROOT/r['input']['path'])==r['input'] and r['video']['nb_frames']==s.config.num_frames,a)
    if m in NEW:
        from stress_baselines_v9 import evidence
        soft,scores=evidence(m,r['raw_logits'],s.payload,keys(s))
        require(np.allclose(scores,[r['score'],*r['wrong_scores']],atol=1e-12,rtol=0),a)
        require(v8.bits_to_bytes(soft>0).hex()==r['decoded_hex'],a)
    elif a!='clean' and m in pilot.NN:
        raw=np.asarray(r['raw_logits'])
        require(inputs()[1][s.id]['embeddings'][m]['checkpoint']==fp(ROOT/'ckpts'/v8.MODEL_CHECKPOINTS[m]),m)
        require(abs(v8.repetition_score(raw,v8.KEY)-r['score'])<1e-12,a)
        require(v8.bits_to_bytes(v8.combine_repetition(raw,v8.KEY)>0).hex()==r['decoded_hex'],a)
    elif a!='clean':
        from rendermark.codec import decode_payload_symbols
        from score_rendermark_v8 import normalized_global_llrs
        raw=np.asarray(r['raw_channel_llrs'])
        require(raw.shape==(64,) and np.isfinite(raw).all(),a)
        if r.get('selected_branch','global')=='global': raw=normalized_global_llrs(raw)
        decoded,_=decode_payload_symbols(raw,v8.KEY)
        require(v8.bits_to_bytes(decoded).hex()==r['decoded_hex'],(s.id,m,a))
    if a!='clean':
        acc=1-bin(int(r['decoded_hex'],16)^int(r['payload_hex'],16)).count('1')/32
        require(r['post_ecc_bit_accuracy']==acc and (acc==1)==r['exact'],a)
    require(decision_score(r['score'])==r['decision_score'],a)
    json.dumps(r,allow_nan=False)

def timings():
    from dataclasses import replace
    from rendermark.packet import build_multibit_schedule
    from rendermark.hybrid_v7 import object_config
    for m in OLD:
        net=None
        for s in inputs()[0]:
            p=folder(s,m)/'speed.json'
            if p.exists(): continue
            if m in pilot.RM:
                d=inputs()[1][s.id]['route']
                beta=d['ch2_betas' if m=='unified' else 'legacy_betas']
                cfg=replace(s.config,ch2_beta_y=beta[0],ch2_beta_c=beta[1],adaptive_luminance=False)
                if m=='unified' and d['mode']=='object_zero_mean': cfg=object_config(cfg)
                build_multibit_schedule(cfg,s.payload)
                t=time.monotonic()
                for _ in range(100): build_multibit_schedule(cfg,s.payload)
                ms=(time.monotonic()-t)*10/s.config.num_frames
                save(p,dict(schedule_ms_per_frame=ms,scope='Packet and timestamp generation only, excluding renderer and paint.'))
            else:
                import torch
                from types import MethodType
                if not net:
                    net,device=model(m)
                    net.attenuation.jnd_la=MethodType(v8.jnd_luminance_without_indexing,net.attenuation)
                x=video(s,clean(s))
                bits=v8.encode_repetition(s.payload,v8.KEY).astype('float32')
                with torch.inference_mode():
                    v8.embed_neural(net,x[:16],bits,device)
                    t=time.monotonic()
                    y=v8.embed_neural(net,x,bits,device)
                    ms=(time.monotonic()-t)*1000/len(x)
                del x
                cmp=video(s,master(s,m))
                save(p,dict(ms_per_frame=ms,replay_equal=bool(np.array_equal(cmp,y)),scope='In-memory replay, frozen master retained.'))
                del cmp,y
        if net is not None:
            del net
            torch.mps.empty_cache()

def independent():
    from measure_attack_strength_v8 import sample_frames
    # Separate ffmpeg selection and integer sum, bypass the original PSNR code.
    rows=[]
    for i,m in enumerate(METHODS):
        s=inputs()[0][i%6]
        for a in ('crf28',BM,*AI):
            p=scorepath(s,m,a)
            if not p.exists(): continue
            dest=folder(s,m)/'checks'/(a+'.json')
            row=read(p)
            if dest.exists() and read(dest)['input']==row['input']:
                rows.append(read(dest))
                continue
            path=ROOT/row['input']['path']
            idx=np.rint(np.linspace(0,s.config.num_frames-1,16)).astype(int)
            x,y=[sample_frames(f,v8.video_info(f),idx) for f in (master(s,m),path)]
            sq=sum(int(np.square(r.astype('int32')-w).sum(dtype='int64')) for r,w in zip(x,y))
            z=10*math.log10(255**2*x.size/sq)
            require(abs(row['psnr_db']-z)<1e-6,(m,a,z,row['psnr_db']))
            require(hashlib.sha256(path.read_bytes()).hexdigest()==row['input']['sha256'],path)
            result=dict(method=m,scene=s.id,attack=a,psnr_db=z,input=row['input'])
            save(dest,result)
            rows.append(result)
    return rows

def disk(root):
    files=[p for p in root.rglob('*') if p.is_file() and not p.name.endswith('.tmp')]
    return dict(files=len(files),bytes=sum(p.stat().st_size for p in files),
                allocated_bytes=sum(p.stat().st_blocks*512 for p in files))

def avg(seq):
    a=[v for v in seq if isinstance(v,(float,int))]
    return float(np.mean(a)) if a else None

def report(final=False):
    import fcntl
    with (OUT/'report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _report(final)

def _report(final):
    records=[]
    q=[]
    checks=[]
    for s in inputs()[0]:
        for m in METHODS:
            d=folder(s,m)
            if (d/'quality.json').exists():
                row=read(d/'quality.json')
                if (d/'speed.json').exists(): row.update(read(d/'speed.json'))
                require(row['clean']==fp(clean(s)) and row['marked']==fp(master(s,m)),d)
                q.append(dict(scene=s.id,method=m,**row))
            for a in (*ATTACKS,'clean'):
                path=scorepath(s,m,a)
                if path.exists():
                    row=read(path)
                    audit(s,m,a,row)
                    (checks if a=='clean' else records).append(row)
    calibration=dict(inputs()[2])
    for m in NEW:
        cal=[r for r in records if r['method']==m and r['attack']!='native']
        if not cal: continue
        calibration[m]=wrong_calibration(cal)
    for r in records+checks:
        if r['method'] in calibration:
            r['threshold']=calibration[r['method']]['threshold']
            r['detected']=r['decision_score']>r['threshold']
            if r['attack']!='clean': r['verified_exact']=r['exact'] and r['detected']
    for m in METHODS:
        if m not in calibration: continue
        cc=[r for r in checks if r['method']==m]
        calibration[m].update(clean_n=len(cc),clean_false_positives=sum(r['detected'] for r in cc))
    summary={}
    for a in ATTACKS:
        group={}
        for m in METHODS:
            rows=[r for r in records if r['method']==m and r['attack']==a]
            if not rows: continue
            group[m]=dict(n=len(rows),exact=sum(r['exact'] for r in rows),
                detected=sum(r['detected'] for r in rows) if m in calibration else None,
                verified_exact=sum(r['verified_exact'] for r in rows) if m in calibration else None,
                mean_bit_accuracy=avg(r['post_ecc_bit_accuracy'] for r in rows),
                psnr_db=avg(r['psnr_db'] for r in rows),kbps=avg(r['video']['bit_rate']/1000 for r in rows))
        summary[a]=group
    clips=[dict(**fp(p),bytes=p.stat().st_size) for p in sorted(OUT.rglob('*.mp4')) if not p.name.endswith('.pending.mp4')]
    expected=len(ATTACKS)*len(METHODS)*6
    if final:
        require(len(records)==expected and len(checks)==len(q)==42,'Incomplete final matrix')
        require(len(clips)==expected-24*(len(CONTROL)+2) and not list(OUT.rglob('*.pending.mp4')),'MP4 count')
        require(all(calibration[m]['wrong_n']==33000 and calibration[m]['wrong_fpr']<=.01 for m in NEW),'calibration')
        require(all(isinstance(r['psnr_db'],float) for r in records if r['attack']!='native'),'PSNR')
    validation=independent() if final else [read(p) for p in OUT.glob('shots/*/*/checks/*.json')]
    if final: require(len(validation)==49,'checks')
    data=dict(status='complete' if final else 'interim',completed=len(records),expected=expected,
        protocol=dict(scenes=pilot.IDS,methods=METHODS,attacks=ATTACKS,wrong_keys='pilot-wrong/{scene}/{0..499}, same set over attacks',
                      rule='nearest-rank 99th percentile, round(score,12) > threshold. Native and clean excluded.',
                      trustmark_q='key-only 3-fold soft agreement over 96 bits, 4 fixed zero bits ignored',
                      rivagan='known-payload cosine after XOR unmask, raw ONNX responses minus 0.52',
                      dwtdctsvd='known-payload cosine after XOR unmask, U-band block vote proportions minus 0.5',
                      ffmpeg=pilot.cmd('ffmpeg','-version').splitlines()[0],bm3d=FILTER,
                      reference=[fp(p) for p in [pilot.REF,pilot.OUT/'pilot_results_v9.json',OUT/'download_manifest_v9.json']],
                      code=[fp(ROOT/"experiments"/name) for name in ['run_stress_killer_v9.py','stress_attacks_v9.py','stress_baselines_v9.py','stress_download_v9.py']]),
        summary=summary,quality=q,calibration=calibration,clean=checks,records=records,mp4=clips,
        independent_checks=validation,disk=dict(cache=disk(CK)),download_MB=read(OUT/'download_manifest_v9.json')['total_MB'])
    tmp=OUT/'killer_summary_v9.md.tmp'
    tmp.write_text(markdown(data))
    tmp.replace(OUT/'killer_summary_v9.md')
    for _ in range(4):
        data['disk']['outputs']=disk(OUT)
        save(OUT/'killer_results_v9.json',data)
        if data['disk']['outputs']==disk(OUT): break
    print(data['status'],len(records),expected,len(q),len(checks),flush=True)
 
def markdown(data):
    rows=data['summary']
    def num(x,places=2):
        return '—' if x is None else f'{x:.{places}f}'
    def table(head,body):
        return ['| '+' | '.join(head)+' |','|'+'---|'*len(head),*['| '+' | '.join(map(str,r))+' |' for r in body],'']
    def matrix(title,func):
        return ['## '+title,'',*table(['Attack',*METHODS],[[a,*[func(rows[a][m]) if m in rows[a] else '—' for m in METHODS]] for a in ATTACKS])]
    lines=['# Six-scene · Six-scene watermark stress test','',
           f"**{data['status'].upper()}** · {data['completed']}/{data['expected']} scene–method–attack records. "
           f"{len(data['clean'])}/42 clean checks. Downloads total {data['download_MB']:.6f} MB.",'']
    if data['status']!='complete':
        lines+=['**Work in progress.** Missing cells have no result. Counts include only completed clips. '
                'New thresholds and verification counts remain provisional until all 11 non-native attacks have run.','']
    lines+=['Each cell shows exact 32-bit recovery, then exact recovery passing the threshold, then the number tested. '
            'Only compare complete six-clip groups. The last two methods require a registered payload to verify a claim.','']
    lines+=matrix('Exact / verified exact / tested',lambda d:f"{d['exact']} / {num(d['verified_exact'],0)} / {d['n']}")
    lines+=matrix('Detection or registered-payload verification',lambda d:f"{num(d['detected'],0)}/{d['n']}")
    lines+=matrix('Mean recovered bit accuracy (%)',lambda d:num(100*d['mean_bit_accuracy'],1))
    lines+=['## Native quality and embedding time','']
    q=[]
    for m in METHODS:
        subset=[r for r in data['quality'] if r['method']==m]
        q.append([m,len(subset),*[num(avg(r.get(k) for r in subset),n) for k,n in
          [('psnr_db',2),('ssim',6),('flat_var_mean',6),('ms_per_frame',3),('schedule_ms_per_frame',5)]]])
    lines+=table(['Method','n','PSNR dB','SSIM','FlatVar','Embedding ms/frame','Schedule only ms/frame'],q)
    lines+=['Native PSNR uses full RGB video against the frozen lossless clean master. Luma SSIM and mean 5×5 luma variance '
            'on clean 19×19 constant-color regions follow Stage 8B on 16 frames. In-memory embedding times exclude file I/O, '
            'include host transfers and can reflect concurrent load. RenderMark is embedded during rendering. Only schedule generation '
            'can be isolated here. It excludes rendering, route probing and paint application. Meta times use replay, retaining the frozen outputs.','',
            '## One-percent empirical wrong-key thresholds','']
    cal=[]
    for m,c in data['calibration'].items():
        cal.append([m,num(c['threshold'],12),c['wrong_n'],c['wrong_exceeds'],num(100*c['wrong_fpr'],4),f"{c['clean_false_positives']}/{c['clean_n']}"])
    lines+=table(['Method','Threshold','Trials','FP','Empirical %','Clean FP'],cal)
    lines+=['The four original thresholds are frozen from 30 scenes. Each new method uses 500 distinct wrong keys per scene, '
            'reused across attacked clips. The nearest-rank 99th percentile excludes native and clean clips. Decisions use '
            'round(score, 12) > threshold. The empirical fraction is in-sample. Repeated keys and related clips are dependent. '
            'Six correct-key clean checks provide a small sanity test.','']
    lines+=matrix('Attack PSNR against the corresponding marked master (dB)',lambda d:num(d['psnr_db']))
    lines+=['RGB measurements use the pilot’s 16 equally spaced frame indices. Rotation and PiP use unaligned pixels, '
            'so displacement dominates these values. Native self-comparison is omitted.','']
    lines+=matrix('Mean video stream bitrate (kbit/s)',lambda d:num(d['kbps'],1))
    lines+=['## Interpretation and limits','',
        '- All methods share the same six frozen payloads and 30 fps geometry. Stage 8B supplies original native and CRF 28 scores. '
        'Pilot pilot supplies rotation, spatial HQDN3D, PiP and HEVC controls. All other treatments use H.264 medium CRF 28 and 4:2:0 output.',
        '- [TrustMark-Q](https://github.com/adobe/trustmark) uses the official encoder and decoder modules, strength 1, 96 keyed repetition bits '
        'and four zero bits. Signed raw logits are averaged over frames before soft combining. The score measures normalized within-triplet agreement.',
        '- [RivaGAN and DWT-DCT-SVD](https://github.com/ShieldMnt/invisible-watermark) use a fixed keyed XOR on 32 bits. RivaGAN uses the ONNX '
        'weights as spatial convolutions on MPS, checked against ONNX Runtime. DWT uses the package encoder and U-channel block votes. '
        'Each detector averages every frame with duplicate counts preserved. Verification uses normalized correlation with a registered payload. '
        'These channels have no spare bits for a blind key-only check. Exact recovery is reported separately.',
        '- [SD-VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse) uses posterior mode with either zero noise or independent Gaussian noise '
        'of σ=0.10 in unscaled latent space, matched across methods by frame. This is a regeneration variant, without a diffusion denoiser. '
        'On the first 720p test image the noisy path reached about 31.1 dB before compression. Small glyphs show distortion.',
        '- [CompressAI](https://github.com/InterDigitalInc/CompressAI) uses the official MSE factorized prior Q3 checkpoint and pure PyTorch evaluation '
        'with learned-median quantization. Entropy coding is omitted. The installed package imports point-cloud training dependencies and requests NumPy <2. '
        'The adapter avoids changing the local scientific stack.',
        '- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) uses area half-sizing, the anime 6B ×4 model, then Lanczos4 to 720p. '
        'BM3D uses FFmpeg '+FILTER+'.',
        '- The unmarker_wash_crf28 label identifies a **Spectral-LPIPS Wash proxy**. [Official UnMarker](https://github.com/andrekassis/ai-watermark) '
        'requires CUDA 12 and a high-memory NVIDIA GPU. The proxy edits 2D spectral magnitude with phase preserved and applies a bilateral filter. '
        'A discrete line search constrains pre-encode full-frame AlexNet LPIPS to 0.02. It omits the original two-stage adversarial optimization.',
        '- Optional StegaStamp was skipped because the [upstream release](https://github.com/tancik/StegaStamp) targets TensorFlow. '
        'RIFE was deferred to prioritize full-frame core attacks. No diffusion UNet or VINE weights were fetched.',
        f"- Validation includes {len(data['independent_checks'])} independent PSNR and hash rechecks. Per-clip evidence, absolute counts, file sizes, "
        'SHA-256 values and sampled checks are in killer_results_v9.json. Results are descriptive for six scenes only.','']
    return '\n'.join(lines)

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['all','embed','control','score','report','final','timing','check','ai'])
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS)
    parser.add_argument('--attacks',nargs='+',choices=(*ATTACKS,'clean'),default=('native','clean',*ATTACKS[1:]))
    parser.add_argument('--available',action='store_true')
    args=parser.parse_args()
    phase=args.phase
    if phase=='report': return report()
    if phase=='final': return report(True)
    if phase=='timing': return timings()
    if phase=='check': return independent()
    if phase in ('all','embed'):
        for m in args.methods:
            if m in NEW:
                net=model(m)
                for s in inputs()[0]: embed(s,m,net)
                del net
    if phase in ('all','control'):
        bmtest()
        for m in args.methods:
            if m in OLD:
                for s in inputs()[0]: encode(s,m,BM)
            else: cpu_controls(m)
    if phase in ('score','all'):
        for m in args.methods:
            score_batch(m,args.attacks,args.available or phase=='all')
            report()
    if phase in ('ai','all'):
        for a in (COMP,WASH,SR,VAE[0]):
            if not (a in args.attacks or (a==VAE[0] and VAE[1] in args.attacks)): continue
            for s in inputs()[0]:
                attack_batch(a,args.methods,[s])
                for m in args.methods: score_batch(m,VAE if a==VAE[0] else (a,),True)
                report()
    if phase=='all':
        timings()
        report(True)

if __name__=='__main__': main()
