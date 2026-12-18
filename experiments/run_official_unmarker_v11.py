"""Run the adapted 720p UnMarker evaluation with local weights and a sibling unmarker_official checkout."""

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=['export_detector', 'trial', 'pilot', 'pilot_score', 'pilot_delivery_only', 'batch', 'score', 'report'])
    parser.add_argument("methods", nargs="*", help="Method names for the selected phase")
    parser.parse_args()


import sys,os,time,copy,types,contextlib,math,subprocess,hashlib,json
from pathlib import Path
from run_unseen_speeds_30_cuda import ROOT,MAN,read,save,sha
import numpy as np
import torch
def export_detector(m):
    """Redirect detector weights to detectors/<method>.pth."""
    if m=='rivagan':
        import onnx,imwatermark
        f=Path(imwatermark.__file__).parent/'rivagan_decoder.onnx'
        assert sha(f)=='6b006690cf352fa50a91a0b6d6241dbcded0a9957969e2c0665cf9a7011b3880'
        params={v.name:torch.tensor(onnx.numpy_helper.to_array(v)) for v in onnx.load(f).graph.initializer if not v.name.isdigit()}
    else:
        assert m in ('pixelseal','videoseal')
        state=torch.load(next(Path('ckpts').glob(m+'*pth')),weights_only=True,map_location='cpu')['model']
        params={k[9:]:v for k,v in state.items() if k.startswith('detector.')}
    assert params
    torch.save(params,sys.stdout.buffer)
if __name__=='__main__' and sys.argv[1]=='export_detector':
    export_detector(sys.argv[2]);sys.exit()
import yaml,cv2
from benchmark_io import decode_video,video_info,KEY
from rendermark.codec import bits_to_bytes
cv2.setNumThreads(1)
torch.set_num_threads(1)
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
REPO=ROOT.parent/'unmarker_official'
UM=REPO/'modules/attack/unmark'
CFG=REPO/'attack_configs/HiDDeN.yaml'
BASE=Path('outputs_replay/stress_test/official_unmarker_v11')
DATA=read(MAN)
ROWS=DATA['controls']
PILOTS=[r for r in ROWS[:7] if r['method'] in ('videoseal','pixelseal')]
ALEX=Path('pretrained_models/alexnet-owt-7be5be79.pth')
SEED=110729
BATCH=5
WORK=BASE.parent/'unmarker'
def package(name,folder=None,**attrs):
    mod=types.ModuleType(name)
    if folder: mod.__path__=[str(folder)]
    vars(mod).update(attrs)
    sys.modules[name]=mod
    return mod

def config():
    raw=yaml.load(CFG.read_text(),Loader=yaml.FullLoader)['UnMarker']
    cfg=copy.deepcopy(raw)
    cfg.update(preprocess_args={},stage_selector=['stage1','stage2'])
    a,b=cfg['stage1_args'],cfg['stage2_args']
    a.update(max_iterations=3,binary_search_steps=1,loss_thresh=0.30)
    a['optimizer_args']['learning_rate']['values']=[0.024]
    b.update(max_iterations=2,binary_search_steps=1,loss_thresh=0.20,loss_fn=dict(type='LpipsAlex'))
    b['filter_args'].update(kernels=[(3,3)],box=(1,1))
    b['optimizer_args']['learning_rate']['values']=[1.5,0.12]
    return raw,cfg
def attack_model():
    # Only the batch attack is needed. The upstream BaseAttack additionally sets up
    # unrelated image watermark generators, FID, an output directory and a VGG metric.
    class VideoBase:
        def __init__(self,**kw):
            self.device=kw['device']
            self.evaluator=None
            self.image_size=720
    package('modules',REPO/'modules')
    package('modules.attack',UM.parent,BaseAttack=VideoBase)
    package('pytorch_forecasting')
    package('pytorch_forecasting.utils',unsqueeze_like=lambda a,b:a.reshape(*a.shape,*([1]*(b.ndim-a.ndim))))
    package('special_loss')
    package('special_loss.loss')
    package('special_loss.loss.loss_provider',LossProvider=None) # VGG unused
    from modules.attack.unmark import UnMark
    assert sha(ALEX)==sha(Path.home()/'.cache/torch/hub/checkpoints'/ALEX.name)=='7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02'
    model=UnMark(evaluator=None,input_dir=None,output_dir=None,batch_size=BATCH,device='cuda',**config()[1])
    # Upstream Bar requires a tqdm instance even when no evaluator exists.
    for stage in (model.stage1,model.stage2):
        stage.pbar.pbar.disable=True
        stage.pbar.update=lambda *args:None
    return model
def tensor(x):
    return torch.from_numpy(x.copy()).to('cuda').permute(0,3,1,2).float().contiguous()/255.
def attack(model,x):
    result=[]
    for start in range(0,len(x),BATCH):
        a=tensor(x[start:start+BATCH])
        _,b=model.do_batch(a)
        assert b.shape==a.shape and torch.isfinite(b).all()
        result.append((b.clamp(0,1)*255).round().byte().permute(0,2,3,1).cpu().numpy())
    return np.concatenate(result)
def metric():
    assert (Path.home()/'.cache/torch/hub/checkpoints'/ALEX.name).is_file()
    import lpips
    return lpips.LPIPS(net='alex',version='0.1',verbose=False).eval().cuda()
@torch.no_grad()
def quality(net,x,y):
    assert x.shape==y.shape
    ds=[];ms=[]
    for i in range(0,len(x),6):
        a,b=tensor(x[i:i+6]),tensor(y[i:i+6])
        ms.extend((a-b).square().mean((1,2,3)).tolist())
        ds.extend(net(a,b,normalize=True).flatten().tolist())
    return dict(psnr_db=-10*math.log10(float(np.mean(ms))),lpips=float(np.mean(ds)),n=len(ms))
def source(r,k='master'):
    p=ROOT/r[k]['path']
    assert sha(p)==r[k]['sha256']
    x,f=decode_video(p)
    assert f==30 and x.shape==(r['frames'],720,1280,3)
    return x
def trial():
    net=attack_model()
    q=metric()
    torch.manual_seed(SEED)
    x=source(PILOTS[0])
    for i in (0,1):
        a=x[np.linspace(0,len(x)-1,2*BATCH,dtype=int)]
        t=time.monotonic()
        y=attack(net,a)
        print('ms/frame',1000*(time.monotonic()-t)/len(a),'peak GB',torch.cuda.max_memory_allocated()/1e9, quality(q,a,y))
if __name__=='__main__' and sys.argv[1]=='trial':
    trial()
    sys.exit()

def path(r):
    return WORK/r['scene'].replace('/','__')/r['method']
def encode(y,p):
    args=['ffmpeg','-nostdin','-v','error','-y','-filter_threads','3','-f','rawvideo','-pixel_format','rgb24','-video_size','1280x720','-framerate','30','-i','-','-an','-vf','format=yuv444p','-c:v','libx264','-preset','medium','-crf','28','-pix_fmt','yuv420p','-threads','3',str(p)]
    subprocess.run(args,input=memoryview(np.ascontiguousarray(y)).cast('B'),check=True)
    info=video_info(p)
    assert (info['nb_frames'],info['width'],info['height'],info['pix_fmt'],info['fps'])==(len(y),1280,720,'yuv420p',30)
    return dict(argv=args,video=info,sha256=sha(p))
def run_one(r,model,q,pool=None):
    p=path(r);p.parent.mkdir(exist_ok=True,parents=True)
    clip=p.with_suffix('.mp4')
    meta=p.with_suffix('.json')
    ident=hashlib.sha256(json.dumps([config()[1],BATCH,SEED],sort_keys=True).encode()).hexdigest()
    if meta.exists():
        row=read(meta)
        assert row['config_hash']==ident and row['master']==r['master'] and row['delivery']['sha256']==sha(clip)
        return
    t=time.monotonic()
    x=source(r)
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    t0=time.monotonic()
    y=attack(model,x)
    t1=time.monotonic()
    peak=torch.cuda.max_memory_allocated()
    if pool is not None:
        return pool.submit(finish_one,r,x,y,q,ident,t,t0,t1,peak)
    finish_one(r,x,y,q,ident,t,t0,t1,peak)
def finish_one(r,x,y,q,ident,t,t0,t1,peak):
    p=path(r);meta=p.with_suffix(".json");clip=p.with_suffix(".mp4")
    delivery=encode(y,clip)
    z,_=decode_video(clip)
    qa=quality(q,x,z)
    row=dict(scene=r['scene'],method=r['method'],master=r['master'],delivery=delivery,config_hash=ident,quality=qa,
             attack_seconds=t1-t0,peak_allocated_bytes=peak,pilot=r in PILOTS)
    if r in PILOTS:row['before_delivery']=quality(q,x,y)
    row['wall_seconds']=time.monotonic()-t
    save(meta,row)
    print(p,qa,round(row['wall_seconds'],2),'s',flush=True)
def run_attack(rows):
    model=attack_model()
    q=metric()
    for r in rows:run_one(r,model,q)
if __name__=='__main__' and sys.argv[1]=='pilot':
    run_attack(PILOTS)
    sys.exit()

from functools import lru_cache
@lru_cache(None)
def detector(m):
    if m in ('unified','legacy'):return None
    if m in ('videoseal','pixelseal'):
        # Load only the frozen detector. This avoids video augmentation imports (PyAV).
        from omegaconf import OmegaConf
        import videoseal
        package('videoseal.models',ROOT/'videoseal/models')
        package('videoseal.modules',ROOT/'videoseal/modules')
        from videoseal.models.extractor import build_extractor
        card='videoseal_1.0' if m=='videoseal' else m
        cfg=OmegaConf.load(ROOT/f'videoseal/cards/{card}.yaml')
        assert cfg.args.img_size_proc==256 and cfg.args.nbits==256
        d=build_extractor(cfg.extractor.model,cfg.extractor.params,256,256)
        weights=torch.load(f'detectors/{m}.pth',map_location='cpu',weights_only=True)
        d.load_state_dict(weights,strict=True)
        d.eval().cuda()
        class Video:
            def detect(self,imgs,is_video):
                assert is_video
                x=torch.nn.functional.interpolate(imgs,size=(256,256),mode='bilinear',align_corners=False,antialias=True)
                return {'preds':d(x)}
        return Video(),'cuda'
    # Execute the frozen Mac adapter in memory with the device changed only.
    f=ROOT/'experiments/stress_baselines_v9.py'
    env=dict(__file__=str(f))
    exec(compile(f.read_text().replace("'mps'","'cuda'"),str(f),'exec'),env)
    if m=='trustmark_q':return env['TrustMark']()
    if m=='rivagan':
        d=env['Riva'].__new__(env['Riva'])
        d.weights={'decoder':torch.load('detectors/rivagan.pth',map_location='cuda',weights_only=True)}
        return d
    assert m=='dwtdctsvd'
    return env['DWT']()
def score(r,what):
    from types import SimpleNamespace
    from run_stress_killer_v9 import infer
    from rendermark.packet import MultiBitPacketConfig
    m=r['method']
    p=path(r)
    dest=p.with_suffix('.'+what+'.json')
    if dest.exists():return read(dest)
    if what in ('attack','delivery_only'):
        prefix='' if what=='attack' else '.control'
        inp=p.with_suffix(prefix+'.mp4')
        digest=sha(inp)
        assert read(p.with_suffix(prefix+'.json'))['delivery']['sha256']==digest
        x,fps=decode_video(inp)
        assert fps==30 and len(x)==r['frames']
    else:
        k='master' if what=='native' else 'clean'
        x=source(r,k)
        digest=r[k]['sha256']
    s=SimpleNamespace(id=r['scene'],payload=np.unpackbits(np.frombuffer(bytes.fromhex(r['payload_hex']),dtype=np.uint8)),
                      config=MultiBitPacketConfig(key=KEY,duration_sec=len(x)/30))
    data=infer(s,m,x,detector(m))
    z=data['score']
    th=DATA['cutoffs'][m]
    d=dict(score=z,decision_score=round(z,12),detected=round(z,12)>th,sha256=digest)
    if what!='clean':
        decoded=data['decoded_hex']
        errors=bin(int(decoded,16)^int(r['payload_hex'],16)).count('1')
        d.update(decoded_hex=decoded,exact=errors==0,verified_exact=errors==0 and d['detected'],bit_accuracy=1-errors/32)
    if what in ('clean','native'):
        ref=r[what+'_score']
        d.update(frozen_score=ref,score_delta=z-ref,decision_matches=(round(ref,12)>th)==d['detected'])
        if what=='native':
            d.update(frozen_decoded_hex=r['native_decoded'],decoded_matches=decoded==r['native_decoded'])
    save(dest,d)
    print(p,what,d,flush=True)
    return d
def pilot_delivery_only():
    q=metric()
    for r in PILOTS:
        p=path(r)
        x=source(r)
        v=p.with_suffix('.control.mp4')
        meta=p.with_suffix('.control.json')
        if not meta.exists():
            enc=encode(x,v)
            y,_=decode_video(v)
            save(meta,dict(delivery=enc,quality=quality(q,x,y)))
        score(r,'delivery_only')
if __name__=='__main__' and sys.argv[1]=='pilot_delivery_only':
    pilot_delivery_only()
    sys.exit()
def pilot_score():
    for r in PILOTS:
        for k in ('native','attack','clean'): score(r,k)
if __name__=='__main__' and sys.argv[1]=='pilot_score':
    pilot_score()
    sys.exit()

def batch():
    from concurrent.futures import ThreadPoolExecutor
    for r in PILOTS:
        assert path(r).with_suffix('.attack.json').exists()
    pending=[r for r in ROWS if r not in PILOTS]
    model=attack_model()
    net=metric()
    t=time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting=[]
        while pending:
            ready=next((r for r in pending if (ROOT/r['master']['path']).exists()),None)
            if not ready:
                if time.monotonic()-t>3600:raise TimeoutError(pending)
                time.sleep(3);continue
            pending.remove(ready)
            if len(waiting)>=2:waiting.pop(0).result()
            f=run_one(ready,model,net,pool)
            if f:waiting.append(f)
        for f in waiting:f.result()
    print('Batch wall time',time.monotonic()-t)
def score_all(methods):
    tasks=[(r,k) for r in ROWS if r['method'] in methods for k in ('native','clean','attack')]
    t=time.monotonic()
    while tasks:
        for r,k in tasks[:]:
            src=path(r).with_suffix('.json') if k=='attack' else ROOT/r['clean' if k=='clean' else 'master']['path']
            if src.exists():
                score(r,k)
                tasks.remove((r,k))
        if tasks:
            if time.monotonic()-t>4200:raise TimeoutError(tasks)
            time.sleep(5)
if __name__=='__main__' and sys.argv[1]=='batch':
    batch()
    sys.exit()
if __name__=='__main__' and sys.argv[1]=='score':
    score_all(sys.argv[2:])
    sys.exit()

def no_null(x):
    # YAML uses null for disabled kernels only. Fail on any unexpected missing field.
    if isinstance(x,dict):
        assert all(v is not None or k=="kernels" for k,v in x.items())
        return {k:no_null(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [no_null(v) for v in x]
    if x is None:return []
    return x

def provenance():
    import lpips,imwatermark,torchvision
    from importlib.metadata import version
    raw,cfg=config()
    git=['git','--git-dir=.git','--work-tree=.']
    commit=subprocess.check_output(git+['rev-parse','HEAD'],cwd=REPO,text=True).strip()
    assert commit=='58ba69259dd1bd3391bf9c8b0fe93912df0125b1'
    subprocess.run(git+['diff','--exit-code','HEAD','--','modules/attack/unmark','attack_configs/HiDDeN.yaml'],cwd=REPO,check=True)
    files=[CFG,UM/'unmark.py',UM/'cw.py',UM/'losses.py',UM/'__init__.py']
    sources=[Path(__file__).resolve().relative_to(ROOT),Path('experiments/run_unseen_speeds_30_cuda.py'),
             Path('experiments/stress_baselines_v9.py'),Path('experiments/run_stress_killer_v9.py'),Path('experiments/run_p0_fairness_v8.py'),
             Path('experiments/score_rendermark_v8.py'),Path('experiments/benchmark_io.py'),Path('experiments/global_features_v8.py'),
             *sorted(Path('rendermark').glob('*.py')),*sorted(Path('videoseal/modules').glob('*.py')),
             Path('videoseal/models/extractor.py'),Path('videoseal/cards/pixelseal.yaml'),Path('videoseal/cards/videoseal_1.0.yaml')]
    weights=[ALEX,Path(lpips.__file__).parent/'weights/v0.1/alex.pth',Path(imwatermark.__file__).parent/'rivagan_decoder.onnx',
             Path('ckpts_v9/encoder_Q.ckpt'),Path('ckpts_v9/decoder_Q.ckpt'),*sorted(Path('detectors').glob('*.pth'))]
    checkpoints={'ckpts/videoseal_y_256b_img.pth':'3d2ff2523d2a89e3532c6dfdcf693098799326e9b3e74c185e815e9baa8340a3',
                 'ckpts/pixelseal_checkpoint.pth':'0c5665cff20eb6ce1b5aaa7d91c19dafb418bfee32d02dd3344e4ed60d9d75bd'}
    for p,digest in checkpoints.items():
        if not Path(p).is_file():raise FileNotFoundError(p)
        assert sha(p)==digest
        state=torch.load(p,weights_only=True,map_location='cpu')['model']
        copies=torch.load('detectors/'+Path(p).name.split('_')[0]+'.pth',weights_only=True,map_location='cpu')
        assert set(copies)=={k[9:] for k in state if k.startswith('detector.')}
        assert all(torch.equal(v,state['detector.'+k]) for k,v in copies.items())
        del state,copies
    kernels=raw['stage2_args']['filter_args']['kernels']
    full=sum(i*j for i,j in kernels)
    quadrant=sum((i//2+1)*(j//2+1) for i,j in kernels)
    pixels=720*1280
    memory=dict(pixels=pixels,full_per_pixel=full,symmetric_per_pixel=quadrant,
                full_kernel_adam_equivalent_gib=pixels*full*16/2**30,
                actual_symmetric_adam_gib=pixels*quadrant*16/2**30,
                all_rgb_float32_unfolded_gib=pixels*full*3*4/2**30,
                single_rgb_float64_guidance_patch_gib=pixels*561*3*8/2**30)
    return dict(repository='https://github.com/andrekassis/ai-watermark',commit=commit,
                official_files_sha256={str(f.relative_to(REPO)):sha(f) for f in files},
                source_sha256={str(f):sha(f) for f in sources},frozen_inputs=DATA['references'],
                weights_sha256={**checkpoints,**{str(f):sha(f) for f in weights}},
                device=torch.cuda.get_device_name(),gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                versions={k:version(k) for k in ('torch','torchvision','kornia','lpips','numpy','scipy','PyYAML','timm','trustmark','PyWavelets')},
                ffmpeg=subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0],
                configuration='720p adaptation of HiDDeN.yaml via official UnMark.do_batch, no default-YAML reproduction',
                original=no_null(raw),effective=no_null(cfg),config_note='An empty kernel list encodes disabled filtering (YAML null). Numeric strings follow yaml.FullLoader. UnMark._load_stage converts loss_thresh and initial_const to float.',
                effective_runtime=dict(batch=BATCH,seed_per_clip=SEED,tf32=False,dtype='float32',shape=[720,1280],device='cuda',
                    tanh_space=[True,True],scheduler=['none','ReduceLROnPlateau'],bar_updates=False,
                    optimizer='torch.optim.Adam, default betas (0.9,0.999), eps 1e-8, weight_decay 0',
                    notes='Official CW reads scheduler only inside learning_rate and tanh_space only at stage root. Stage 1 optimizer_args.scheduler and optimizer_args.tanh_space are ignored by upstream.',
                    input='RGB float32 [0,1] every marked frame. Clamp, round to nearest 8-bit, deliver with Pilot x264 settings.',
                    scoring='Frozen run_stress_killer_v9.infer, detector-only VideoSeal/PixelSeal with same 256 bilinear antialias, MPS device switched to CUDA. RivaGAN frozen ONNX tensors exported locally. No detector feedback during optimization.',
                    adapter='BaseAttack image evaluation and FID omitted. Only reshape for unsqueeze_like supplied. No Pytorch Forecasting or VGG import needed. Official optimization, objectives, filter and selection intact.',
                    quality='PSNR from pooled RGB MSE over all delivered pixels. Mean full-frame calibrated AlexNet LPIPS v0.1 per delivered frame vs marked master. Upstream LpipsAlex uses lpips=False during optimization.'),
                default_memory_estimate=memory,cutoffs=DATA['cutoffs'],decision='round(score,12) > cutoff. Verified requires detection and all 32 bits correct.')

def records():
    results=[]
    for r in ROWS:
        p=path(r)
        meta=read(p.with_suffix('.json'))
        assert meta['master']==r['master'] and meta['quality']['n']==r['frames']
        assert sha(p.with_suffix('.mp4'))==meta['delivery']['sha256']
        for k,ref in [('attack',meta['delivery']),('native',r['master']),('clean',r['clean'])]:
            d=read(p.with_suffix('.'+k+'.json'))
            assert d['sha256']==ref['sha256']
            assert d['detected']==(round(d['score'],12)>DATA['cutoffs'][r['method']])
            if k!='attack':
                assert sha(ROOT/ref['path'])==ref['sha256']
                assert d['frozen_score']==r[k+'_score']
            if k!='clean':
                errors=bin(int(d['decoded_hex'],16)^int(r['payload_hex'],16)).count('1')
                assert d['bit_accuracy']==1-errors/32
            meta[k]=d
        if r in PILOTS:
            control=read(p.with_suffix('.control.json'))
            control['scores']=read(p.with_suffix('.delivery_only.json'))
            assert control['scores']['sha256']==control['delivery']['sha256']==sha(p.with_suffix('.control.mp4'))
            assert meta['delivery']['argv'][:-1]==control['delivery']['argv'][:-1]
            control['additional_score_delta']=meta['attack']['score']-control['scores']['score']
            meta['delivery_only']=control
        meta.update(payload_hex=r['payload_hex'],clean_master=r['clean'])
        results.append(meta)
    assert len(set((r['method'],r['scene']) for r in results))==42
    assert len({r['config_hash'] for r in results})==1
    assert results[0]['config_hash']==hashlib.sha256(json.dumps([config()[1],BATCH,SEED],sort_keys=True).encode()).hexdigest()
    assert sum(r['quality']['n'] for r in results)==8085
    return results
def summarize(rows):
    n=len(rows)
    def avg(k):return sum(r['quality'][k] for r in rows)/n
    stats=dict(n=n,frames=sum(r['quality']['n'] for r in rows),
               detected=sum(r['attack']['detected'] for r in rows),exact=sum(r['attack']['exact'] for r in rows),
               verified_exact=sum(r['attack']['verified_exact'] for r in rows),
               bit_accuracy=sum(r['attack']['bit_accuracy'] for r in rows)/n,
               psnr_db=avg('psnr_db'),lpips=avg('lpips'),
               within_pilot_quality_range=sum(27<=r['quality']['psnr_db']<=34 and .02<=r['quality']['lpips']<=.08 for r in rows),
               native_verified=sum(r['native']['verified_exact'] for r in rows),
               retained_verified=sum(r['native']['verified_exact'] and r['attack']['verified_exact'] for r in rows),
               gained_verified=sum(not r['native']['verified_exact'] and r['attack']['verified_exact'] for r in rows),
               lost_verified=sum(r['native']['verified_exact'] and not r['attack']['verified_exact'] for r in rows),
               native_decode_changes=sum(not r['native']['decoded_matches'] for r in rows),
               clean_positives=sum(r['clean']['detected'] for r in rows))
    for k in ('native','clean'):
        stats[k+'_max_abs_delta']=max(abs(r[k]['score_delta']) for r in rows)
        stats[k+'_decision_changes']=sum(not r[k]['decision_matches'] for r in rows)
        stats[k+'_identical_scores']=sum(r[k]['score_delta']==0 for r in rows)
    return stats
def report():
    rows=records()
    prov=provenance()
    table={m:summarize([r for r in rows if r['method']==m]) for m in DATA['cutoffs']}
    assert all(t['n']==6 for t in table.values())
    overall=summarize(rows)
    batch_time=[float(v.split()[-1]) for v in Path('batch.log').read_text().splitlines() if v.startswith('Batch wall time')]
    timing=dict(sum_attack_seconds=sum(r['attack_seconds'] for r in rows),pilot_seconds=sum(r['wall_seconds'] for r in rows if r['pilot']),
                peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in rows),remaining_40_wall_seconds=batch_time[-1])
    save(BASE.with_suffix('.json'),dict(status='complete',protocol=prov,summary=table,overall=overall,timing=timing,records=rows))
    lines=['# Two-stage UnMarker at 720p · adapted configuration','',
           f"Official [UnMark.do_batch](https://github.com/andrekassis/ai-watermark/tree/{prov['commit']}/modules/attack/unmark) at commit `{prov['commit']}` ran on every frame of 42 frozen marked masters (8,085 frames) on {prov['device']}. This evaluates a short-budget adaptation. Claims about the full reference YAML are outside its scope.",
           '','Six fixed stress scenes, three GLM and three Manim, were used for all seven methods. Native and unmarked controls were rescored. Each detector uses the frozen strict 1% cutoff after rounding to 12 decimal places. Verified recovery requires detection and all 32 bits correct. Quality compares every H.264-delivered frame to the corresponding marked master. Means give each clip equal weight.',
           '','| Method | p99 | Detected / 6 | Exact / 6 | Verified / 6 | Bit accuracy | PSNR dB | LPIPS | Native verified / 6 | Clean FP / 6 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m,t in table.items():
        lines.append(f"| {m} | {DATA['cutoffs'][m]:.12f} | {t['detected']} | {t['exact']} | {t['verified_exact']} | {t['bit_accuracy']:.4%} | {t['psnr_db']:.3f} | {t['lpips']:.6f} | {t['native_verified']} | {t['clean_positives']} |")
    lines+=['','## Paired recovery','',
            'Retained and lost count only messages that verified on the original marked master. Gained counts clips that verified only after attack and delivery. A failed native message cannot be attributed to the attack.','',
            '| Method | Native verified | Retained | Lost | Gained |','|---|---:|---:|---:|---:|']
    for m,t in table.items():
        lines.append(f"| {m} | {t['native_verified']} | {t['retained_verified']} | {t['lost_verified']} | {t['gained_verified']} |")
    lines+=['','## Control agreement with Pilot','',
            f"Across 42 native clips, {overall['native_decision_changes']} decisions and {overall['native_decode_changes']} decoded messages changed. {overall['native_identical_scores']} scores were identical, with maximum absolute difference {overall['native_max_abs_delta']:.9g}. On 42 clean checks, {overall['clean_decision_changes']} decisions changed. The maximum clean score difference was {overall['clean_max_abs_delta']:.9g}. CUDA and the original Mac inference can produce different floating-point scores.",
            '','| Method | Native score max Δ | Native decision changes | Native decoded changes | Clean score max Δ | Clean decision changes |',
            '|---|---:|---:|---:|---:|---:|']
    for m,t in table.items():
        lines.append(f"| {m} | {t['native_max_abs_delta']:.9g} | {t['native_decision_changes']} | {t['native_decode_changes']} | {t['clean_max_abs_delta']:.9g} | {t['clean_decision_changes']} |")
    lines+=['','## Timing and calibration','',
            'Both pilot clips belong to the evaluation cohort. The settings were held fixed for the remaining clips. Detector scores were measured after optimization. No detection threshold was fitted on these clips.','',
            '| Pilot | Seconds | Native score | CRF28 only | Attack + CRF28 | Before PSNR | Before LPIPS | Delivered PSNR | Delivered LPIPS |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['pilot']:
            lines.append(f"| {r['method']} | {r['wall_seconds']:.2f} | {r['native']['score']:.6f} | {r['delivery_only']['scores']['score']:.6f} | {r['attack']['score']:.6f} | {r['before_delivery']['psnr_db']:.3f} | {r['before_delivery']['lpips']:.6f} | {r['quality']['psnr_db']:.3f} | {r['quality']['lpips']:.6f} |")
    lines+=['','Against matched delivery alone, the pilot VideoSeal score fell slightly while the PixelSeal score rose slightly. Both messages remained verified. These controls do not establish a consistent degradation beyond compression.',f"The two pilots took {timing['pilot_seconds']:.1f} s. The 40-clip batch took {timing['remaining_40_wall_seconds']:.1f} s with overlapped delivery and metric evaluation. Peak allocated CUDA memory in the attack process was {timing['peak_allocated_bytes']/2**30:.2f} GiB. The pilot quality window (27–34 dB and LPIPS 0.02–0.08) held for {overall['within_pilot_quality_range']}/42 deliveries. All clips are included.",
            '','## Per-clip measurements','',
            '| Scene | Method | Native | Clean | Attacked | Decoded hex | Verified | Bit accuracy | PSNR dB | LPIPS |',
            '|---|---|---:|---:|---:|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['scene']} | {r['method']} | {r['native']['score']:.12f} | {r['clean']['score']:.12f} | {r['attack']['score']:.12f} | {r['attack']['decoded_hex']} | {int(r['attack']['verified_exact'])} | {r['attack']['bit_accuracy']:.4%} | {r['quality']['psnr_db']:.3f} | {r['quality']['lpips']:.6f} |")
    lines+=['','## Configuration and memory','',
            'The upstream HiDDeN configuration runs 2 × 5,000 high-frequency iterations and 500 low-frequency iterations with a 90% crop and nine learned kernels. We disabled cropping, used three FFTLoss iterations followed by two MeanLoss iterations with one learned 3 × 3 filter, and used the upstream uncalibrated AlexNet feature loss in both stages. Stage 2 replaces DeeplossVGG. Quality uses calibrated AlexNet LPIPS v0.1. All clips use the same settings, with stacks of five native 1280 × 720 RGB frames and a final smaller batch if needed.',
            '','The full nine kernels contain 1,859 coefficients per pixel. The full-kernel FP32 Adam equivalent is 921,600 × 1,859 × 16 bytes = 25.53 GiB. Upstream stores 530 independent symmetric coefficients, giving 7.28 GiB for parameters, gradients and two moments. Unfolded RGB FP32 input patches across the nine layers account for another 19.15 GiB if retained. A single 17 × 33 FP64 RGB guidance patch tensor takes 11.56 GiB. These are memory estimates from source, not a measured default-run peak. The 24 GiB device and unavailable VGG loss weights motivated the adaptation.',
            '',prov['ffmpeg']+'. Delivery uses format=yuv444p followed by libx264 medium CRF 28, yuv420p, 30 fps. Each master, encoded file, model and source hash is recorded in the JSON.',
            '','### Adapted parameters and runtime','', 'Empty kernel arrays denote disabled filtering. Runtime fields document which YAML keys the official implementation actually consumes.', '',
            '```json',json.dumps(dict(adapted=prov['effective'],runtime=prov['effective_runtime']),indent=2),'```',
            '','### Upstream HiDDeN settings','','```json',json.dumps(prov['original'],indent=2),'```']
    BASE.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print(overall,table)
if __name__=='__main__':
    assert sys.argv[1]=='report'
    report()
