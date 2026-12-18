"""Run one resumable phase of the 30-scene stress benchmark."""

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=['prepare', 'dwt', 'embed_gpu', 'cpu', 'bm', 'vae', 'compressai_q3_crf28', 'realesrgan_wash_crf28', 'unmarker_wash_crf28', 'quality', 'score_cpu', 'score_gpu', 'smoke', 'replay_cpu', 'replay_gpu', 'final'])
    parser.add_argument("methods", nargs="*", help="Method names for the selected phase")
    parser.parse_args()

import os, sys, json, time, math, hashlib, subprocess, shutil, types
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
import run_stress_killer_v9 as k
from run_stress_killer_v9 import pilot, v8, read, save, fp, METHODS, OLD, NEW, ATTACKS, VAE, COMP, SR, WASH, BM, CONTROL
from rendermark.packet import MultiBitPacketConfig
from rendermark.codec import derive_payload_bits
import numpy as np
import cv2
cv2.setNumThreads(1)
import stress_baselines_v9 as base

FAIR_FILE = ROOT / 'results/benchmark_30scene/p0_fairness_v8.json'
PILOT_FILE = ROOT / 'results/stress_test/killer_results_v9.json'
FAIR = read(FAIR_FILE)
OLD9 = read(PILOT_FILE)
TH={m:r['threshold'] for m,r in OLD9['calibration'].items()}
assert TH==dict(pilot.TH,trustmark_q=.243714851249,rivagan=.391826105108,dwtdctsvd=.408418218191)
assert ATTACKS==tuple(OLD9['protocol']['attacks']) and tuple(TH)==METHODS
REF={r['scene']:r for r in FAIR['scenes']}
NAMES=list(pilot.IDS)+[n for n in REF if n not in pilot.IDS]
assert len(NAMES)==len(REF)==30
WORK=ROOT/'outputs_replay/stress_test/work'
def scene(n):
    r=REF[n]
    bits=derive_payload_bits(f'{v8.KEY}::msg::{n}',32)
    assert v8.bits_to_bytes(bits).hex()==r['payload_hex']
    count=r['quality']['unified']['frame_count']
    return types.SimpleNamespace(id=n,slug=n.replace('/','__'),payload=bits,
          config=MultiBitPacketConfig(key=v8.KEY,duration_sec=count/30),seed=990000+NAMES.index(n)*1000)
SCENES=[scene(n) for n in NAMES]
def folder(s,m):
    return WORK/s.slug/m
def verified(r):
    p=ROOT/r['path']
    assert fp(p)==r,p
    return p
def clean(s):
    return verified(REF[s.id]['quality']['unified']['clean_master'])
def master(s,m):
    if m in OLD: return verified(REF[s.id]['quality'][m]['marked_master'])
    return verified(read(folder(s,m)/'native.json')['input'])
def available(s,m):
    return m in OLD or (folder(s,m)/'native.json').exists()
k.folder=folder
k.master=master
k.clean=clean
k.inputs=lambda:(SCENES,REF,FAIR['calibration'])
def load_cuda(path):
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    p=ROOT/'experiments'/path
    env=dict(__file__=str(p))
    exec(compile(p.read_text().replace("'mps'","'cuda'"),str(p),'exec'),env)
    return types.SimpleNamespace(**{a:b for a,b in env.items() if not a.startswith('__')})

def jobs(methods):
    for s in SCENES:
        for m in methods: yield s,m

def gen(s,m,net):
    if not available(s,m):
        k.embed(s,m,net)
    assert master(s,m).is_file()

def dwt(n):
    gen(scene(n),'dwtdctsvd',base.DWT())

def riva_model():
    import torch, imwatermark
    b=load_cuda('stress_baselines_v9.py')
    net=b.Riva.__new__(b.Riva)
    net.root=Path(imwatermark.__file__).parent
    with np.load('detectors/onnx.npz') as f:
        net.weights={side:{a.split('/',1)[1]:torch.tensor(f[a],device='cuda') for a in f if a.startswith(side+'/')}
                     for side in ('encoder','decoder')}
    return net

def embed_gpu():
    b=load_cuda('stress_baselines_v9.py')
    tm=b.TrustMark()
    for s in SCENES: gen(s,NEW[0],tm)
    del tm
    net=riva_model()
    s=SCENES[0]
    x=k.video(s,clean(s))[:1].copy()
    bits=base.code('rivagan',s.payload,v8.KEY)
    check=net.compare(x,bits)
    print('Riva vs ONNX',check,flush=True)
    save(WORK/'onnx_check.json',check)
    assert all(v['max_abs']<.002 for v in check.values())
    for s in SCENES: gen(s,NEW[1],net)

def cpu_encode(job):
    n,m,a=job
    s=scene(n)
    if not available(s,m): return
    if a==BM:
        assert Path('bin/ffmpeg').is_file()
        os.environ['PATH']=str(ROOT/'bin')+':'+os.environ['PATH']
    k.encode(s,m,a)

def pool_map(f,items,num):
    with ProcessPoolExecutor(num) as pool:
        tasks={pool.submit(f,arg):arg for arg in items}
        errors=[]
        for fut in as_completed(tasks):
            try: fut.result()
            except Exception as e:
                import traceback
                traceback.print_exc()
                errors.append(tasks[fut])
        if errors: raise ValueError(errors)

def clone(s,m,a,ref):
    dest=folder(s,m)/(a+'.mp4')
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(verified(ref),dest)
    assert fp(dest)['sha256']==ref['sha256']
    save(dest.with_suffix('.json'),dict(master=fp(master(s,m)),input=fp(dest),video=k.probe(s,dest),copied_from=ref))

def cached(s,m,attacks):
    for a in attacks:
        meta=folder(s,m)/(a+'.json')
        if meta.exists():
            d=read(meta)
            assert d['master']==fp(master(s,m)) and verified(d['input']).is_file()
        elif m=='legacy' and fp(master(s,m))['sha256']==fp(master(s,'unified'))['sha256'] and (folder(s,'unified')/(a+'.json')).exists():
            clone(s,m,a,read(folder(s,'unified')/(a+'.json'))['input'])
        elif a in VAE and s.id in pilot.IDS:
            old=next(r for r in OLD9['records'] if (r['scene'],r['method'],r['attack'])==(s.id,m,a))
            if old['master']['sha256']!=fp(master(s,m))['sha256']: return False
            src=Path('outputs_vae/out')/s.slug/m/(a+'.mp4')
            if not src.exists() or fp(src)['sha256']!=old['input']['sha256']: return False
            clone(s,m,a,fp(src))
        else: return False
    return True

def deliver(s,m,attacks,ys,params):
    for a,y in zip(attacks,ys):
        if not (folder(s,m)/(a+'.json')).exists(): k.encode(s,m,a,y,params)

def vae(methods):
    import torch
    e=load_cuda('stress_attacks_v9.py')
    model=e.VAE().model
    batch=4
    with torch.inference_mode(),ThreadPoolExecutor(1) as pool:
        future=None
        for s,m in jobs(methods):
            if not available(s,m) or cached(s,m,VAE): continue
            t=time.monotonic()
            x=k.video(s,master(s,m))
            ys=[np.empty_like(x),np.empty_like(x)]
            for i in range(0,len(x),batch):
                z=model.encode(e.tensor(x[i:i+batch])*2-1).latent_dist.mode()
                noise=torch.cat([torch.randn((1,*z.shape[1:]),generator=torch.Generator().manual_seed(s.seed+i+j))
                                 for j in range(len(z))]).to(z)
                for y,v in zip(ys,(z,z+noise*.1)):
                    y[i:i+batch]=e.rgb(model.decode(v).sample*.5+.5)
            params=dict(seed_base=s.seed,precision='fp16',batch=batch,elapsed=time.monotonic()-t)
            print('VAE',s.slug,m,params,flush=True)
            if future: future.result()
            future=pool.submit(deliver,s,m,VAE,ys,params)
        if future: future.result()


def nn_model(m):
    import torch, videoseal
    from omegaconf import OmegaConf
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    # The extraction-only path avoids importing video augmentation dependencies.
    for part in ('models','modules'):
        name='videoseal.'+part
        if name not in sys.modules:
            pkg=types.ModuleType(name)
            pkg.__path__=[str(ROOT/'videoseal'/part)]
            sys.modules[name]=pkg
    from videoseal.models.extractor import build_extractor
    card='videoseal_1.0' if m=='videoseal' else m
    cfg=OmegaConf.load(ROOT/f'videoseal/cards/{card}.yaml')
    assert cfg.args.img_size_proc==256 and cfg.args.nbits==256
    d=build_extractor(cfg.extractor.model,cfg.extractor.params,256,256)
    f=ROOT/'ckpts'/v8.MODEL_CHECKPOINTS[m]
    assert fp(f)==REF[NAMES[0]]['embeddings'][m]['checkpoint']
    state=torch.load(f,map_location='cpu',weights_only=True)['model']
    weights={p[9:]:v for p,v in state.items() if p.startswith('detector.')}
    d.load_state_dict(weights,strict=True)
    d.eval().cuda()
    class Extractor:
        def detect(self,imgs,is_video):
            assert is_video
            x=torch.nn.functional.interpolate(imgs,size=(256,256),mode='bilinear',align_corners=False,antialias=True)
            return {'preds':d(x)}
    return Extractor(),'cuda'

def detector(m):
    if m in pilot.RM: return None
    if m in pilot.NN: return nn_model(m)
    if m==NEW[0]: return load_cuda('stress_baselines_v9.py').TrustMark()
    if m==NEW[1]: return riva_model()
    assert m==NEW[2]
    return base.DWT()

def wrong_keys(s):
    prefix = os.environ.get('RENDERMARK_STRESS_PREFIX', 'stress30-wrong')
    return [v8.KEY]+[f'{prefix}/{s.id}/{i}' for i in range(100)]
k.keys=wrong_keys

def score_clip(s,m,a,p,frames,net,ref):
    keys=wrong_keys(s)
    if m in pilot.RM:
        import score_rendermark_v8 as rm
        rm.KEYS=tuple(keys)
        data=rm.rm_rows(frames,30,s.config,np.zeros(32,dtype=np.uint8),requested=(m,))[m]
        r={q:data[q] for q in ('score','decoded_hex','wrong_scores','raw_channel_llrs','selected_branch','global_p','object_p') if q in data}
    else:
        r=k.infer(s,m,frames,net)
        if m in pilot.NN:
            r['wrong_scores']=[v8.repetition_score(np.array(r['raw_logits']),key) for key in keys[1:]]
    assert len(r['wrong_scores'])==100
    decision=pilot.decision_score(r['score'])
    info=k.probe(s,p,a in ('clean','native'))
    r.update(scene=s.id,method=m,attack=a,input=fp(p),master=fp(master(s,m)),payload_hex=REF[s.id]['payload_hex'],
             decision_score=decision,threshold=TH[m],detected=decision>TH[m],video=info,
             wrong_exceeds=sum(pilot.decision_score(v)>TH[m] for v in r['wrong_scores']))
    if a!='clean':
        err=(int(r['decoded_hex'],16)^int(r['payload_hex'],16)).bit_count()
        r.update(post_ecc_bit_accuracy=1-err/32,exact=not err,verified_exact=r['detected'] and not err)
    if a not in ('native','clean'):
        idx=np.rint(np.linspace(0,len(frames)-1,16)).astype(int)
        r['psnr_db']=pilot.psnr(ref,frames[idx])
        meta=read(p.with_suffix('.json'))
        assert meta['input']==fp(p) and meta['master']==r['master']
        if 'copied_from' in meta: r['copied_from']=meta['copied_from']
        if meta.get('parameters'): r['parameters']=meta['parameters']
    k.audit(s,m,a,r)
    save(k.scorepath(s,m,a),r)
    print('scored',s.slug,m,a,r.get('verified_exact','control'),flush=True)

def score_scene(s,m,net,attacks):
    if not available(s,m): return
    ref=None
    for a in attacks:
        if k.scorepath(s,m,a).exists(): continue
        if a=='clean': p=clean(s)
        elif a=='native': p=master(s,m)
        else:
            p=folder(s,m)/(a+'.mp4')
            if not p.with_suffix('.json').exists(): continue
            if ref is None: ref=pilot.sample(master(s,m),s.config.num_frames)
        score_clip(s,m,a,p,k.video(s,p),net,ref)

def cpu_score(job):
    name,m=job
    s=scene(name)
    score_scene(s,m,detector(m),('clean',*ATTACKS))

def gpu_score(methods):
    import torch
    for m in methods:
        net=detector(m)
        for s in SCENES: score_scene(s,m,net,('clean',*ATTACKS))
        del net
        torch.cuda.empty_cache()

def quality(job):
    name,m=job
    s=scene(name)
    dest=folder(s,m)/'native_quality.json'
    if not available(s,m) or dest.exists(): return
    q=REF[name]['quality']['unified']
    count=q['flat_var_sample_count']
    if m in OLD:
        old=REF[name]['quality'][m]
        assert old['flat_var_sample_count']==count
        r={key:old[key] for key in ('psnr_db','ssim','spatial_samples','flat_var_mean') if old[key] is not None}
        r.update(source='stage8',clean=fp(clean(s)),marked=fp(master(s,m)))
    elif count:
        r=k.quality(s,m)
        r['source']='stress30'
    else:
        # The frozen master has no constant 19x19 patch on any sampled frame.
        # Exclude it from this metric only, without zero imputation.
        from eval_visual_suite_v7 import flat_mask,sample_indices,compute_ssim
        x,y=k.video(s,clean(s)),k.video(s,master(s,m))
        idx=sample_indices(len(x))[0]
        assert not any(flat_mask(x[i]).any() for i in idx)
        sq=sum(cv2.norm(a,b,cv2.NORM_L2SQR) for a,b in zip(x,y))
        r=dict(psnr_db=10*math.log10(255**2*x.size/sq) if sq else 99.,
               ssim=compute_ssim(x[idx],y[idx],len(idx)),spatial_samples=idx.tolist(),
               ms_per_frame=read(master(s,m).with_suffix('.json'))['ms_per_frame'],
               source='stress30',clean=fp(clean(s)),marked=fp(master(s,m)))
    r.update(scene=name,method=m,flat_var_sample_count=count,flat_var_supported=bool(count))
    if not count: r['flat_var_status']='no constant 19x19 RGB patch in any sampled clean frame'
    assert math.isfinite(r['psnr_db']) and (not count or math.isfinite(r['flat_var_mean']))
    save(dest,r)
    print('quality',s.slug,m,round(r['psnr_db'],3),flush=True)

def score_smoke(methods):
    for m in methods:
        net=detector(m)
        score_scene(SCENES[0],m,net,('clean','native','crf28'))
        del net

def spectral_batch(model,xs,executor):
    """Compute the same bilateral and FFT proposal as Pilot and batch LPIPS only."""
    import torch
    from scipy import fft
    def proposal(f):
        x=f.astype('float32')
        freq=fft.rfft2(x,axes=(0,1))
        y=fft.irfft2(freq*model.mask[:,:,None],axes=(0,1))
        return cv2.bilateralFilter(y,7,25.,2.)-x
    def prep(u):
        return torch.tensor(u,device='cuda',dtype=torch.float32).permute(0,3,1,2)/127.5-1.
    y=np.empty_like(xs)
    delta=np.stack(list(executor.map(proposal,xs)))
    ix=np.arange(len(xs))
    values=[None]*len(xs)
    with torch.inference_mode():
        for strength in (1.,.75,.5,.25,0.):
            trial=np.clip(np.rint(xs[ix].astype('float32')+strength*delta[ix]),0,255).astype('uint8')
            loss=model.net(prep(xs[ix]),prep(trial)).flatten().cpu().numpy()
            assert np.isfinite(loss).all() and len(loss)==len(ix)
            ok=loss<=.02
            y[ix[ok]]=trial[ok]
            for j,v in zip(ix[ok],loss[ok]): values[j]=(strength,float(v))
            ix=ix[~ok]
            if not len(ix): break
    assert not len(ix) and all(v[1]<=.02 for v in values)
    return y,values

def gpu_attack(a,methods):
    e=load_cuda('stress_attacks_v9.py')
    model={WASH:e.Spectral,COMP:e.Factorized,SR:e.ESRGAN}[a]()
    batch={WASH:8,COMP:4,SR:2}[a]
    with ThreadPoolExecutor(5) as executor:
        future=None
        for s,m in jobs(methods):
            if not available(s,m) or cached(s,m,[a]): continue
            t=time.monotonic()
            x=k.video(s,master(s,m))
            y=np.empty_like(x)
            first={}
            for i,f in enumerate(x): first.setdefault(hashlib.sha256(f).digest(),[]).append(i)
            groups=list(first.values())
            values=[]
            for i in range(0,len(groups),batch):
                chunk=groups[i:i+batch]
                xs=x[[v[0] for v in chunk]]
                if a==WASH:
                    ys,scores=spectral_batch(model,xs,executor)
                    values.extend(scores)
                else:
                    ys=model(xs,s.seed+i)[0]
                for group,out in zip(chunk,ys): y[group]=out
            params=dict(precision='fp16' if a==SR else 'fp32',batch=batch,unique_frames=len(first),elapsed=time.monotonic()-t)
            if a==WASH:
                params.update(lpips_trials_accepted=values,lpips_max=max(v[1] for v in values))
            print('GPU',s.slug,m,a,params['elapsed'],flush=True)
            if future: future.result()
            future=executor.submit(deliver,s,m,[a],[y],params)
        if future: future.result()

def generator(n):
    return 'GLM' if n.startswith('glm_') else 'Qwen' if n.startswith('qwen_') else 'Manim'

def mean(values):
    values=list(values)
    return math.fsum(values)/len(values)

def aggregate(rows):
    size=len(rows)
    result=dict(n=size,detected=sum(r['detected'] for r in rows),
                wrong_n=size*100,wrong_exceeds=sum(r['wrong_exceeds'] for r in rows))
    result['wrong_fpr']=result['wrong_exceeds']/result['wrong_n']
    if rows[0]['attack']!='clean':
        result.update(exact=sum(r['exact'] for r in rows),verified_exact=sum(r['verified_exact'] for r in rows),
                      mean_bit_accuracy=mean(r['post_ecc_bit_accuracy'] for r in rows),
                      kbps=mean(r['video']['bit_rate']/1000 for r in rows))
    if 'psnr_db' in rows[0]: result['psnr_db']=mean(r['psnr_db'] for r in rows)
    return result

def summarize_quality(rows):
    supported=[r for r in rows if r['flat_var_supported']]
    frames=sum(r['flat_var_sample_count'] for r in supported)
    result=dict(n=len(rows),psnr_db=mean(r['psnr_db'] for r in rows),ssim=mean(r['ssim'] for r in rows),
                flat_var_mean=mean(r['flat_var_mean'] for r in supported),flat_var_scene_n=len(supported),
                flat_var_pooled=math.fsum(r['flat_var_sample_count']*r['flat_var_mean'] for r in supported)/frames,
                flat_var_frame_n=frames)
    if 'ms_per_frame' in rows[0]:
        result['ms_per_frame']=mean(r['ms_per_frame'] for r in rows)
    return result

def summarize(names,index,qualities):
    def rows(m,attacks):
        return [index[n,m,a] for n in names for a in attacks]
    return dict(n=len(names),
        attacks={a:{m:aggregate(rows(m,[a])) for m in METHODS} for a in ATTACKS},
        total={m:aggregate(rows(m,ATTACKS[1:])) for m in METHODS},
        clean={m:aggregate(rows(m,['clean'])) for m in METHODS},
        quality={m:summarize_quality([qualities[n,m] for n in names]) for m in METHODS})

def sign_test(differences):
    from scipy.stats import binomtest
    w=sum(d>0 for d in differences)
    l=sum(d<0 for d in differences)
    p=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
    assert not w+l or math.isclose(p,binomtest(w,w+l,.5).pvalue,abs_tol=1e-90,rel_tol=1e-10)
    return dict(n=len(differences),wins=w,losses=l,ties=len(differences)-w-l,p_two_sided=p)

def tests(index):
    def compare(m,field):
        def diff(n,a):
            return int(index[n,'unified',a][field])-int(index[n,m,a][field])
        per_scene={n:sum(diff(n,a) for a in ATTACKS[1:]) for n in NAMES}
        return dict(scene_differences=per_scene,scene_sign=sign_test(list(per_scene.values())),
                    pair_mcnemar=sign_test([diff(n,a) for n in NAMES for a in ATTACKS[1:]]),
                    by_attack={a:sign_test([diff(n,a) for n in NAMES]) for a in ATTACKS})
    return {field:{m:compare(m,field) for m in METHODS[1:]} for field in ('verified_exact','exact','detected')}

def overlap(index):
    comparisons=[]
    for old in OLD9['records']+OLD9['clean']:
        n,m,a=(old[q] for q in ('scene','method','attack'))
        new=index[n,m,a]
        assert old['payload_hex']==new['payload_hex'] and old['threshold']==new['threshold']
        t=dict(scene=n,method=m,attack=a,same_master=old['master']['sha256']==new['master']['sha256'],
               same_input=old['input']['sha256']==new['input']['sha256'],old_sha256=old['input']['sha256'],
               same_score=old['decision_score']==new['decision_score'],old_score=old['decision_score'],
               score_delta=new['decision_score']-old['decision_score'],old_detected=old['detected'],
               same_detected=old['detected']==new['detected'])
        if a!='clean':
            for f in ('exact','verified_exact','decoded_hex'):
                t['old_'+f]=old[f]
                t['same_'+f]=old[f]==new[f]
        comparisons.append(t)
    def counts(rows):
        assert rows
        return dict(n=len(rows),**{f:sum(r[f] for r in rows) for f in rows[0] if f.startswith('same_')})
    def group(aa):
        group_rows=[r for r in comparisons if r['attack'] in aa]
        return dict(total=counts(group_rows),by_method={m:counts([r for r in group_rows if r['method']==m]) for m in METHODS})
    return dict(non_native=group(ATTACKS[1:]),native=group(['native']),clean=group(['clean']),
                by_attack={a:group([a]) for a in ATTACKS},comparisons=comparisons)

def audit_files():
    subprocess.run(['sha256sum','-c','--quiet','sources.sha256'],check=True)
    index={}
    quality_index={}
    checked_lpips=[]
    for s,m in jobs(METHODS):
        q=read(folder(s,m)/'native_quality.json')
        assert q['clean']==fp(clean(s)) and q['marked']==fp(master(s,m))
        assert q['flat_var_supported']==('flat_var_mean' in q) and len(q['spatial_samples'])==16
        assert q['scene']==s.id and q['method']==m
        if m in NEW:
            d=read(master(s,m).with_suffix('.json'))
            assert d['spec']['coded_bits']==base.code(m,s.payload,v8.KEY).tolist()
            assert d['spec']['clean']==q['clean'] and d['spec']['payload_hex']==REF[s.id]['payload_hex']
            q.update(batch=d['batch'],coded_bits=d['spec']['coded_bits'])
            assert q['ms_per_frame']>0
        quality_index[s.id,m]=q
        for a in (*ATTACKS,'clean'):
            row=read(k.scorepath(s,m,a))
            k.audit(s,m,a,row)
            assert row['threshold']==TH[m] and row['detected']==(row['decision_score']>TH[m])
            assert len(row['wrong_scores'])==100 and row['wrong_exceeds']==sum(pilot.decision_score(v)>TH[m] for v in row['wrong_scores'])
            if m in pilot.NN:
                raw=np.array(row['raw_logits'])
                assert all(abs(x-v8.repetition_score(raw,key))<1e-12 for x,key in zip(row['wrong_scores'],wrong_keys(s)[1:]))
            if a!='clean': assert row['verified_exact']==(row['exact'] and row['detected'])
            if a in ('clean','native'):
                assert row['input']==fp(clean(s) if a=='clean' else master(s,m))
            else:
                assert math.isfinite(row['psnr_db']) and row['psnr_db']>0
                meta=read(folder(s,m)/(a+'.json'))
                assert meta['input']==row['input'] and meta['master']==row['master']
                assert row['video']['codec_name']==('hevc' if a=='hevc_crf30' else 'h264')
                assert row['video']['pix_fmt']=='yuv420p' and row['video']['avg_frame_rate']=='30/1'
                if 'copied_from' in meta:
                    assert meta['copied_from']['sha256']==row['input']['sha256']
                    if m=='legacy' and 'parameters' not in row and a in (WASH,SR,COMP):
                        original=read(folder(s,'unified')/(a+'.json'))
                        assert original['input']['sha256']==row['input']['sha256']
                        row['parameters']=original['parameters']
                if a==WASH:
                    params=row['parameters']
                    assert len(params['lpips_trials_accepted'])==params['unique_frames']
                    for strength,loss in params['lpips_trials_accepted']:
                        assert strength in (1.,.75,.5,.25,0.) and math.isfinite(loss) and loss<=.02
                        checked_lpips.append(loss)
                if a in VAE and 'parameters' in row:
                    assert row['parameters']['seed_base']==s.seed
                if a==BM: assert 'format=yuv444p,'+k.FILTER in meta['argv']
            index[s.id,m,a]=row
    assert len(index)==2730 and len(quality_index)==210
    assert len(list(WORK.glob('*/*/scores/*.json')))==2730
    assert len(list(WORK.glob('*/*/*.mp4')))==2400
    return index,quality_index,dict(maximum=max(checked_lpips),mean=mean(checked_lpips),n=len(checked_lpips))

def environment():
    import torch,importlib.metadata as md,imwatermark
    paths=[Path('bin/ffmpeg'),Path('/usr/bin/ffmpeg'),Path('detectors/onnx.npz'),Path(__file__),Path('sources.sha256'),
           Path('ckpts_v9/diffusion_pytorch_model.safetensors'),Path('ckpts_v9/config.json'),
           Path.home()/'.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth',
           *Path('ckpts_v9').glob('*.pth*'),*Path('ckpts_v9').glob('*.ckpt'),*Path('ckpts').glob('*.pth'),
           *Path(imwatermark.__file__).parent.glob('*.onnx'),*[ROOT/'experiments'/f['path'] for f in OLD9['protocol']['code'][:3]]]
    return dict(gpu=torch.cuda.get_device_name(0),cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
                python=sys.version,ffmpeg=pilot.cmd('bin/ffmpeg','-version').splitlines()[0],
                vae_and_new_masters_ffmpeg=pilot.cmd('/usr/bin/ffmpeg','-version').splitlines()[0],
                disk_bytes=int(pilot.cmd('du','-sb','.').split()[0]),files=[fp(p) for p in paths],
                versions={p:md.version(p) for p in ['torch','torchvision','diffusers','numpy','scipy','lpips','onnxruntime','PyWavelets','trustmark']})

def final():
    index,qs,lpips=audit_files()
    scenes=[dict(scene=n,engine=r['engine'],generator=generator(n),payload_hex=r['payload_hex'],frames=r['quality']['unified']['frame_count'],
                 seed_base=scene(n).seed,cluster=r['cluster']) for n,r in REF.items()]
    groups={'all':NAMES,'HTML':[n for n in NAMES if generator(n)!='Manim'],
            **{g:[n for n in NAMES if generator(n)==g] for g in ('GLM','Qwen','Manim')},
            'new24':NAMES[6:],'original6':NAMES[:6]}
    assert [len(v) for v in groups.values()]==[30,16,8,8,14,24,6]
    summary={g:summarize(names,index,qs) for g,names in groups.items()}
    calibration={m:dict(threshold=TH[m],frozen_wrong_n=OLD9['calibration'][m]['wrong_n'],
                    frozen_wrong_fpr=OLD9['calibration'][m]['wrong_fpr'],clean_n=30,
                    clean_false_positives=summary['all']['clean'][m]['detected'],
                    new24={f:summary['new24']['total'][m][f] for f in ('wrong_n','wrong_exceeds','wrong_fpr')},
                    scene_holdout=m in NEW) for m in METHODS}
    assert all(c['new24']['wrong_n']==26400 for c in calibration.values())
    protocol=dict(methods=METHODS,attacks=ATTACKS[1:],rounding='round(score, 12) > frozen threshold',
                  wrong_keys='stress30-wrong/{scene}/{0..99} repeated over attacks, same keys across methods',
                  old_scenes=pilot.IDS,master_references=[fp(FAIR_FILE),fp(PILOT_FILE)],
                  vae='fp16 posterior mode and unscaled z + 0.10 * CPU Gaussian(seed_base + frame), batch 4 for new generation',
                  bm3d=k.FILTER,control_options={a:pilot.encoding(a) for a in CONTROL},
                  precision='fp32 neural inference, Spectral-LPIPS and CompressAI. fp16 VAE and Real-ESRGAN.',
                  wash='Pilot Spectral-LPIPS surrogate, not official UnMarker',lpips=lpips,
                  onnx_reference=read(WORK/'onnx_check.json'))
    result=dict(status='complete',counts=dict(records=2310,native=210,clean=210,quality=210),
                protocol=protocol,environment=environment(),scenes=scenes,calibration=calibration,
                groups=summary,summary=summary['all']['attacks'],statistics=tests(index),overlap=overlap(index),fixed_input_replay=replay_summary(),
                records=[r for r in index.values() if r['attack'] in ATTACKS[1:]],
                native=[r for r in index.values() if r['attack']=='native'],
                clean=[r for r in index.values() if r['attack']=='clean'],quality=list(qs.values()))
    def review(obj):
        assert obj is not None
        if isinstance(obj,(list,tuple,dict)):
            for v in obj.values() if isinstance(obj,dict) else obj: review(v)
    review(result)
    p=Path('outputs_replay/stress_test/stress30_results_v11.json')
    save(p,result)
    md=p.with_suffix('.md')
    md.write_text(markdown(result))
    print('Verified',result['counts'],fp(p),fp(md),flush=True)

def markdown(d):
    g=d['groups']
    all30=g['all']
    env=d['environment']
    o=d['overlap']
    cal=d['calibration']
    body=[]
    def para(text):
        body.extend([text,''])
    def table(headers,rows):
        body.extend(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)])
        for row in rows: body.append('| '+' | '.join(map(str,row))+' |')
        body.append('')
    labels=['RenderMark','RM-Global','VideoSeal','PixelSeal','TrustMark-Q','RivaGAN','DWT-DCT-SVD']
    label=dict(zip(METHODS,labels))
    def matrix(title,rows,fmt):
        para('### '+title)
        table(['Condition',*labels],[[a,*[fmt(vals[m]) for m in METHODS]] for a,vals in rows])
    para('# 30-scene · 30-scene removal stress test')
    para('**2,310 attacked clips · 210 native controls · 210 clean checks.** All seven methods use the same 32-bit payload per scene. '
         'A verified recovery requires both an exact 32-bit decode and a score above the frozen cutoff. '
         'RivaGAN and DWT-DCT-SVD require the registered payload for verification. The other five methods use key-only detection.')
    para('## Results across 11 attacks')
    u=all30['total']['unified']['verified_exact']
    l=all30['total']['legacy']['verified_exact']
    v=d['statistics']['verified_exact']['legacy']['scene_sign']
    para(f"RenderMark verified {u}/330 payloads ({u/330:.1%}) and RM-Global verified {l}/330 ({l/330:.1%}). "
         f"RenderMark verified more attacks on {v['wins']} scenes, fewer on {v['losses']} and the same number on {v['ties']} "
         f"(two-sided scene sign p = {v['p_two_sided']:.6g}). The scene test gives every scene one vote, including when the margin exceeds one attack.")
    table(['Method','Verified /330','Exact /330','Detected /330','Bit accuracy','Native verified /30','Clean FP /30'],
          [[label[m],r['verified_exact'],r['exact'],r['detected'],f"{r['mean_bit_accuracy']:.3%}",
            all30['attacks']['native'][m]['verified_exact'],cal[m]['clean_false_positives']] for m,r in all30['total'].items()])
    matrix('Verified / exact / detected out of 30',all30['attacks'].items(),lambda r:f"{r['verified_exact']} / {r['exact']} / {r['detected']}")
    matrix('Mean recovered bit accuracy',all30['attacks'].items(),lambda r:f"{r['mean_bit_accuracy']:.2%}")
    para('## Engine and generator breakdown')
    matrix('Verified pairs by source',[(n,v['total']) for n,v in g.items()],lambda r:f"{r['verified_exact']}/{r['n']}")
    for name in ('HTML','GLM','Qwen','Manim'):
        matrix(f"{name} · verified per condition out of {g[name]['n']}",g[name]['attacks'].items(),lambda r:r['verified_exact'])
    para('## Visual quality and embedding cost')
    table(['Method','RGB PSNR (dB)','SSIM','FlatVar (scene mean)','FlatVar (pooled frames)','Embedding ms/frame'],
          [[label[m],f"{q['psnr_db']:.4f}",f"{q['ssim']:.6f}",f"{q['flat_var_mean']:.7f}",f"{q['flat_var_pooled']:.7f}",
            f"{q['ms_per_frame']:.3f}" if m in NEW else 'frozen master'] for m,q in all30['quality'].items()])
    q=all30['quality']['unified']
    para(f"RGB PSNR and SSIM cover all 30 scenes. FlatVar uses mean 5×5 luma variance on clean 19×19 constant-color regions. "
         f"All 30 scenes were assessed. The 16 frozen sample frames of `glm_low/vvb_W0448/shot_05` have no such region. "
         f"Scene means weight the {q['flat_var_scene_n']} supported scenes equally. Pooled means weight the {q['flat_var_frame_n']} "
         "supported frames equally. No undefined observation was assigned zero. Stage 8 supplies the four frozen native quality measurements. "
         "The new timings average scene-level, warm in-memory embedding, including host transfers and concurrent workload, excluding file I/O.")
    matrix('Attack PSNR against each corresponding marked master (dB)',[(a,all30['attacks'][a]) for a in ATTACKS[1:]],lambda r:f"{r['psnr_db']:.3f}")
    para('Attack PSNR pools RGB squared error at 16 uniformly spaced indices per clip and averages clip dB values. Rotation and PiP are unaligned, so displacement affects these values.')
    para('## Frozen threshold audit')
    para('On the 24 scenes outside the Pilot calibration set, the observed wrong-key rates were '+
         ', '.join(f"{label[m]} {cal[m]['new24']['wrong_fpr']:.3%}" for m in NEW)+
         '. The 1% target describes calibration. It does not guarantee a 1% error rate on a new scene or attack.')
    table(['Method','Cutoff','Frozen FPR','Held-out scenes for cutoff?','24-scene FP /26,400','24-scene FPR','Clean FP /30'],
          [[label[m],f"{c['threshold']:.12f}",f"{c['frozen_wrong_fpr']:.4%}",'yes' if m in NEW else 'no',
            c['new24']['wrong_exceeds'],f"{c['new24']['wrong_fpr']:.4%}",c['clean_false_positives']] for m,c in cal.items()])
    para('Decisions use round(score, 12) > threshold. All cutoffs remain frozen. Each of the 24 additional scenes has 100 fresh wrong keys shared over 11 attacks. '
         'Only the three new baselines were calibrated on the original six scenes. The other four cutoffs already used all 30 scenes. Repeated keys and clips are dependent. '
         'Clean FP uses the registered key on unmarked RGB masters. These rates measure different error modes.')
    matrix('Wrong-key FPR on the 24 additional scenes',[(a,g['new24']['attacks'][a]) for a in ATTACKS[1:]],lambda r:f"{r['wrong_fpr']:.3%}")
    para('## Paired tests on verified exact recovery')
    para('Wins and losses refer to RenderMark versus the indicated comparator. The scene test compares each scene’s number of verified attacks out of 11. '
         'The exact two-sided sign test excludes ties. Exact McNemar uses discordant binary pairs. The pooled 330-pair test is descriptive because attacks share scenes. '
         'Some HTML scenes also share source stories. All p-values are unadjusted. Full precision and tests for raw exact recovery and detection are in the JSON.')
    for m,test in d['statistics']['verified_exact'].items():
        para('### RenderMark vs '+label[m])
        rows=[('Scene sign',test['scene_sign']),('Pooled McNemar',test['pair_mcnemar']),*test['by_attack'].items()]
        table(['Comparison','n','Wins','Losses','Ties','Two-sided p'],[[a,r['n'],r['wins'],r['losses'],r['ties'],f"{r['p_two_sided']:.10g}"] for a,r in rows])
    para('## Original six-scene audit')
    num=o['non_native']['total']
    ctrl=d['fixed_input_replay']['non_native']['total']
    para(f"Verified-exact decisions matched on {num['same_verified_exact']}/462 full-pipeline attack pairs and "
         f"{ctrl['same_verified_exact']}/462 fixed-input pairs. The fixed-input comparison isolates the combined effect of decoding and inference. "
         "The two disagreement sets can overlap, so their difference cannot be attributed solely to re-encoding.")
    para('Each row counts matching observations against the frozen Pilot JSON. Identical input means SHA-256 agreement. Scores are compared at 12 decimals. '
         'Clip identity, decoded messages, detection and verified-exact outcomes are audited separately. Per-cell references and differences are in the JSON.')
    table(['Subset','n','Identical input','Score','Decoded bits','Detected','Exact','Verified'],
          [[name,r['n'],r['same_input'],r['same_score'],r.get('same_decoded_hex','—'),r['same_detected'],r.get('same_exact','—'),r.get('same_verified_exact','—')]
           for name,r in [(n,o[n]['total']) for n in ('non_native','native','clean')]+[(label[m],v) for m,v in o['non_native']['by_method'].items()]+
                         [(a,o['by_attack'][a]['total']) for a in ATTACKS[1:]]])
    diff=[r for r in o['comparisons'] if not (r['same_detected'] and r.get('same_exact',True))]
    if diff:
        para('### Changes in detection or exact recovery')
        table(['Scene','Method','Condition','Detected (old → new)','Exact (old → new)'],
              [[r['scene'],label[r['method']],r['attack'],f"{int(r['old_detected'])} → {int(r['old_detected'] if r['same_detected'] else not r['old_detected'])}",
                f"{int(r['old_exact'])} → {int(r['old_exact'] if r['same_exact'] else not r['old_exact'])}" if 'old_exact' in r else '—'] for r in diff])
    para('### Fixed-input replay')
    para('This diagnostic holds every Pilot input SHA-256 constant. Where the full run used identical bytes the new score is shared. All other files were separately decoded and scored with the same cloud adapters. Counts show agreement with the historical Pilot record. Changes with identical bytes reflect the decoding or inference environment. The full-run matrix above always uses its own generated results.')
    fixed=d['fixed_input_replay']
    table(['Subset','n','Score','Decoded bits','Detected','Exact','Verified'],
          [[name,r['n'],r['same_score'],r.get('same_decoded_hex','—'),r['same_detected'],r.get('same_exact','—'),r.get('same_verified_exact','—')]
           for name,r in [(n,fixed[n]['total']) for n in ('non_native','native','clean')]+[(label[m],v) for m,v in fixed['non_native']['by_method'].items()]])
    para('## Execution and interpretation')
    para(f"Hardware was {env['gpu']} with CUDA PyTorch {env['versions']['torch']} and a 15-core CPU quota. "
         f"Attack encodes used {env['ffmpeg'].split()[2]} except SD-VAE, which retained the Pilot cloud FFmpeg 4.4.2 path. "
         "The original Mac pipeline used FFmpeg 9.1 and MPS. Cross-platform rounding and different encoding libraries can change bits. "
         "The six-scene check uses independent re-scoring. For the four original methods, matching cached VAE outputs were reused only after both master and output hashes matched.")
    para('The 720p30 delivery uses format=yuv444p then H.264 medium CRF 28 with yuv420p output, except HEVC fast CRF 30. '
         'Rotation is 180° without correction. PiP uses a 70% inset and two overlay boxes. Spatial HQDN3D uses 10:8:0.000001:0.000001. '
         f"BM3D uses `{k.FILTER}`. Each clip is probed for frame count and format.")
    lp=d['protocol']['lpips']
    para(f"The Spectral-LPIPS wash is the Pilot proxy. Maximum pre-encode AlexNet LPIPS was {lp['maximum']:.8f} across {lp['n']:,} distinct-frame evaluations counted per clip. "
         "CompressAI uses learned-median quantization for the factorized MSE Q3 model. Both retain fp32. "
         "Real-ESRGAN uses half-size area downsampling, anime 6B ×4 and Lanczos4 resizing. The two fp16 SD-VAE variants decode the unscaled posterior mode and its perturbation with σ = 0.10. "
         "The first six seed indices follow Pilot, followed by the remaining Stage 8 order. Gaussian draws are shared by frame across methods.")
    check=d['protocol']['onnx_reference']
    para('TrustMark-Q combines three keyed copies per bit, ignoring four padding zeros. DWT-DCT-SVD uses U-band votes. RivaGAN uses the Pilot fp32 spatial convolution adapter with local ONNX weights on CUDA. '
         f"The single-frame CPU ONNX Runtime cross-check gave max absolute differences {check['encoder']['max_abs']:.8g} for the encoder and {check['decoder']['max_abs']:.8g} for the decoder. "
         'This is a numerical check, not bitwise equivalence. The original 32-bit channels use keyed XOR and registered-payload cosine verification. '
         'GPU latency includes contention with other stages. No thresholds, payloads or verification outcomes were tuned to the new cohort.')
    para('## Scene ledger')
    table(['Scene','Source','Payload (hex)','Frames','VAE seed','RenderMark verified /11'],
          [[r['scene'],r['generator'],r['payload_hex'],r['frames'],r['seed_base'],sum(v['verified_exact'] for v in d['records'] if v['scene']==r['scene'] and v['method']=='unified')] for r in d['scenes']])
    return '\n'.join(body)+'\n'

def replay_one(job,net=None):
    name,m=job
    s=scene(name)
    if net is None: net=detector(m)
    for old in OLD9['records']+OLD9['clean']:
        if old['scene']!=name or old['method']!=m: continue
        a=old['attack']
        p=verified(old['input'])
        target=WORK.parent/'replay'/s.slug/m/(a+'.json')
        if target.exists():
            assert read(target)['input']==old['input']
            continue
        score=k.scorepath(s,m,a)
        if score.is_file() and read(score)['input']['sha256']==old['input']['sha256']:
            data=read(score)
            source='same bytes scored in full run'
        else:
            data=k.infer(s,m,k.video(s,p),net)
            source='replayed frozen file'
        z=pilot.decision_score(data['score'])
        result=dict(scene=name,method=m,attack=a,input=old['input'],source=source,decision_score=z,
                    detected=z>TH[m],same_detected=(z>TH[m])==old['detected'],same_score=z==old['decision_score'])
        if a!='clean':
            exact=data['decoded_hex']==old['payload_hex']
            result.update(decoded_hex=data['decoded_hex'],same_decoded_hex=data['decoded_hex']==old['decoded_hex'],
                          exact=exact,same_exact=exact==old['exact'],verified_exact=exact and z>TH[m],
                          same_verified_exact=(exact and z>TH[m])==old['verified_exact'])
        save(target,result)
        print('fixed',s.slug,m,a,result['same_detected'],result.get('same_verified_exact','control'),flush=True)

def replay_summary():
    subprocess.run(['sha256sum','-c','--quiet','frozen6.sha256'],check=True)
    rows=[]
    for r in OLD9['records']+OLD9['clean']:
        name,m,a=r['scene'],r['method'],r['attack']
        row=read(WORK.parent/'replay'/scene(name).slug/m/(a+'.json'))
        assert row['input']==r['input'] and row['same_detected']==(row['detected']==r['detected'])
        if a!='clean': assert row['same_verified_exact']==(row['verified_exact']==r['verified_exact'])
        rows.append(row)
    def counts(items):
        return dict(n=len(items),**{f:sum(r[f] for r in items) for f in items[0] if f.startswith('same_')})
    def group(aa):
        subset=[r for r in rows if r['attack'] in aa]
        return dict(total=counts(subset),by_method={m:counts([r for r in subset if r['method']==m]) for m in METHODS})
    return dict(records=rows,non_native=group(ATTACKS[1:]),native=group(['native']),clean=group(['clean']))

def prepare():
    """Verify local masters and replay clips, then export the two RivaGAN graphs."""
    import imwatermark
    import onnx

    def manifest(name, refs):
        hashes = {}
        for ref in refs:
            path = verified(ref)
            hashes[path.relative_to(ROOT)] = ref['sha256']
        Path(name).write_text(''.join(f'{digest}  {path}\n' for path, digest in sorted(hashes.items())))
        print(name, len(hashes), 'files verified')

    masters = [q['marked_master'] for r in FAIR['scenes'] for q in r['quality'].values()]
    masters.extend(r['quality']['unified']['clean_master'] for r in FAIR['scenes'])
    assert len(masters) == 150
    sources = [FAIR_FILE, PILOT_FILE, *ROOT.glob('rendermark/*.py'), *ROOT.glob('experiments/*.py')]
    sources.extend(p for folder in ('ckpts', 'ckpts_v9') for p in (ROOT / folder).glob('*') if p.is_file())
    manifest('sources.sha256', masters + [fp(p) for p in sources])
    manifest('frozen6.sha256', [r['input'] for r in OLD9['records'] + OLD9['clean']])
    weights = {}
    for side in ('encoder', 'decoder'):
        path = Path(imwatermark.__file__).parent / f'rivagan_{side}.onnx'
        for tensor in onnx.load(path).graph.initializer:
            if not tensor.name.isdigit():
                weights[side + '/' + tensor.name] = onnx.numpy_helper.to_array(tensor)
    Path('detectors').mkdir(exist_ok=True)
    np.savez('detectors/onnx.npz', **weights)


def main():
    phase=sys.argv[1]
    methods=sys.argv[2:] or METHODS
    if phase!='vae': os.environ['PATH']=str(ROOT/'bin')+':'+os.environ['PATH']
    if phase=='prepare': prepare()
    elif phase=='final': final()
    elif phase=='replay_cpu': pool_map(replay_one,[(n,m) for n in pilot.IDS for m in ('unified','legacy','dwtdctsvd')],6)
    elif phase=='replay_gpu':
        import torch
        for m in ('videoseal','pixelseal','trustmark_q','rivagan'):
            net=detector(m)
            for n in pilot.IDS: replay_one((n,m),net)
            del net
            torch.cuda.empty_cache()
    elif phase=='dwt': pool_map(dwt,NAMES,10)
    elif phase=='score_cpu': pool_map(cpu_score,[(s.id,m) for s,m in jobs(methods)],8)
    elif phase=='quality': pool_map(quality,[(s.id,m) for s,m in jobs(methods)],6)
    elif phase=='score_gpu': gpu_score(methods)
    elif phase=='smoke': score_smoke(methods)
    elif phase in (WASH,COMP,SR): gpu_attack(phase,methods)
    elif phase=='embed_gpu': embed_gpu()
    elif phase=='vae': vae(methods)
    elif phase in ('cpu','bm'):
        attacks=(BM,) if phase=='bm' else ('crf28',*CONTROL)
        pool_map(cpu_encode,[(s.id,m,a) for s,m in jobs(methods) for a in attacks],32)
    else: raise ValueError(phase)

if __name__=='__main__': main()
