"""Explicit, bounded fetches only. Run in .venv_gpu before the offline experiment."""
from pathlib import Path
import hashlib, json, subprocess, sys
from importlib import metadata
import argparse

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'ckpts_v9'
OUT = ROOT / 'outputs_v9_killer'
MAN = OUT / 'download_manifest_v9.json'
files = json.loads(MAN.read_text())['files'] if MAN.exists() else []
def save():
    size = sum(x['bytes'] for x in files)
    for x in files:
        if 'package' in x:
            try:
                x['installed'] = metadata.version(x['package'])
            except metadata.PackageNotFoundError:
                x['installed'] = None
    data = dict(files=files, total_bytes=size, total_MB=size/1e6,
                checkpoint_bytes=sum(x['bytes'] for x in files if x['kind']=='weight'),
                budget_bytes=550000000, python=sys.version,
                note='Decimal MB. Counts archives once, including bundled RivaGAN models. No HTTP metadata or decompressed duplicates.')
    data['bundled_onnx']=[]
    for path in sorted((ROOT/'.venv_gpu/lib/python3.9/site-packages/imwatermark').glob('*.onnx')):
        data['bundled_onnx'].append(dict(path=str(path.relative_to(ROOT)),name=path.name,bytes=path.stat().st_size,
            MB=path.stat().st_size/1e6,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            source='inside invisible_watermark-0.2.0-py3-none-any.whl, counted in package'))
    data['weights_with_bundled_bytes']=data['checkpoint_bytes']+sum(x['bytes'] for x in data['bundled_onnx'])
    data['runtime']={k:metadata.version(k) for k in ['torch','torchvision','numpy','scipy','lpips','opencv-python-headless','PyWavelets']}
    data['loading']='Selected inference dependencies only. TrustMark U-Net and ResNet modules loaded directly. OpenCV headless. CompressAI image-only evaluation reimplemented without torch_geometric. No third-party training stack installed.'
    MAN.write_text(json.dumps(data, indent=2)+'\n')

def fetch(name,url,limit,sha=None,kind='weight',**extra):
    path=CACHE/name
    old=next((x for x in files if x['name']==name),None)
    if not old:
        assert limit<350000000 and sum(x['bytes'] for x in files)+limit<=550000000
        print(name,limit,flush=True)
        subprocess.run(['curl','-fsSL','--max-filesize',str(limit),'--max-time','900','-C','-','-o',str(path),url], check=True)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if sha: assert digest==sha, name
    if old:
        assert digest==old['sha256']
    else:
        files.append(dict(name=name,path=str(path.relative_to(ROOT)),url=url,sha256=digest,bytes=path.stat().st_size,
                          MB=path.stat().st_size/1e6,kind=kind,**extra))
        save()
    return str(path)

def package(spec):
    import requests
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename
    name,version=spec.split('==')
    d=requests.get(f'https://pypi.org/pypi/{name}/{version}/json',timeout=30).json()
    tags=set(sys_tags())
    picks=[x for x in d['urls'] if x['filename'].endswith('whl') and parse_wheel_filename(x['filename'])[-1]&tags]
    x=min(picks,key=lambda x:x['size']) if picks else next(x for x in d['urls'] if x['filename'].endswith('.tar.gz'))
    return fetch(x['filename'],x['url'],x['size'],x['digests']['sha256'],'package',package=name,version=version)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specs", nargs="*", help="Use models for weights or name==version for packages. The default installs the benchmark dependencies.")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    if 'models' in args.specs:
        base='https://huggingface.co/stabilityai/sd-vae-ft-mse/resolve/main/'
        fetch('config.json',base+'config.json',8192,kind='config')
        fetch('diffusion_pytorch_model.safetensors',base+'diffusion_pytorch_model.safetensors',334643276,'a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815')
        name='RealESRGAN_x4plus_anime_6B.pth'
        fetch(name,'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/'+name,17938799)
    else:
        specs=args.specs or 'diffusers==0.30.3 importlib-metadata==8.7.0 zipp==3.23.0 invisible-watermark==0.2.0 onnxruntime==1.19.2 protobuf==5.29.5 coloredlogs==15.0.1 humanfriendly==10.0 flatbuffers==24.12.23 compressai==1.2.8 trustmark==0.9.2 wheel==0.45.1'.split()
        paths=[package(x) for x in specs]
        for group in [['wheel-'],['.whl'],['.tar.gz']]:
            selected=[p for p in paths if any(x in Path(p).name for x in group)]
            if selected: subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--no-build-isolation',*selected],check=True)
    save()

    if 'models' in args.specs:
        for name, size, checksum in [('trustmark_Q.yaml',2009,'fe40df84a7feeebfceb7a7678d7e6ec6'),('encoder_Q.ckpt',17302074,'700328b8754db934b2f6cb5e5185d81f'),('decoder_Q.ckpt',47652460,'4ced90e9cfe13e3295ad082887fe9187')]:
            p=fetch(name,'https://cai-watermark.adobe.net/watermarking/trustmark-models/'+name,size,kind='config' if name.endswith('yaml') else 'weight')
            assert hashlib.md5(Path(p).read_bytes()).hexdigest()==checksum
        name='bmshj2018-factorized-prior-3-5c6f152b.pth.tar'
        p=fetch(name,'https://compressai.s3.amazonaws.com/models/v1/'+name,12114211)
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest().startswith('5c6f152b')
