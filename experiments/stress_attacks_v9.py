"""Offline attack models, one GPU model resident at a time."""
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import time
CK=Path(__file__).resolve().parents[1]/'ckpts_v9'
torch.set_num_threads(2)

def tensor(frames):
    return torch.from_numpy(np.array(frames,copy=True)).permute(0,3,1,2).to('mps',torch.float16)/255

def rgb(x):
    a=x.float().permute(0,2,3,1).cpu().numpy()
    if not np.isfinite(a).all(): raise FloatingPointError('non-finite model output')
    return (a*255).round().clip(0,255).astype('uint8')

class VAE:
    def __init__(self):
        from diffusers import AutoencoderKL
        self.model=AutoencoderKL.from_pretrained(CK,local_files_only=True,use_safetensors=True,
            torch_dtype=torch.float16).eval().to('mps',memory_format=torch.channels_last)
    @torch.inference_mode()
    def __call__(self,frames,seed):
        x=tensor(frames)*2-1
        z=self.model.encode(x).latent_dist.mode()
        noise=torch.randn(z.shape,generator=torch.Generator().manual_seed(seed)).to(z)
        return [rgb(self.model.decode(v).sample*.5+.5) for v in (z,z+noise*.10)]

def state(path):
    return torch.load(path,map_location='cpu',weights_only=True)

class Factorized:
    """CompressAI 1.2.8 FactorizedPrior eval path, bypass point-cloud imports.
    Quantize around learned medians. No entropy bitstream is needed for x_hat.
    """
    def __init__(self):
        d=state(next(CK.glob('bmshj2018*3*.tar')))
        self.med=d['entropy_bottleneck.quantiles'][:,0,1].view(1,-1,1,1).to('mps')
        self.weights={}
        for part in ('g_a','g_s'):
            for i in range(7):
                prefix=f'{part}.{i}.'
                if i%2==0:
                    a,b=d[prefix+'weight'],d[prefix+'bias']
                else:
                    def param(name):
                        key=prefix+name
                        bound=d[key+'_reparam.lower_bound.bound']
                        return d[key].maximum(bound)**2-d[key+'_reparam.pedestal']
                    a,b=param('gamma')[:,:,None,None],param('beta')
                self.weights[part,i]=a.to('mps'),b.to('mps')
    @torch.inference_mode()
    def __call__(self,frames,seed):
        x=torch.tensor(frames,device='mps',dtype=torch.float32).permute(0,3,1,2)/255.
        for part in ('g_a','g_s'):
            if part=='g_s': x=(x-self.med).round()+self.med
            for i in range(7):
                a,b=self.weights[part,i]
                if i%2:
                    z=F.conv2d(x.square(),a,b)
                    x=x*(z.rsqrt() if part=='g_a' else z.sqrt())
                elif part=='g_a':
                    x=F.conv2d(x,a,b,stride=2,padding=2)
                else:
                    x=F.conv_transpose2d(x,a,b,stride=2,padding=2,output_padding=1)
        return [rgb(x)]

class ESRGAN:
    """RRDBNet x4, 6 blocks. Matches the parameter names of the official anime checkpoint."""
    def __init__(self):
        d=state(CK/'RealESRGAN_x4plus_anime_6B.pth')['params_ema']
        self.d={k:v.to('mps',torch.float16) for k,v in d.items()}
    def conv(self,x,p,act=True):
        y=F.conv2d(x,self.d[p+'.weight'],self.d[p+'.bias'],padding=1)
        return F.leaky_relu(y,.2,inplace=True) if act else y
    @torch.inference_mode()
    def __call__(self,frames,seed):
        import cv2
        small=np.stack([cv2.resize(x,(640,360),interpolation=cv2.INTER_AREA) for x in frames])
        first=self.conv(tensor(small),'conv_first',False)
        x=first
        for i in range(6):
            skip=x
            for j in range(1,4):
                y=[x]
                for k in range(1,6):
                    z=self.conv(torch.cat(y,dim=1),f'body.{i}.rdb{j}.conv{k}',k<5)
                    y.append(z)
                x=x+.2*z
            x=skip+.2*x
        x=first+self.conv(x,'conv_body',False)
        x=self.conv(F.interpolate(x,scale_factor=2,mode='nearest'),'conv_up1')
        # Four rows of overlap at x2 cover all three remaining x4 convolutions.
        stripes=[]
        for start in range(0,720,120):
            a,b=max(start-4,0),min(start+124,720)
            z=self.conv(F.interpolate(x[:,:,a:b],scale_factor=2,mode='nearest'),'conv_up2')
            z=self.conv(self.conv(z,'conv_hr'),'conv_last',False)
            stripes.append(z[:,:,2*(start-a):2*(start-a)+240])
        y=rgb(torch.cat(stripes,dim=2))
        return [np.stack([cv2.resize(f,(1280,720),interpolation=cv2.INTER_LANCZOS4) for f in y])]

class Spectral:
    """Detector-free spectral amplitude edit and LPIPS-constrained spatial smoothing.
    This is a local proxy, not the two optimization routines of UnMarker.
    """
    def __init__(self):
        import lpips
        self.net=lpips.LPIPS(net='alex',verbose=False).eval().to('mps')
        fy,fx=np.fft.fftfreq(720)[:,None],np.fft.rfftfreq(1280)[None,:]
        r=np.sqrt(fx**2+fy**2)
        self.mask=(1.-.45*np.clip((r-.045)/.21,0,1)).astype('float32')
        self.values=[]
    @torch.inference_mode()
    def __call__(self,frames,seed):
        from scipy import fft
        import cv2
        x=frames[0].astype('float32')
        freq=fft.rfft2(x,axes=(0,1))
        f=fft.irfft2(freq*self.mask[:,:,None],axes=(0,1))
        # Restrict the candidate to an edge-aware spatial filter direction.
        delta=cv2.bilateralFilter(f,7,25.,2.)-x
        def prep(u):
            return torch.tensor(u,device='mps',dtype=torch.float32).permute(0,3,1,2)/127.5-1.
        ref=prep(frames)
        for strength in (1.,.75,.5,.25,0.):
            trial=np.clip(np.rint(x+strength*delta),0,255).astype('uint8')[None]
            loss=self.net(ref,prep(trial)).item()
            if not np.isfinite(loss): raise FloatingPointError('LPIPS')
            if loss<=.02:
                self.values.append((strength,loss))
                return [trial]
        raise ValueError('LPIPS line search')
