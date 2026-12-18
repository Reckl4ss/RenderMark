"""New adapters. Preserve frozen RGB, channel order and native net payload sizes."""
import hashlib, hmac
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2
CK=Path(__file__).resolve().parents[1]/'ckpts_v9'
TM='trustmark_q'

@lru_cache(12000)
def params(key,n):
    def digest(tag):
        return hmac.digest(key.encode(),b'rendermark-v9/rep/'+tag,'sha256')
    perm=np.array(sorted(range(n),key=lambda i:digest(b'order/'+i.to_bytes(2,'big'))))
    mask=np.unpackbits(np.frombuffer(digest(b'mask'),dtype=np.uint8))[:n]
    return perm,mask

def code(m,bits,key):
    if m!=TM: return bits ^ params(key,32)[1]
    perm,mask=params(key,96)
    return np.r_[np.repeat(bits,3)[perm]^mask,np.zeros(4,dtype=np.uint8)]

def evidence(m,x,bits,keys):
    # For a native 32-bit channel the proof needs a registered payload.
    # No verification bits are available for a key-only detector.
    x=np.asarray(x,np.float64)
    if not np.isfinite(x).all(): raise FloatingPointError('bad logits')
    if m==TM:
        x=x[:96]
        inv=np.empty((len(keys),96))
        for i,k in enumerate(keys):
            perm,mask=params(k,96)
            inv[i,perm]=x*(1.-2.*mask)
        soft=inv.reshape(-1,32,3).sum(2)
        e=x@x
        scores=((soft**2).sum(1)-e)/(2*e) if e else np.zeros(len(keys))
    else:
        soft=x*(1.-2.*np.array([params(k,32)[1] for k in keys]))
        norm=np.linalg.norm(x)*np.sqrt(32)
        scores=(soft*(2.*bits-1.)).sum(1)/norm if norm else np.zeros(len(keys))
    return soft[0],scores

class DWT:
    batch=1
    def embed(self,x,bits):
        from imwatermark.dwtDctSvd import EmbedDwtDctSvd
        return EmbedDwtDctSvd(bits.tolist(),32).encode(x[0,:,:,::-1])[None,:,:,::-1]
    def detect(self,x):
        import pywt
        a=pywt.dwt2(cv2.cvtColor(x[0],cv2.COLOR_RGB2YUV)[:,:,1],'haar')[0]
        blocks=a.reshape(90,4,160,4).transpose(0,2,1,3).reshape(-1,4,4)
        # Same DCT and singular values as invisible-watermark, batched SVD.
        packed=np.ascontiguousarray(blocks).reshape(-1,16).view('V128').reshape(-1)
        _,first,inv=np.unique(packed,return_index=True,return_inverse=True)
        dct=np.stack([cv2.dct(b) for b in blocks[first]])
        z=np.linalg.svd(dct,compute_uv=True)[1][:,0][inv]
        return ((z%36>18).reshape(-1,32).mean(axis=0)-.5)[None]

class TrustMark:
    batch=4
    def __init__(self):
        import torch
        from trustmark.unet import Unet1, SecretDecoder
        for name,net in [('encoder',Unet1(nmiddle=1,activ='silu')),('decoder',SecretDecoder(arch='resnet50'))]:
            state=torch.load(CK/(name+'_Q.ckpt'),map_location='cpu',weights_only=True)
            state=state.get('state_dict',state)
            net.load_state_dict({k[len(name)+1:]:v for k,v in state.items() if k.startswith(name+'.')},strict=True)
            setattr(self,name,net.eval().to('mps'))
    def prep(self,x,size):
        from PIL import Image
        import torch
        a=np.stack([np.array(Image.fromarray(f).resize((size,size),Image.Resampling.BILINEAR)) for f in x])
        return torch.from_numpy(a).permute(0,3,1,2).to('mps',torch.float32)/255.*2.-1.
    def embed(self,x,bits):
        import torch
        with torch.inference_mode():
            cover=self.prep(x,256)
            secret=torch.tensor(np.tile(bits,(len(x),1)),device='mps',dtype=torch.float32)
            stego=self.encoder(cover,secret)
            if getattr(self.encoder,'return_residual',False): stego=stego+cover
            res=stego.clamp(-1,1)-cover
            res=res-res.mean((2,3),keepdim=True)
            res=torch.nn.functional.interpolate(res,size=(720,1280),mode='bilinear')
            delta=res.permute(0,2,3,1).cpu().numpy()
            if not np.isfinite(delta).all(): raise FloatingPointError('bad TrustMark')
            return (np.clip(delta+x/127.5-1.,-1,1)*127.5+127.5).astype('uint8')
    def detect(self,x):
        import torch
        with torch.inference_mode(): return self.decoder(self.prep(x,245)).cpu().numpy()

class Riva:
    """Evaluate the two ONNX graphs as 2D convolutions (each kernel has temporal size 1)."""
    batch=1
    def __init__(self):
        import imwatermark, torch, onnx
        self.root=Path(imwatermark.__file__).parent
        self.weights={}
        for side in ('encoder','decoder'):
            graph=onnx.load(self.root/f'rivagan_{side}.onnx').graph
            self.weights[side]={v.name:torch.tensor(onnx.numpy_helper.to_array(v),device='mps')
                                for v in graph.initializer if not v.name.isdigit()}
    def infer(self,x,bits=None):
        import torch
        from torch.nn import functional as f
        d=self.weights['decoder' if bits is None else 'encoder']
        def layer(x,name):
            return f.conv2d(x,d[name+'.weight'].squeeze(2),d[name+'.bias'],padding=5)
        def norm(x,name):
            return f.batch_norm(x,d[name+'.running_mean'],d[name+'.running_var'],d[name+'.weight'],d[name+'.bias'])
        def trunk(x,name):
            return layer(norm(layer(x,name+'.0').tanh(),name+'.2'),name+'.3')
        with torch.inference_mode():
            x=torch.tensor(x[:,:,:,::-1].copy(),device='mps',dtype=torch.float32).permute(0,3,1,2)/127.5-1.
            att=norm(trunk(x,'_attention').tanh(),'_attention.5').softmax(1)
            if bits is not None:
                b=torch.tensor(bits,device='mps',dtype=torch.float32)*2-1
                z=(att*b[None,:,None,None]).sum(1,keepdim=True)
                y=x+.016*trunk(torch.cat((x,z),1),'_conv').tanh()
                out=y.permute(0,2,3,1).cpu().numpy()
            else:
                out=(trunk(x,'_conv')*att).mean((2,3)).cpu().numpy()
        if not np.isfinite(out).all(): raise FloatingPointError('RivaGAN')
        return out
    def embed(self,x,bits):
        return ((np.clip(self.infer(x,bits),-1,1)+1.)*127.5).astype('uint8')[:,:,:,::-1]
    def detect(self,x):
        return self.infer(x)-.52

    def compare(self,x,bits):
        import onnxruntime as ort
        op=ort.SessionOptions()
        op.intra_op_num_threads=2
        out={}
        for side in self.weights:
            session=ort.InferenceSession(str(self.root/f'rivagan_{side}.onnx'),op,providers=['CPUExecutionProvider'])
            data=dict(frame=(x[:,:,:,::-1].astype('float32')/127.5-1.).transpose(0,3,1,2)[:,:,None])
            arg=bits if side=='encoder' else None
            if arg is not None: data['data']=bits[None].astype('float32')
            raw=session.run(None,data)[0]
            expected=raw[:,:,0].transpose(0,2,3,1) if arg is not None else raw
            diff=np.abs(self.infer(x,arg)-expected)
            out[side]=dict(max_abs=float(diff.max()),mean_abs=float(diff.mean()))
        return out
