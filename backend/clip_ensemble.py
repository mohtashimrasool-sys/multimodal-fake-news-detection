"""Offline six-class CLIP and legacy ensemble."""
import os
import base64,io,json,re
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms
from transformers import CLIPModel,CLIPTokenizer
from PIL import Image
import config

class Encoder:
    def __init__(self,base):
        self.tokenizer=CLIPTokenizer.from_pretrained(str(base),local_files_only=True)
        self.net=CLIPModel.from_pretrained(str(base),local_files_only=True,weights_only=True).eval()
        cfg=json.loads((base/'preprocessor_config.json').read_text())
        self.transform=transforms.Compose([transforms.Resize(224,interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize(cfg['image_mean'],cfg['image_std'])])
    @torch.inference_mode()
    def encode_text(self, texts):
        m=self.net
        e=self.tokenizer(texts,truncation=True,max_length=77,padding=True,return_tensors='pt')
        t=m.text_model(input_ids=e.input_ids,attention_mask=e.attention_mask)
        # Eight contiguous phrase bins, independent of the padded batch length.
        tokens=m.text_projection(t.last_hidden_state)
        text=[]
        for seq,n in zip(tokens,e.attention_mask.sum(1).tolist()):
            text.append(F.adaptive_avg_pool1d(seq[1:max(2,n-1)].T,8).T)
        text=torch.cat((m.text_projection(t.pooler_output)[:,None,:],torch.stack(text)),1)
        return F.normalize(text,dim=-1)

    @torch.inference_mode()
    def encode_images(self, images):
        m=self.net
        x=torch.stack([self.transform(raw) for raw in images])
        v=m.vision_model(pixel_values=x)
        regions=v.last_hidden_state[:,1:].transpose(1,2).reshape(len(images),-1,7,7)
        regions=F.adaptive_avg_pool2d(regions,(3,3)).flatten(2).transpose(1,2)
        image=m.visual_projection(m.vision_model.post_layernorm(torch.cat((v.last_hidden_state[:,:1],regions),1)))
        return F.normalize(image,dim=-1)

    def encode(self, texts, images):
        t,v=self.encode_text(texts),self.encode_images(images)
        if not torch.isfinite(t).all() or not torch.isfinite(v).all():
            raise ValueError("Invalid CLIP features")
        return t,v


class Cross(nn.Module):
    def __init__(self):
        super().__init__()
        self.t=nn.Sequential(nn.Linear(512,96),nn.LayerNorm(96))
        self.v=nn.Sequential(nn.Linear(512,96),nn.LayerNorm(96))
        self.tv=nn.MultiheadAttention(96,4,batch_first=True,dropout=.1)
        self.vt=nn.MultiheadAttention(96,4,batch_first=True,dropout=.1)
        self.head=nn.Sequential(nn.BatchNorm1d(1409),nn.Dropout(.35),
            nn.Linear(1409,256),nn.BatchNorm1d(256),nn.GELU(),nn.Dropout(.4),nn.Linear(256,6))

    def forward(self,t,v):
        a,b=self.t(t*22),self.v(v*22)
        x=self.tv(a[:,:1],b[:,1:],b[:,1:],need_weights=False)[0][:,0]
        y=self.vt(b[:,:1],a[:,1:],a[:,1:],need_weights=False)[0][:,0]
        sim=(t[:,0]*v[:,0]).sum(1,keepdim=True)
        return self.head(torch.cat([t[:,0],v[:,0],sim,x,y,a[:,0]*x,b[:,0]*y],1))


class Ensemble:
    def __init__(self,root,settings):
        self.encoder=Encoder(root/'clip')
        self.weight=settings['clip_weight']
        self.scale=settings['previous_temperature']
        adapter=root/'external_adapter.pt'
        self.adapter=torch.load(adapter,map_location='cpu',weights_only=True) if adapter.exists() else None
        self.revision = None
        mode = os.getenv("FND_NEWS_REVISION", "1")
        revision = root / ("regularized.pt" if mode == "regularized" else "news_revision.pt")
        if mode == "regularized" and not revision.is_file():
            raise FileNotFoundError("Missing experimental regularized.pt")
        if revision.exists() and mode != "0":
            from news_revision import load_revision
            self.revision = load_revision(revision)
        self.calibrated = None
        calibration = root / "calibrated_news.pt"
        if (mode == "1" and self.revision is not None and self.adapter is not None
                and os.getenv("FND_CALIBRATED_NEWS", "1") == "1" and calibration.is_file()):
            from calibrated_news import load_checked
            self.calibrated = load_checked(calibration)
        self.models=[]
        for state in torch.load(root/'cross.pt',map_location='cpu',weights_only=True):
            net=Cross()
            net.load_state_dict(state)
            self.models.append(net.eval())

    def adapt(self,t,v,result,temperature):
        """Use the external head only on agreement of both domain detectors."""
        state=self.adapter
        if state is None:
            return result
        x=torch.cat([t[:,0],v[:,0]],dim=1)
        def linear(layer):
            center,weights,bias=layer
            return (x-center)@weights+bias
        eligible=(linear(state['detector'])>state['threshold']) & (
            linear(state['sparse'])>state['sparse_threshold'])
        external=linear(state['head'])/state['temp']
        stronger=external.softmax(1).amax(1)>(result/temperature).softmax(1).amax(1)
        return torch.where((eligible & stronger)[:,None],external*temperature,result)

    @torch.inference_mode()
    def run(self,p,text,image,explain):
        # Only the perturbed modality needs re-encoding. Keep features local to this request.
        def text_features(texts):
            enc=p.tokenizer(texts,truncation=True,max_length=config.MAX_TEXT_LENGTH,
                            padding=True,return_tensors='pt').to(config.DEVICE)
            return self.encoder.encode_text(texts),p.model.encode_text(enc.input_ids,enc.attention_mask)

        def image_features(images):
            pix=torch.stack([p.transform(im) for im in images]).to(config.DEVICE)
            return self.encoder.encode_images(images),p.model.img_enc(pix)

        original_text=text_features([text])
        original_image=image_features([image])
        def score(texts=None,images=None):
            t,tx=original_text if texts is None else text_features(texts)
            v,im=original_image if images is None else image_features(images)
            n=max(len(t),len(v))
            t,v=[x.half().float().expand(n,-1,-1) for x in (t,v)]
            clip=torch.stack([m(t,v) for m in self.models]).mean(0)
            legacy=p.model.fuse(tx.expand(n,-1),im.expand(n,-1)).cpu()
            result=self.weight*clip+(1-self.weight)*legacy/self.scale
            result=config.fakeddit_logits_to_app(result)
            result=self.adapt(t,v,result,p.temperature)
            if self.revision is not None:
                from news_revision import refine
                result = refine(self.revision, t[:, 0], v[:, 0], images or [image], result, p.temperature)
            if self.calibrated is not None:
                from calibrated_news import refine as calibrated_refine
                result = calibrated_refine(self.calibrated, t[:, 0], v[:, 0], result, p.temperature)
            if not torch.isfinite(result).all():
                raise ValueError("Invalid ensemble scores")
            return result

        z=score()
        if not explain: return z,None
        target=z.argmax(1).item()
        prob=(z/p.temperature).softmax(1)[0,target].item()
        def changes(texts,images):
            return ((prob-(score(texts,images)/p.temperature).softmax(1)[:,target])*100).tolist()
        words=list(re.finditer(r'\S+',text))[:24]
        tokens=[]
        for i in range(0,len(words),8):
            group=words[i:i+8]
            delta=changes([text[:w.start()]+' '+text[w.end():] for w in group],None)
            tokens.extend(dict(word=w.group(),delta_pp=round(d,3)) for w,d in zip(group,delta))
        # Occlude the same original pixels for both image encoders.
        side=min(image.size)
        x,y=(image.width-side)//2,(image.height-side)//2
        crop=image.crop((x,y,x+side,y+side)).resize((224,224))
        mask=Image.new('L',crop.size)
        values=[]
        for row in range(3):
            batch=[]
            for col in range(3):
                im=image.copy()
                im.paste((125,120,110),(x+col*side//3,y+row*side//3,x+(col+1)*side//3,y+(row+1)*side//3))
                batch.append(im)
            values.extend(changes(None,batch))
            del batch,im
        peak=max(values)
        for i,d in enumerate(values):
            r,c=divmod(i,3)
            mask.paste(int(180*max(0,d)/max(peak,1e-6)),(c*224//3,r*224//3,(c+1)*224//3,(r+1)*224//3))
        overlay=Image.composite(Image.new('RGB',crop.size,'#ff4900'),crop,mask)
        buf=io.BytesIO()
        overlay.save(buf,'PNG')
        return z,dict(tokens=tokens,has_heat=peak>0,overlay='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode('ascii'))
