"""Chain-of-Restoration (CoR) evaluation on CDD-11 with OneRestore.

Modes
  single_text : one pass of the restorer with the TRUE composite type as text prompt (OneRestore-dagger protocol)
  single_blind: one pass with the visual embedder's prediction (OneRestore blind protocol)
  cor         : CoR. A MobileNetV3-small classifier over {bases..., clear} picks one basis per step (Eq. 6/7 of the CoR paper:
                v' = softmax + order*eps_o + eps_b, eps_b = -0.05 for bases containing low-light), the restorer removes it
                (text prompt = that basis), repeat until the classifier says clear or max_steps is reached.
Classifier input follows Algorithm 2 of the CoR paper: average of N random crops.
Metrics: PSNR / SSIM with OneRestore's tensor_metric (data_range 1) per degradation type, plus the mean over types.
"""
from devsel import _DEV
import os, json, argparse, random, time
import numpy as np, torch, torchvision
from PIL import Image
from torchvision import transforms
from utils.utils import load_embedder_ckpt, tensor_metric
from model.OneRestore import OneRestore


def load_restorer(path):
    ck = torch.load(path, map_location='cpu')
    sd = ck['state_dict'] if isinstance(ck, dict) and 'state_dict' in ck else ck
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    m = OneRestore(); m.load_state_dict(sd); return m.to(_DEV).eval()

TYPES = ['low', 'haze', 'rain', 'snow', 'low_haze', 'low_rain', 'low_snow', 'haze_rain', 'haze_snow', 'low_haze_rain', 'low_haze_snow']
resize224 = transforms.Compose([transforms.Resize([224, 224]), transforms.ToTensor()])


def load_cls(path):
    ck = torch.load(path, map_location='cpu')
    m = torchvision.models.mobilenet_v3_small(num_classes=len(ck['classes']))
    m.load_state_dict(ck['state_dict']); m.eval().to(_DEV)
    return m, ck['classes'], ck['patch']


@torch.no_grad()
def cls_probs(m, x, patch, n=12, rng=None):
    # x: [1,3,H,W] in [0,1]; Algorithm 2: mean of softmax over n random crops
    _, _, H, W = x.shape
    ps = min(patch, H, W); crops = []
    for _ in range(n):
        h = rng.randint(0, H - ps); w = rng.randint(0, W - ps)
        crops.append(x[:, :, h:h + ps, w:w + ps])
    c = torch.cat(crops, 0)
    c = (c - torch.tensor([0.485, 0.456, 0.406], device=c.device).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225], device=c.device).view(1, 3, 1, 1)
    return torch.softmax(m(c), -1).mean(0)


def pick(v, classes, eps_o, eps_low):
    v = v.clone()
    for i, c in enumerate(classes):
        if c == 'clear':
            continue
        v[i] += len(c.split('_')) * eps_o + (eps_low if 'low' in c.split('_') else 0.0)
    return classes[int(v.argmax())]


def main(a):
    rng = random.Random(a.seed); torch.manual_seed(a.seed)
    emb = load_embedder_ckpt(_DEV, freeze_model=True, ckpt_name=a.embedder)
    res = load_restorer(a.restorer)
    cls = load_cls(a.cls) if a.mode == 'cor' else None
    out = {'args': vars(a), 'per_type': {}, 'steps': {}}
    types = a.types.split(',') if a.types else TYPES
    for t in types:
        files = sorted(os.listdir(f'{a.test}/{t}'))[:a.limit or None]
        P = S = 0.0; steps_hist = {}; t0 = time.time()
        for f in files:
            hq = torch.Tensor((np.array(Image.open(f'{a.test}/clear/{f}').convert('RGB')) / 255).transpose(2, 0, 1)).unsqueeze(0).to(_DEV)
            lqi = Image.open(f'{a.test}/{t}/{f}').convert('RGB')
            x = torch.Tensor((np.array(lqi) / 255).transpose(2, 0, 1)).unsqueeze(0).to(_DEV)
            with torch.no_grad():
                if a.mode == 'single_text':
                    e, _, _ = emb([t], 'text_encoder'); y = res(x, e); k = 1
                elif a.mode == 'single_blind':
                    e, _, _ = emb(resize224(lqi).unsqueeze(0).to(_DEV), 'image_encoder'); y = res(x, e); k = 1
                else:
                    m, classes, patch = cls; y = x; k = 0; chain = []
                    while k < a.max_steps:
                        b = pick(cls_probs(m, y, patch, a.n_crops, rng), classes, a.eps_o, a.eps_low)
                        if b == 'clear':
                            break
                        e, _, _ = emb([b], 'text_encoder'); y = res(y, e).clamp(0, 1); k += 1; chain.append(b)
            y = y.clamp(0, 1)
            P += tensor_metric(hq, y, 'PSNR', data_range=1); S += tensor_metric(hq, y, 'SSIM', data_range=1)
            steps_hist[k] = steps_hist.get(k, 0) + 1
        out['per_type'][t] = {'psnr': float(P / len(files)), 'ssim': float(S / len(files)), 'n': len(files)}
        out['steps'][t] = steps_hist
        print(f'{t:15s} PSNR {P/len(files):.2f} SSIM {S/len(files):.4f} n={len(files)} steps={steps_hist} {time.time()-t0:.0f}s', flush=True)
    pt = out['per_type']
    out['mean_psnr'] = float(np.mean([v['psnr'] for v in pt.values()])); out['mean_ssim'] = float(np.mean([v['ssim'] for v in pt.values()]))
    print(f'MEAN over {len(pt)} types: PSNR {out["mean_psnr"]:.2f} SSIM {out["mean_ssim"]:.4f}', flush=True)
    json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['single_text', 'single_blind', 'cor'], required=True)
    p.add_argument('--restorer', required=True); p.add_argument('--embedder', default='./ckpts/embedder_model.tar')
    p.add_argument('--cls', default=None); p.add_argument('--test', default='../data/CDD-11_test')
    p.add_argument('--types', default=''); p.add_argument('--limit', type=int, default=0)
    p.add_argument('--eps-o', type=float, default=0.03); p.add_argument('--eps-low', type=float, default=-0.05)
    p.add_argument('--n-crops', type=int, default=12); p.add_argument('--max-steps', type=int, default=6)
    p.add_argument('--seed', type=int, default=0); p.add_argument('--out', required=True)
    main(p.parse_args())
