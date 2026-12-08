"""How much does the restoration ORDER matter for CoR? For every composite type of CDD-11:
 (1) oracle chains: every permutation of the true components, each step = text prompt of that component;
 (2) the classifier's own chain (Eq. 6/7) for several eps_low values, logging which basis it removes at each step."""
from devsel import _DEV
import os, json, argparse, random, itertools, collections
import numpy as np, torch
from PIL import Image
from utils.utils import load_embedder_ckpt, tensor_metric
from cor_eval import load_restorer, load_cls, cls_probs, pick

COMP = ['low_haze', 'low_rain', 'low_snow', 'haze_rain', 'haze_snow', 'low_haze_rain', 'low_haze_snow']


def main(a):
    emb = load_embedder_ckpt(_DEV, freeze_model=True, ckpt_name=a.embedder)
    res = load_restorer(a.restorer); m, classes, patch = load_cls(a.cls)
    E = {}
    def run(y, b):
        if b not in E:
            E[b] = emb([b], 'text_encoder')[0]
        return res(y, E[b]).clamp(0, 1)
    out = {}
    for t in a.types.split(','):
        files = sorted(os.listdir(f'{a.test}/{t}'))[:a.limit]
        perms = ['>'.join(p) for p in itertools.permutations(t.split('_'))]
        acc = {p: 0.0 for p in perms}; pol = {e: [0.0, collections.Counter()] for e in a.eps_low}
        for f in files:
            hq = torch.Tensor((np.array(Image.open(f'{a.test}/clear/{f}').convert('RGB')) / 255).transpose(2, 0, 1)).unsqueeze(0).to(_DEV)
            x = torch.Tensor((np.array(Image.open(f'{a.test}/{t}/{f}').convert('RGB')) / 255).transpose(2, 0, 1)).unsqueeze(0).to(_DEV)
            with torch.no_grad():
                for p in perms:
                    y = x
                    for b in p.split('>'):
                        y = run(y, b)
                    acc[p] += tensor_metric(hq, y, 'PSNR', data_range=1)
                for e in a.eps_low:
                    rng = random.Random(hash(f) % 10**6); y = x; chain = []
                    while len(chain) < 6:
                        b = pick(cls_probs(m, y, patch, 12, rng), classes, a.eps_o, e)
                        if b == 'clear':
                            break
                        y = run(y, b); chain.append(b)
                    pol[e][0] += tensor_metric(hq, y, 'PSNR', data_range=1); pol[e][1]['>'.join(chain)] += 1
        n = len(files)
        out[t] = {'oracle': {p: acc[p] / n for p in perms},
                  'policy': {str(e): {'psnr': pol[e][0] / n, 'chains': pol[e][1].most_common(4)} for e in a.eps_low}}
        print(t, ' | '.join(f'{p} {v:.2f}' for p, v in sorted(out[t]['oracle'].items(), key=lambda kv: -kv[1])), flush=True)
        for e in a.eps_low:
            print(f'   policy eps_low={e}: {out[t]["policy"][str(e)]["psnr"]:.2f}  chains {out[t]["policy"][str(e)]["chains"]}', flush=True)
    json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--restorer', required=True); p.add_argument('--cls', required=True)
    p.add_argument('--embedder', default='./ckpts/embedder_model.tar'); p.add_argument('--test', default='../data/CDD-11_test')
    p.add_argument('--types', default=','.join(COMP)); p.add_argument('--limit', type=int, default=60)
    p.add_argument('--eps-o', type=float, default=0.03); p.add_argument('--eps-low', type=lambda s: [float(v) for v in s.split(',')], default=[-0.05, -0.2, -0.5])
    p.add_argument('--out', required=True)
    main(p.parse_args())
