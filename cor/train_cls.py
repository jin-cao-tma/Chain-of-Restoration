"""Degradation Discriminator of CoR: MobileNetV3-small (torchvision) classifying {bases..., clear} on the TRAIN split only.
Paper settings: AdamW, lr 2e-3, batch 64; labels = degradation type of the training image. Random crops of --patch px
(test time: mean over 12 random crops, Algorithm 2)."""
from devsel import _DEV
import os, argparse, random, json, time
import numpy as np, torch, torchvision
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class DS(Dataset):
    def __init__(self, root, classes, patch, val=False, val_frac=0.05, seed=0):
        self.items = []
        for ci, c in enumerate(classes):
            fs = sorted(os.listdir(f'{root}/{c}'))
            random.Random(seed).shuffle(fs)
            k = int(len(fs) * val_frac)
            fs = fs[:k] if val else fs[k:]
            self.items += [(f'{root}/{c}/{f}', ci) for f in fs]
        self.t = transforms.Compose([transforms.RandomCrop(patch, pad_if_needed=True), transforms.RandomHorizontalFlip(),
                                     transforms.RandomVerticalFlip(), transforms.ToTensor(),
                                     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.t(Image.open(p).convert('RGB')), y


def main(a):
    classes = a.classes.split(',')
    tr = DataLoader(DS(a.train, classes, a.patch), batch_size=64, shuffle=True, num_workers=a.workers, drop_last=True)
    va = DataLoader(DS(a.train, classes, a.patch, val=True), batch_size=64, num_workers=a.workers)
    m = torchvision.models.mobilenet_v3_small(weights=torchvision.models.MobileNet_V3_Small_Weights.DEFAULT)
    m.classifier[3] = torch.nn.Linear(m.classifier[3].in_features, len(classes))
    m.to(_DEV)
    print('params %.2fM' % (sum(p.numel() for p in m.parameters()) / 1e6), flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(tr))
    for ep in range(a.epochs):
        m.train(); t0 = time.time(); L = 0
        for x, y in tr:
            x, y = x.to(_DEV), y.to(_DEV)
            loss = torch.nn.functional.cross_entropy(m(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); L += loss.item()
        m.eval(); c = n = 0
        with torch.no_grad():
            for x, y in va:
                c += (m(x.to(_DEV)).argmax(-1).cpu() == y).sum().item(); n += len(y)
        print(f'epoch {ep+1} loss {L/len(tr):.4f} val_acc {c/n:.4f} ({time.time()-t0:.0f}s)', flush=True)
    torch.save({'state_dict': m.state_dict(), 'classes': classes, 'patch': a.patch, 'val_acc': c / n}, a.out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='../data/CDD-11_train'); p.add_argument('--classes', required=True)
    p.add_argument('--patch', type=int, default=224); p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--workers', type=int, default=8); p.add_argument('--out', required=True)
    main(p.parse_args())
