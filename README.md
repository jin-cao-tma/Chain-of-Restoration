# <img src = "imgs/chain.png" width=21pt > Chain-of-Restoration: Multi-Task Image Restoration Models are Zero-Shot Step-by-Step Universal Image Restorers

[![paper](https://img.shields.io/badge/arXiv-Paper-<COLOR>.svg)](https://arxiv.org/abs/2410.08688)

> **Abstract:** *Despite previous works typically targeting isolated degradation types, recent research has increasingly focused on addressing composite degradations which involve a complex interplay of multiple different isolated degradations. Recognizing the challenges posed by the exponential number of possible degradation combinations, we propose Universal Image Restoration (UIR), a new task setting that requires models to be trained on a set of degradation bases and then remove any degradation that these bases can potentially compose in a zero-shot manner. Inspired by the Chain-of-Thought which prompts LLMs to address problems step-by-step, we propose the Chain-of-Restoration (CoR), which instructs models to step-by-step remove unknown composite degradations. By integrating a simple Degradation Discriminator into pre-trained multi-task models, CoR facilitates the process where models remove one degradation basis per step, continuing this process until the image is fully restored from the unknown composite degradation. Extensive experiments show that CoR significantly improves model performance in removing composite degradations, achieving results comparable to or surpassing those of State-of-The-Art (SoTA) methods trained on all degradations.*

<img src = "imgs/outline.png" width=1200pt>

## Code

The code used for the paper was lost. This repository contains a re-implementation of CoR on top of [OneRestore](https://github.com/gy65896/OneRestore) (ECCV'24), evaluated on CDD-11. It was written in December 2026.

| Path | Content |
|---|---|
| `cor/cor_eval.py` | CoR inference and evaluation: the Degradation Discriminator with soft margins (Eq. 6/7), the average over 12 random crops (Algorithm 2), and per-type PSNR/SSIM |
| `cor/train_cls.py` | Degradation Discriminator training: MobileNetV3-small, AdamW, lr 2e-3, batch 64 |
| `cor/order_probe.py` | Effect of the restoration order: every permutation of the true components vs. the discriminator's own chain |
| `cor/devsel.py` | Device selection (CUDA / Intel XPU / CPU) |
| `onerestore.patch` | Small fixes to OneRestore at commit `23a2e6a`: device selection, new scikit-image API, no DataParallel, on-the-fly training crops, comma-separated degradation lists |
| `stubs/` | Import stubs for `fasttext` / `gensim`; OneRestore imports them but never uses them with the GloVe embedder |
| `checkpoints/cls_{1,2,3}order.pt` | Trained Degradation Discriminators. Classes: 1-order = l, h, r, s, clear; 2-order adds the five 2-order combinations; 3-order covers all 11 types plus clear |
| `results/` | JSON outputs of every number below |

### Setup

```bash
bash setup.sh                      # clones OneRestore@23a2e6a, applies the patch, copies cor/*.py
export PYTHONPATH=$PWD/stubs:$PYTHONPATH
cd OneRestore
# checkpoints: https://huggingface.co/gy65896/OneRestore  -> ckpts/embedder_model.tar, ckpts/onerestore_cdd-11.tar
# data:        https://huggingface.co/datasets/gy65896/CDD-11 (train.zip, test.zip) -> ../data/CDD-11_train, ../data/CDD-11_test
pip install torch torchvision scikit-image pandas h5py huggingface_hub
```

### Evaluation

```bash
# Degradation Discriminator (or use checkpoints/cls_*order.pt)
python train_cls.py --classes low,haze,rain,snow,clear --out ../checkpoints/cls_1order.pt

# CoR with the bases of a given order (eps_o = 0.03, eps_b(low) = -0.05, 12 crops, at most 6 steps)
python cor_eval.py --mode cor --restorer ckpts/onerestore_cdd-11.tar --cls ../checkpoints/cls_1order.pt --out cor_1order.json
# one step only (the discriminator picks one basis, no chain)
python cor_eval.py --mode cor --max-steps 1 --restorer ckpts/onerestore_cdd-11.tar --cls ../checkpoints/cls_1order.pt --out 1step_1order.json
# OneRestore with the ground-truth prompt (non-blind) or its visual embedder (blind)
python cor_eval.py --mode single_text  --restorer ckpts/onerestore_cdd-11.tar --out single_text.json
python cor_eval.py --mode single_blind --restorer ckpts/onerestore_cdd-11.tar --out single_blind.json
```

### Results on CDD-11 (11 types × 200 test images, mean PSNR / SSIM)

All rows use the released `onerestore_cdd-11.tar` and no retraining. The "order" restricts which bases CoR may use, both as text prompts and as discriminator classes.

This is **not** the paper's protocol. In the paper, the 1-order and 2-order OneRestore models were trained only on bases of that order. The released model has seen every composite type during training.

| Bases CoR may use | w/o CoR (one step) | + CoR | Paper w/o CoR | Paper + CoR |
|---|---|---|---|---|
| 1-order (l, h, r, s) | 22.54 / 0.7695 | 26.39 / 0.8452 | 21.43 / 0.7226 | 27.94 / 0.8541 |
| 1- and 2-order | 27.32 / 0.8577 | 28.01 / 0.8713 | 27.28 / 0.8437 | 28.84 / 0.8794 |
| all (3-order) | 28.70 / 0.8827 (GT prompt) | 28.49 / 0.8802 | 28.72 / 0.8821 | – |

The blind OneRestore baseline (visual embedder) reaches 28.44 / 0.8790; the paper reports 28.47 / 0.8784.

A 1-order OneRestore retrained from scratch with this code, for 20 epochs only (about 12% of the original schedule), reaches 20.87 → 24.22 with CoR. Its per-type numbers are in `results/selftrained_*`.

`results/order_probe_*.json` shows the effect of the restoration order. On haze+rain, removing rain first is 5.2 dB better than removing haze first. On average over the 11 types, picking the best order for every type adds about 0.3 dB.
