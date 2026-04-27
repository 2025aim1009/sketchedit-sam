
import os, sys, time, torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

from data.dataset         import get_train_loader
from models.style_encoder import StyleEncoder
from models.generator     import Generator
from models.discriminator import Discriminator
from models.sam_bridge    import bbox_to_mask
from losses               import (PerceptualLoss,
                                   adversarial_loss_discriminator,
                                   generator_total_loss)


class Config:
    BASE        = '/content/drive/MyDrive/DL'
    DATA_DIR    = '/content/celeba_hq_256'     # local SSD
    CKPT_DIR    = '/content/drive/MyDrive/DL/checkpoints'
    RESULT_DIR  = '/content/drive/MyDrive/DL/results'
    IMG_SIZE    = 256
    BATCH_SIZE  = 8
    NUM_EPOCHS  = 10
    LR_G        = 2e-4
    LR_D        = 1e-4    # ✅ FIX: D learns slower than G
    BETA1       = 0.5
    BETA2       = 0.999
    W_REC       = 1.0
    W_PERC      = 0.1
    W_ADV       = 0.05    # ✅ FIX: reduced adversarial weight
    LOG_EVERY   = 100
    SAMPLE_EVERY= 500
    SAVE_EVERY  = 1       # ✅ FIX: save every epoch
    D_STEPS     = 2       # ✅ FIX: update D every 2 steps only
    DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_WORKERS = 2


def save_samples(x, y0, y, mask, step, cfg):
    def denorm(t):
        return (t * 0.5 + 0.5).clamp(0,1)
    n   = min(4, x.shape[0])
    fig, axes = plt.subplots(n, 4, figsize=(16, 4*n))
    if n == 1: axes = axes[None,:]
    for i in range(n):
        for j, (img, title) in enumerate(zip([
            denorm(x[i]).permute(1,2,0).cpu().numpy(),
            denorm(x[i]*(1-mask[i])).permute(1,2,0).cpu().numpy(),
            denorm(y0[i]).permute(1,2,0).cpu().numpy(),
            denorm(y[i]).permute(1,2,0).cpu().numpy(),
        ], ['Original','Masked','Coarse','Final'])):
            axes[i,j].imshow(img.clip(0,1))
            axes[i,j].set_title(title if i==0 else '')
            axes[i,j].axis('off')
    plt.suptitle(f'Step {step}')
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.RESULT_DIR, f'sample_{step:06d}.png'), dpi=80)
    plt.close()


def save_checkpoint(style_enc, generator, disc,
                    opt_G, opt_D, epoch, step, cfg):
    path = os.path.join(cfg.CKPT_DIR, f'ckpt_epoch{epoch:03d}.pth')
    torch.save({
        'epoch'     : epoch,
        'step'      : step,
        'style_enc' : style_enc.state_dict(),
        'generator' : generator.state_dict(),
        'disc'      : disc.state_dict(),
        'opt_G'     : opt_G.state_dict(),
        'opt_D'     : opt_D.state_dict(),
    }, path)
    print(f"  [CKPT] Saved → {path}")


def load_checkpoint(style_enc, generator, disc,
                    opt_G, opt_D, path, device):
    ckpt = torch.load(path, map_location=device)
    style_enc.load_state_dict(ckpt['style_enc'])
    generator.load_state_dict(ckpt['generator'])
    disc.load_state_dict(ckpt['disc'])
    opt_G.load_state_dict(ckpt['opt_G'])
    opt_D.load_state_dict(ckpt['opt_D'])
    print(f"  [CKPT] Loaded ← {path}")
    return ckpt.get('epoch', 0), ckpt.get('step', 0)


def train(cfg=None, resume_from=None):
    if cfg is None:
        cfg = Config()

    os.makedirs(cfg.CKPT_DIR,  exist_ok=True)
    os.makedirs(cfg.RESULT_DIR,exist_ok=True)
    device = cfg.DEVICE

    print(f"\n{'='*50}")
    print(f"  SketchEdit-SAM Training  (GAN fix applied)")
    print(f"  D_STEPS={cfg.D_STEPS}  W_ADV={cfg.W_ADV}  LR_D={cfg.LR_D}")
    print(f"{'='*50}\n")

    loader = get_train_loader(
        cfg.DATA_DIR, cfg.BATCH_SIZE,
        cfg.IMG_SIZE, cfg.NUM_WORKERS)
    steps_per_epoch = len(loader)
    print(f"[Data] {steps_per_epoch} steps/epoch\n")

    style_enc = StyleEncoder(style_dim=256).to(device)
    generator = Generator(style_dim=256, base_ch=64).to(device)
    disc      = Discriminator().to(device)
    perc_loss = PerceptualLoss(device)

    opt_G = optim.Adam(
        list(style_enc.parameters()) + list(generator.parameters()),
        lr=cfg.LR_G, betas=(cfg.BETA1, cfg.BETA2))
    opt_D = optim.Adam(
        disc.parameters(),
        lr=cfg.LR_D, betas=(cfg.BETA1, cfg.BETA2))

    scheduler_G = optim.lr_scheduler.StepLR(opt_G, step_size=5, gamma=0.5)
    scheduler_D = optim.lr_scheduler.StepLR(opt_D, step_size=5, gamma=0.5)

    start_epoch = 0
    global_step = 0

    if resume_from and os.path.exists(resume_from):
        start_epoch, global_step = load_checkpoint(
            style_enc, generator, disc,
            opt_G, opt_D, resume_from, device)
        start_epoch += 1

    for epoch in range(start_epoch, cfg.NUM_EPOCHS):
        style_enc.train()
        generator.train()
        disc.train()

        t0      = time.time()
        running = {k:0 for k in
                   ['loss_D','loss_total','loss_rec','loss_perc','loss_adv']}

        for step, batch in enumerate(loader):
            x      = batch['image'].to(device)
            x_sta  = batch['x_sta'].to(device)
            x_sty  = batch['x_sty'].to(device)
            sketch = batch['sketch'].to(device)
            bbox   = batch['bbox'].to(device)
            mask   = bbox_to_mask(bbox, cfg.IMG_SIZE, device)

            # Forward
            vsty      = style_enc(x_sty, mask)
            y0, y1, y = generator(x, x_sta, mask, sketch, vsty, style_enc)

            # ✅ FIX: Update D every D_STEPS steps only
            if step % cfg.D_STEPS == 0:
                opt_D.zero_grad()
                loss_D = adversarial_loss_discriminator(
                             disc(x), disc(y.detach()))
                loss_D.backward()
                opt_D.step()
            else:
                loss_D = torch.tensor(0.0)

            # Update G
            opt_G.zero_grad()
            loss_G, ldict = generator_total_loss(
                y0, y1, y, x, mask, disc(y), perc_loss,
                w_rec=cfg.W_REC, w_perc=cfg.W_PERC, w_adv=cfg.W_ADV)
            loss_G.backward()
            torch.nn.utils.clip_grad_norm_(
                list(style_enc.parameters()) +
                list(generator.parameters()), max_norm=1.0)
            opt_G.step()

            running['loss_D']     += loss_D.item()
            running['loss_total'] += ldict['loss_total']
            running['loss_rec']   += ldict['loss_rec']
            running['loss_perc']  += ldict['loss_perc']
            running['loss_adv']   += ldict['loss_adv']
            global_step           += 1

            if global_step % cfg.LOG_EVERY == 0:
                n = cfg.LOG_EVERY
                print(f"Ep {epoch+1:02d}/{cfg.NUM_EPOCHS} | "
                      f"Step {step+1:04d}/{steps_per_epoch} | "
                      f"D:{running['loss_D']/n:.3f}  "
                      f"G:{running['loss_total']/n:.3f}  "
                      f"rec:{running['loss_rec']/n:.3f}  "
                      f"perc:{running['loss_perc']/n:.3f}  "
                      f"adv:{running['loss_adv']/n:.3f}")
                running = {k:0 for k in running}

            if global_step % cfg.SAMPLE_EVERY == 0:
                style_enc.eval(); generator.eval()
                with torch.no_grad():
                    save_samples(x, y0, y, mask, global_step, cfg)
                style_enc.train(); generator.train()

        print(f"\n[Epoch {epoch+1:02d}] "
              f"Time: {(time.time()-t0)/60:.1f} min")
        scheduler_G.step()
        scheduler_D.step()

        if (epoch+1) % cfg.SAVE_EVERY == 0:
            save_checkpoint(style_enc, generator, disc,
                            opt_G, opt_D, epoch+1, global_step, cfg)

    save_checkpoint(style_enc, generator, disc,
                    opt_G, opt_D, cfg.NUM_EPOCHS, global_step, cfg)
    print("\n✅ Training complete!")
    return style_enc, generator
