
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# ════════════════════════════════════════════════════════════════
#  Perceptual Loss (VGG16 features)
# ════════════════════════════════════════════════════════════════

class PerceptualLoss(nn.Module):
    """
    Compares VGG16 feature maps of generated vs real image.
    Captures high-level similarity (faces look like faces)
    that pixel-wise L1 loss misses completely.

    Uses relu1_2, relu2_2, relu3_3 layers — early-to-mid
    features capture texture and structure well.
    """
    def __init__(self, device='cuda'):
        super().__init__()
        vgg    = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
        # Slice into 3 stages
        self.s1 = nn.Sequential(*list(vgg)[:4]).to(device)   # relu1_2
        self.s2 = nn.Sequential(*list(vgg)[4:9]).to(device)  # relu2_2
        self.s3 = nn.Sequential(*list(vgg)[9:16]).to(device) # relu3_3

        # Freeze VGG — we never train it
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, pred, target):
        """
        Args:
            pred   : (B,3,H,W) generated image  [-1,1]
            target : (B,3,H,W) real image        [-1,1]

        Returns:
            loss : scalar
        """
        # VGG expects [0,1] input
        pred   = (pred   + 1.0) / 2.0
        target = (target + 1.0) / 2.0

        loss = 0.0
        p, t = pred, target
        for stage in [self.s1, self.s2, self.s3]:
            p = stage(p)
            t = stage(t)
            loss += F.l1_loss(p, t.detach())
        return loss


# ════════════════════════════════════════════════════════════════
#  Reconstruction Loss
# ════════════════════════════════════════════════════════════════

def reconstruction_loss(pred, target, mask=None):
    """
    L1 loss — weighted more inside the edit region.

    Inside mask : weight 6  (model must get the edit right)
    Outside mask: weight 1  (should stay same as original)

    Args:
        pred   : (B,3,H,W)
        target : (B,3,H,W)
        mask   : (B,1,H,W) or None

    Returns:
        loss : scalar
    """
    if mask is None:
        return F.l1_loss(pred, target)

    diff = torch.abs(pred - target)

    # Weighted: inside region matters more
    loss_inside  = (diff * mask).mean()
    loss_outside = (diff * (1.0 - mask)).mean()

    return 6.0 * loss_inside + 1.0 * loss_outside


# ════════════════════════════════════════════════════════════════
#  Adversarial Loss (Hinge)
# ════════════════════════════════════════════════════════════════

def adversarial_loss_discriminator(real_scores, fake_scores):
    """
    Hinge loss for discriminator.
    Real scores should be > 1, fake scores should be < -1.

    loss_D = mean(ReLU(1 - real)) + mean(ReLU(1 + fake))
    """
    loss_real = F.relu(1.0 - real_scores).mean()
    loss_fake = F.relu(1.0 + fake_scores).mean()
    return loss_real + loss_fake


def adversarial_loss_generator(fake_scores):
    """
    Hinge loss for generator.
    Generator wants discriminator to score its output as real (high).

    loss_G = -mean(fake_scores)
    """
    return -fake_scores.mean()


# ════════════════════════════════════════════════════════════════
#  Style Loss
# ════════════════════════════════════════════════════════════════

def gram_matrix(feat):
    """
    Gram matrix of a feature map — captures texture/style.
    G = F × Fᵀ  (correlations between feature channels)
    """
    B, C, H, W = feat.shape
    f = feat.view(B, C, H * W)
    return torch.bmm(f, f.transpose(1, 2)) / (C * H * W)


def style_loss(pred_feats, target_feats):
    """
    Compares gram matrices of feature maps.
    Ensures the generated region has the same texture/style
    as the original — not just similar pixel values.

    Args:
        pred_feats   : list of feature tensors from VGG
        target_feats : list of feature tensors from VGG

    Returns:
        loss : scalar
    """
    loss = 0.0
    for p, t in zip(pred_feats, target_feats):
        loss += F.l1_loss(gram_matrix(p), gram_matrix(t.detach()))
    return loss


# ════════════════════════════════════════════════════════════════
#  Combined Generator Loss
# ════════════════════════════════════════════════════════════════

def generator_total_loss(y0, y1, y, x, mask,
                         fake_scores, perceptual_fn,
                         w_rec=1.0, w_perc=0.1, w_adv=0.1):
    """
    Total generator loss combining all terms.

    L_total = w_rec  × L_reconstruction   (pixel accuracy)
            + w_perc × L_perceptual        (feature similarity)
            + w_adv  × L_adversarial       (fooling discriminator)

    Weights:
        w_rec  = 1.0  — strongest signal, drives basic learning
        w_perc = 0.1  — keeps features realistic
        w_adv  = 0.1  — light adversarial pressure

    Args:
        y0, y1, y    : coarse / refined / blended outputs
        x            : original image (ground truth)
        mask         : edit region mask
        fake_scores  : discriminator scores on generated output
        perceptual_fn: PerceptualLoss instance
        w_*          : loss weights

    Returns:
        total_loss : scalar
        loss_dict  : dict of individual losses (for logging)
    """
    # Reconstruction — applied to all three outputs
    l_rec = (reconstruction_loss(y0, x, mask) +
             reconstruction_loss(y1, x, mask) +
             reconstruction_loss(y,  x, mask))

    # Perceptual — only on final blended output
    l_perc = perceptual_fn(y, x)

    # Adversarial — fool the discriminator
    l_adv = adversarial_loss_generator(fake_scores)

    total = w_rec * l_rec + w_perc * l_perc + w_adv * l_adv

    return total, {
        'loss_rec'  : l_rec.item(),
        'loss_perc' : l_perc.item(),
        'loss_adv'  : l_adv.item(),
        'loss_total': total.item(),
    }
