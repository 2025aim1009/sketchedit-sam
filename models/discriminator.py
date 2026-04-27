
import torch
import torch.nn as nn


class SpectralConv(nn.Module):
    """Conv2d with Spectral Normalization.
    Spectral norm stabilises GAN training by constraining
    the Lipschitz constant of the discriminator.
    Without it, discriminator gradients can explode."""
    def __init__(self, in_ch, out_ch, kernel=4, stride=2, padding=1):
        super().__init__()
        self.conv = nn.utils.spectral_norm(
            nn.Conv2d(in_ch, out_ch, kernel, stride, padding, bias=False)
        )
        self.norm = nn.InstanceNorm2d(out_ch, affine=True)
        self.act  = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class Discriminator(nn.Module):
    """
    PatchGAN Discriminator with Spectral Normalization.

    PatchGAN classifies NxN patches as real/fake instead
    of the whole image. This forces the generator to be
    locally realistic everywhere — not just globally.

    Input  : real or generated image  (B, 3, 256, 256)
    Output : patch grid of scores     (B, 1,  16,  16)
             each value = probability that patch is real

    Architecture:
        256×256 → 128×128 → 64×64 → 32×32 → 16×16 → score map
    """
    def __init__(self, in_ch=3):
        super().__init__()

        self.model = nn.Sequential(
            # No norm on first layer (standard practice)
            nn.utils.spectral_norm(
                nn.Conv2d(in_ch, 64, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),     # 256→128

            SpectralConv(64,  128),               # 128→ 64
            SpectralConv(128, 256),               #  64→ 32
            SpectralConv(256, 512),               #  32→ 16

            # Output: one score per patch
            nn.utils.spectral_norm(
                nn.Conv2d(512, 1, 4, 1, 1, bias=False)),  # 16→15 ~16
        )

    def forward(self, x):
        return self.model(x)   # (B,1,~16,~16)
        
