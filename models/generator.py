
import torch
import torch.nn as nn


# ════════════════════════════════════════════════════════════════
#  Building Blocks
# ════════════════════════════════════════════════════════════════

class GatedConv(nn.Module):
    """
    Gated Convolution from DeepFill-v2.
    output = tanh(conv(x)) × sigmoid(conv(x))
               ↑ feature        ↑ gate

    IMPORTANT: always pass padding=1 for dilated convs.
    GatedConv computes effective_padding = padding × dilation internally.
    So padding=1, dilation=2  →  effective_padding = 2  ✅
    """
    def __init__(self, in_ch, out_ch, kernel=3, stride=1,
                 padding=1, dilation=1, activation=True):
        super().__init__()
        self.activation = activation
        self.conv = nn.Conv2d(
            in_ch, out_ch * 2, kernel, stride,
            padding=padding * dilation,
            dilation=dilation, bias=True
        )
        self.norm = nn.InstanceNorm2d(out_ch, affine=True)

    def forward(self, x):
        feat, gate = self.conv(x).chunk(2, dim=1)
        if self.activation:
            return self.norm(torch.tanh(feat) * torch.sigmoid(gate))
        return feat


class ResBlock(nn.Module):
    """Residual block: two GatedConvs + skip connection"""
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(
            GatedConv(ch, ch),
            GatedConv(ch, ch),
        )
    def forward(self, x):
        return x + self.block(x)


class UpsampleBlock(nn.Module):
    """Upsample × 2 → GatedConv (avoids checkerboard artifacts)"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = GatedConv(in_ch, out_ch)
    def forward(self, x):
        return self.conv(self.up(x))


# ════════════════════════════════════════════════════════════════
#  Stage 1 — Coarse Generator G0
# ════════════════════════════════════════════════════════════════

class CoarseGenerator(nn.Module):
    """
    Produces a rough but structurally correct output.

    Input  : x_sta(3) + mask(1) + sketch(1) = 5 channels
    Style  : vsty_tiled injected at bottleneck
    Output : y0  (3, H, W)
    """
    def __init__(self, style_dim=256, base_ch=64):
        super().__init__()

        # Encoder
        self.enc1 = GatedConv(5,         base_ch,   stride=1)  # 256→256
        self.enc2 = GatedConv(base_ch,   base_ch*2, stride=2)  # 256→128
        self.enc3 = GatedConv(base_ch*2, base_ch*4, stride=2)  # 128→ 64
        self.enc4 = GatedConv(base_ch*4, base_ch*8, stride=2)  #  64→ 32

        # Bottleneck — style tiled to (B,256,32,32) concatenated here
        self.bottleneck = nn.Sequential(
            GatedConv(base_ch*8 + style_dim, base_ch*8),
            ResBlock(base_ch*8),
            ResBlock(base_ch*8),
        )

        # Decoder
        self.dec3     = UpsampleBlock(base_ch*8, base_ch*4)   #  32→ 64
        self.dec2     = UpsampleBlock(base_ch*4, base_ch*2)   #  64→128
        self.dec1     = UpsampleBlock(base_ch*2, base_ch)     # 128→256

        self.out_conv = nn.Sequential(
            GatedConv(base_ch, base_ch),
            nn.Conv2d(base_ch, 3, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, x_sta, mask, sketch, vsty_tiled):
        x  = torch.cat([x_sta, mask, sketch], dim=1)  # (B,5,256,256)
        e1 = self.enc1(x)                              # (B, 64,256,256)
        e2 = self.enc2(e1)                             # (B,128,128,128)
        e3 = self.enc3(e2)                             # (B,256, 64, 64)
        e4 = self.enc4(e3)                             # (B,512, 32, 32)
        b  = self.bottleneck(
               torch.cat([e4, vsty_tiled], dim=1))     # (B,512, 32, 32)
        d3 = self.dec3(b)                              # (B,256, 64, 64)
        d2 = self.dec2(d3)                             # (B,128,128,128)
        d1 = self.dec1(d2)                             # (B, 64,256,256)
        return self.out_conv(d1)                       # (B,  3,256,256)


# ════════════════════════════════════════════════════════════════
#  Stage 2 — Refinement Generator G1
# ════════════════════════════════════════════════════════════════

class RefinementGenerator(nn.Module):
    """
    Refines the coarse output using dilated convolutions.
    Dilation rates 1,2,4,8 capture context at different scales.

    padding=1 for ALL dilated convs — GatedConv handles ×dilation.
    """
    def __init__(self, base_ch=64):
        super().__init__()

        self.enc1 = GatedConv(3,         base_ch,   stride=1)
        self.enc2 = GatedConv(base_ch,   base_ch*2, stride=2)
        self.enc3 = GatedConv(base_ch*2, base_ch*4, stride=2)

        # Dilated bottleneck — padding=1 always, GatedConv ×dilation
        self.dil1 = GatedConv(base_ch*4, base_ch*4, dilation=1, padding=1)
        self.dil2 = GatedConv(base_ch*4, base_ch*4, dilation=2, padding=1)
        self.dil3 = GatedConv(base_ch*4, base_ch*4, dilation=4, padding=1)
        self.dil4 = GatedConv(base_ch*4, base_ch*4, dilation=8, padding=1)

        self.dec2     = UpsampleBlock(base_ch*4, base_ch*2)
        self.dec1     = UpsampleBlock(base_ch*2, base_ch)

        self.out_conv = nn.Sequential(
            GatedConv(base_ch, base_ch),
            nn.Conv2d(base_ch, 3, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, y0):
        e1 = self.enc1(y0)              # (B, 64,256,256)
        e2 = self.enc2(e1)              # (B,128,128,128)
        e3 = self.enc3(e2)              # (B,256, 64, 64)
        d  = self.dil4(self.dil3(
               self.dil2(self.dil1(e3))))  # (B,256, 64, 64)
        d2 = self.dec2(d)               # (B,128,128,128)
        d1 = self.dec1(d2)              # (B, 64,256,256)
        return self.out_conv(d1)        # (B,  3,256,256)


# ════════════════════════════════════════════════════════════════
#  Full Generator (G0 + G1 + blending)
# ════════════════════════════════════════════════════════════════

class Generator(nn.Module):
    """
    Two-stage generator with final compositing blend.
    y = y1 × mask + x × (1 − mask)
    Inside mask  → generated content
    Outside mask → original pixels kept perfectly
    """
    def __init__(self, style_dim=256, base_ch=64):
        super().__init__()
        self.G0        = CoarseGenerator(style_dim, base_ch)
        self.G1        = RefinementGenerator(base_ch)
        self.style_dim = style_dim

    def forward(self, x, x_sta, mask, sketch, vsty, style_encoder):
        """
        Args:
            x             : (B,3,H,W)  original image
            x_sta         : (B,3,H,W)  static region
            mask          : (B,1,H,W)  edit mask
            sketch        : (B,1,H,W)  partial sketch
            vsty          : (B,256)    style vector
            style_encoder : StyleEncoder (for tile_style_vector)

        Returns:
            y0 : coarse output
            y1 : refined output
            y  : final blended output
        """
        H, W       = x.shape[2], x.shape[3]
        vsty_tiled = style_encoder.tile_style_vector(vsty, H//8, W//8)

        y0 = self.G0(x_sta, mask, sketch, vsty_tiled)
        y1 = self.G1(y0)
        y  = y1 * mask + x * (1.0 - mask)

        return y0, y1, y
