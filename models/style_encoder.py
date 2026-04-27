
import torch
import torch.nn as nn


# ════════════════════════════════════════════════════════════════
#  Building Block
# ════════════════════════════════════════════════════════════════

class ConvBlock(nn.Module):
    """Conv → InstanceNorm → LeakyReLU"""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.2, inplace=True)
        )
    def forward(self, x):
        return self.block(x)


# ════════════════════════════════════════════════════════════════
#  Style Encoder
# ════════════════════════════════════════════════════════════════

class StyleEncoder(nn.Module):
    """
    Encodes the STYLE (color + texture) of the edit region
    into a 256-dim vector — ignoring structure completely.

    Key design choice: Global Max Pooling after the CNN.
    This throws away all spatial/positional information,
    making the vector structure-agnostic. The model cannot
    cheat by memorising where things are — it must learn
    true style features like color and texture.

    Input : x_sty (3,H,W) + mask (1,H,W)  →  concat → (4,H,W)
    Output: vsty  (256,)  style vector
    """

    def __init__(self, style_dim=256):
        super().__init__()
        self.style_dim = style_dim

        # Input: 3 (image region) + 1 (mask) = 4 channels
        self.encoder = nn.Sequential(
            ConvBlock(4,   32,  stride=2),   # 256 → 128
            ConvBlock(32,  64,  stride=2),   # 128 →  64
            ConvBlock(64,  128, stride=2),   #  64 →  32
            ConvBlock(128, 256, stride=2),   #  32 →  16
        )

        # Global Max Pool: collapses (256,16,16) → (256,1,1)
        # This is what makes the encoder structure-agnostic
        self.global_max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Flatten(),                    # (256,1,1) → (256,)
            nn.Linear(256, style_dim),
            nn.Tanh()                        # bound output to [-1,1]
        )

    def forward(self, x_sty, mask):
        """
        Args:
            x_sty : (B,3,H,W)  style region (image × mask), range [-1,1]
            mask  : (B,1,H,W)  binary mask, range [0,1]

        Returns:
            vsty  : (B,256)  style vector
        """
        x    = torch.cat([x_sty, mask], dim=1)   # (B,4,H,W)
        feat = self.encoder(x)                    # (B,256,16,16)
        pool = self.global_max_pool(feat)         # (B,256,1,1)
        vsty = self.fc(pool)                      # (B,256)
        return vsty

    def tile_style_vector(self, vsty, h, w):
        """
        Tile style vector into spatial feature map for the generator.
        (B,256) → (B,256,h,w)
        """
        return vsty.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
