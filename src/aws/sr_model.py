"""
Super-Resolution Model pour Cascade Diffusion
Architecture conditionnée par texte et image basse résolution

Inspiré de DALL-E 2 et Imagen (Google)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


def timestep_embedding(timesteps, dim, max_period=10000):
    """Sinusoidal timestep embeddings"""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half
    ).to(timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class ResidualBlock(nn.Module):
    """Residual block avec time et text conditioning"""
    def __init__(self, in_ch, out_ch, temb_dim=None, dropout=0.0, use_scale_shift_norm=True):
        super().__init__()
        self.use_scale_shift_norm = use_scale_shift_norm
        
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.act = SiLU()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        
        if use_scale_shift_norm and temb_dim is not None:
            self.temb_proj = nn.Linear(temb_dim, out_ch * 2)
        elif temb_dim is not None:
            self.temb_proj = nn.Linear(temb_dim, out_ch)
        else:
            self.temb_proj = None
        
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        
        self.nin_shortcut = None
        if in_ch != out_ch:
            self.nin_shortcut = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x, temb=None):
        h = self.norm1(x)
        h = self.act(h)
        h = self.conv1(h)
        
        if self.temb_proj is not None and temb is not None:
            temb_out = self.temb_proj(self.act(temb))[:, :, None, None]
            
            if self.use_scale_shift_norm:
                scale, shift = temb_out.chunk(2, dim=1)
                h = self.norm2(h) * (1 + scale) + shift
                h = self.act(h)
            else:
                h = h + temb_out
                h = self.norm2(h)
                h = self.act(h)
        else:
            h = self.norm2(h)
            h = self.act(h)
        
        h = self.dropout(h)
        h = self.conv2(h)
        
        if self.nin_shortcut is not None:
            x = self.nin_shortcut(x)
        
        return x + h


class SelfAttentionBlock(nn.Module):
    """Self-attention multi-head"""
    def __init__(self, ch, num_heads=8):
        super().__init__()
        assert ch % num_heads == 0
        
        self.num_heads = num_heads
        self.head_dim = ch // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        x_norm = self.norm(x)
        
        qkv = self.qkv(x_norm)
        qkv = qkv.reshape(b, 3, self.num_heads, self.head_dim, h * w)
        qkv = qkv.permute(1, 0, 2, 4, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        
        out = torch.matmul(attn, v)
        out = out.permute(0, 1, 3, 2).reshape(b, c, h, w)
        out = self.proj(out)
        
        return x + out


# CrossAttentionBlock supprimé - SR se concentre uniquement sur upscaling


class SRUNet(nn.Module):
    """
    Super-Resolution UNet conditionné par:
    - Image basse résolution (low_res_image) 
    - Timestep (noise level)
    
    PAS de conditionnement texte - le SR se concentre uniquement sur l'upscaling
    Le texte est déjà compris par le modèle base 64x64
    
    Architecture: 64x64 → 256x256 ou 256x256 → 512x512
    """
    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        low_res_channels=3,
        model_channels=128,
        channel_mult=(1, 2, 3, 4),
        num_res_blocks=2,
        attention_resolutions=(16, 32),
        dropout=0.1,
        num_heads=8,
        use_scale_shift_norm=True,
        scale_factor=4,  # 64→256 = 4x, 256→512 = 2x
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.model_channels = model_channels
        self.num_res_blocks = num_res_blocks
        self.channel_mult = channel_mult
        self.num_heads = num_heads
        self.scale_factor = scale_factor
        
        # Time embedding
        time_dim = model_channels * 4
        self.time_mlp = nn.Sequential(
            nn.Linear(model_channels, time_dim),
            SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.time_dim = time_dim
        
        # Low-res conditioning: upsample low-res image to target resolution
        self.low_res_conv = nn.Sequential(
            nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=False),
            nn.Conv2d(low_res_channels, model_channels, 3, padding=1),
        )
        
        # Input conv (noisy high-res + upsampled low-res)
        self.conv_in = nn.Conv2d(in_channels + model_channels, model_channels, 3, padding=1)
        
        # Downsampling
        self.down = nn.ModuleList()
        ch = model_channels
        for i, mult in enumerate(channel_mult):
            out_ch = model_channels * mult
            for _ in range(num_res_blocks):
                self.down.append(
                    ResidualBlock(ch, out_ch, temb_dim=time_dim, dropout=dropout,
                                  use_scale_shift_norm=use_scale_shift_norm)
                )
                ch = out_ch
            
            # Attention at specified resolutions
            current_res = 256 // (2 ** i)  # Assuming 256x256 target
            if current_res in attention_resolutions:
                self.down.append(SelfAttentionBlock(ch, num_heads=num_heads))
            
            # Downsample
            if i != len(channel_mult) - 1:
                self.down.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
        
        # Middle
        self.mid1 = ResidualBlock(ch, ch, temb_dim=time_dim, dropout=dropout,
                                   use_scale_shift_norm=use_scale_shift_norm)
        self.mid_attn = SelfAttentionBlock(ch, num_heads=num_heads)
        self.mid2 = ResidualBlock(ch, ch, temb_dim=time_dim, dropout=dropout,
                                   use_scale_shift_norm=use_scale_shift_norm)
        
        # Upsampling
        self.up = nn.ModuleList()
        for i, mult in reversed(list(enumerate(channel_mult))):
            out_ch = model_channels * mult
            
            if i != len(channel_mult) - 1:
                self.up.append(nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1))
            
            for _ in range(num_res_blocks):
                self.up.append(
                    ResidualBlock(ch + out_ch, out_ch, temb_dim=time_dim, dropout=dropout,
                                  use_scale_shift_norm=use_scale_shift_norm)
                )
                ch = out_ch
            
            # Attention
            current_res = 256 // (2 ** i)
            if current_res in attention_resolutions:
                self.up.append(SelfAttentionBlock(ch, num_heads=num_heads))
        
        # Output
        self.norm_out = nn.GroupNorm(8, ch)
        self.act = SiLU()
        self.conv_out = nn.Conv2d(ch, out_channels, 3, padding=1)

    def forward(self, x, timesteps, low_res_image):
        """
        x: [b, 3, H, W] noisy high-res image
        timesteps: [b] noise timesteps
        low_res_image: [b, 3, H//scale, W//scale] low-res conditioning image
        """
        # Time embedding
        temb = timestep_embedding(timesteps, self.model_channels).to(x.device)
        temb = self.time_mlp(temb)
        
        # Process low-res conditioning
        low_res_cond = self.low_res_conv(low_res_image)
        
        # Concatenate noisy image with upsampled low-res
        h = torch.cat([x, low_res_cond], dim=1)
        h = self.conv_in(h)
        
        # Track skip connections
        hs = [h]
        
        # Downsampling
        for layer in self.down:
            if isinstance(layer, ResidualBlock):
                h = layer(h, temb)
                hs.append(h)
            elif isinstance(layer, SelfAttentionBlock):
                h = layer(h)
            else:  # Conv downsample
                h = layer(h)
        
        # Middle
        h = self.mid1(h, temb)
        h = self.mid_attn(h)
        h = self.mid2(h, temb)
        
        # Upsampling
        for layer in self.up:
            if isinstance(layer, nn.ConvTranspose2d):
                h = layer(h)
            elif isinstance(layer, ResidualBlock):
                skip = hs.pop()
                h = torch.cat([h, skip], dim=1)
                h = layer(h, temb)
            elif isinstance(layer, SelfAttentionBlock):
                h = layer(h)
        
        # Output
        h = self.norm_out(h)
        h = self.act(h)
        out = self.conv_out(h)
        
        return out


def count_parameters(model):
    """Compte le nombre de paramètres entraînables"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    print("="*80)
    print("TEST SR UNET ARCHITECTURE")
    print("="*80)
    
    # Test SR Model 64→256
    model_64_256 = SRUNet(
        in_channels=3,
        out_channels=3,
        low_res_channels=3,
        model_channels=128,
        channel_mult=[1, 2, 3, 4],
        num_res_blocks=2,
        attention_resolutions=[16, 32],
        dropout=0.1,
        num_heads=8,
        use_scale_shift_norm=True,
        scale_factor=4,
    )
    
    print(f"\n[SR 64→256] Paramètres: {count_parameters(model_64_256):,} ({count_parameters(model_64_256)/1e6:.1f}M)")
    
    # Test forward pass
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_64_256 = model_64_256.to(device)
    
    batch_size = 2
    x_noisy = torch.randn(batch_size, 3, 256, 256).to(device)
    timesteps = torch.randint(0, 1000, (batch_size,)).to(device)
    low_res = torch.randn(batch_size, 3, 64, 64).to(device)
    
    print(f"\n[TEST] Forward pass (sans texte)...")
    with torch.no_grad():
        output = model_64_256(x_noisy, timesteps, low_res)
    
    print(f"[TEST] Input: {x_noisy.shape}, Low-res: {low_res.shape}")
    print(f"[TEST] Output: {output.shape}")
    print(f"\n✅ SR Model fonctionne correctement!")
