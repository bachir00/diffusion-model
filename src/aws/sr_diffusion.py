"""
Diffusion wrapper pour Super-Resolution Model
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
# from schedules import get_beta_schedule

def get_beta_schedule(schedule_name, timesteps, beta_start=0.0001, beta_end=0.02):
    if schedule_name == "linear":
        return linear_beta_schedule(timesteps, beta_start, beta_end)
    elif schedule_name == "cosine":
        return cosine_beta_schedule(timesteps)
    elif schedule_name == "quadratic":
        return quadratic_beta_schedule(timesteps, beta_start, beta_end)
    else:
        raise ValueError(f"Schedule inconnu: {schedule_name}")


def linear_beta_schedule(timesteps, beta_start=0.0001, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def quadratic_beta_schedule(timesteps, beta_start=0.0001, beta_end=0.02):
    return torch.linspace(beta_start ** 0.5, beta_end ** 0.5, timesteps) ** 2


class SRDDPM(nn.Module):
    """
    DDPM pour Super-Resolution
    Conditionné par:
    - Low-res image
    - Text context
    """
    
    def __init__(
        self,
        model,
        timesteps=1000,
        beta_schedule="linear",
        beta_start=1e-4,
        beta_end=2e-2,
        device='cpu'
    ):
        super().__init__()
        self.model = model
        self.device = device
        self.timesteps = timesteps
        
        # Beta schedule
        betas = get_beta_schedule(beta_schedule, timesteps, beta_start, beta_end).to(device)
        self.register_buffer('betas', betas)
        
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        
        # Precompute useful terms
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1 - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod - 1))
        
        # Posterior variance
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)
    
    def q_sample(self, x_start, t, noise=None):
        """Add noise to high-res image"""
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        return sqrt_alpha * x_start + sqrt_one_minus * noise
    
    def p_mean_variance(self, x_t, t, low_res_image):
        """Predict mean and variance for denoising step"""
        pred_noise = self.model(x_t, t, low_res_image)
        
        # Predict x0
        sqrt_recip = self.sqrt_recip_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_recipm1 = self.sqrt_recipm1_alphas_cumprod[t].view(-1, 1, 1, 1)
        x0_pred = sqrt_recip * x_t - sqrt_recipm1 * pred_noise
        x0_pred = torch.clamp(x0_pred, -1.0, 1.0)
        
        # Posterior mean
        betas_t = self.betas[t].view(-1, 1, 1, 1)
        alphas_cumprod_t = self.alphas_cumprod[t].view(-1, 1, 1, 1)
        alphas_cumprod_prev_t = self.alphas_cumprod_prev[t].view(-1, 1, 1, 1)
        
        coef1 = betas_t * torch.sqrt(alphas_cumprod_prev_t) / (1.0 - alphas_cumprod_t)
        coef2 = (1.0 - alphas_cumprod_prev_t) * torch.sqrt(1.0 - betas_t) / (1.0 - alphas_cumprod_t)
        model_mean = coef1 * x0_pred + coef2 * x_t
        
        posterior_variance = self.posterior_variance[t].view(-1, 1, 1, 1)
        
        return model_mean, posterior_variance, x0_pred
    
    def forward(self, x_start, low_res_image):
        """
        Training loss
        x_start: high-res target image
        low_res_image: low-res conditioning
        """
        b = x_start.shape[0]
        t = torch.randint(0, self.timesteps, (b,), device=x_start.device).long()
        noise = torch.randn_like(x_start)
        
        x_noisy = self.q_sample(x_start, t, noise=noise)
        pred_noise = self.model(x_noisy, t, low_res_image)
        
        return F.mse_loss(pred_noise, noise)
    
    @torch.no_grad()
    def sample(
        self,
        low_res_image,
        num_inference_steps=None,
        device=None
    ):
        """
        Generate high-res image from low-res
        low_res_image: [b, 3, low_res, low_res]
        """
        device = device or self.device
        b, _, h, w = low_res_image.shape
        
        # Determine target size from model
        scale_factor = self.model.scale_factor
        target_h, target_w = h * scale_factor, w * scale_factor
        
        # Start from noise
        x = torch.randn(b, 3, target_h, target_w, device=device)
        
        # Use fewer steps for faster inference if specified
        if num_inference_steps is None:
            num_inference_steps = self.timesteps
        
        step_size = self.timesteps // num_inference_steps
        
        for t_int in reversed(range(0, self.timesteps, step_size)):
            t = torch.full((b,), t_int, device=device, dtype=torch.long)
            model_mean, model_var, _ = self.p_mean_variance(x, t, low_res_image)
            
            if t_int > 0:
                noise = torch.randn_like(x)
                x = model_mean + torch.sqrt(model_var) * noise
            else:
                x = model_mean
        
        return x
 