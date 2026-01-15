import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm


# ----------------------------
# 1) Diffusion schedule (DDPM)
# ----------------------------
def make_beta_schedule(T, beta_start=1e-4, beta_end=0.02, device="cpu"):
    betas = torch.linspace(beta_start, beta_end, T, device=device)
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bar

def extract(a, t, x_shape):
    """
    Extract coefficients at batch timesteps t and reshape for broadcasting to x.
    a: (T,) tensor
    t: (B,) tensor of timesteps
    x_shape: shape of x, e.g. (B, C, H, W)
    """
    out = a.gather(0, t)
    return out.view(-1, 1, 1, 1).expand(x_shape)

# ----------------------------
# 2) Time embedding (simple)
# ----------------------------
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        """
        t: (B,) in [0, T-1]
        returns: (B, dim)
        """
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(0, half, dtype=torch.float32, device=t.device) / (half - 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb

# ----------------------------
# 3) Tiny noise predictor model
# ----------------------------
class TinyDenoiser(nn.Module):
    def __init__(self, time_dim=64, base=64):
        super().__init__()
        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, base),
            nn.SiLU(),
            nn.Linear(base, base),
        )

        # Simple CNN
        self.conv1 = nn.Conv2d(1, base, 3, padding=1)
        self.conv2 = nn.Conv2d(base, base, 3, padding=1)
        self.conv3 = nn.Conv2d(base, base, 3, padding=1)
        self.conv4 = nn.Conv2d(base, 1, 3, padding=1)

        self.gn1 = nn.GroupNorm(8, base)
        self.gn2 = nn.GroupNorm(8, base)
        self.gn3 = nn.GroupNorm(8, base)

    def forward(self, x, t):
        """
        x: (B, 1, 28, 28) noisy image
        t: (B,) timestep
        """
        temb = self.time_mlp(self.time_emb(t))  # (B, base)
        temb = temb.view(-1, temb.shape[1], 1, 1)  # (B, base, 1, 1)

        h = self.conv1(x)
        h = self.gn1(h)
        h = F.silu(h + temb)

        h = self.conv2(h)
        h = self.gn2(h)
        h = F.silu(h + temb)

        h = self.conv3(h)
        h = self.gn3(h)
        h = F.silu(h + temb)

        out = self.conv4(h)
        return out  # predicted noise epsilon



# ----------------------------
# 4) Training: predict noise
# ----------------------------

def to_minus1_plus1(x):
    return x * 2.0 - 1.0


def train_ddpm(
    epochs=15,
    batch_size=64,
    T=200,
    lr=2e-4,
    device="cuda" if torch.cuda.is_available() else "cpu",
):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        # scale to [-1, 1]
        transforms.Lambda(to_minus1_plus1),
    ])
    ds = datasets.MNIST(root="./data", train=True, download=True, transform=tfm)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)

    model = TinyDenoiser(time_dim=64, base=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    betas, alphas, alpha_bar = make_beta_schedule(T, device=device)

    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0

        pbar = tqdm(dl, desc=f"epoch {ep}/{epochs}")

        for x0, _ in dl:
            x0 = x0.to(device)  # (B,1,28,28)
            B = x0.shape[0]
            t = torch.randint(0, T, (B,), device=device)

            noise = torch.randn_like(x0)
            ab = extract(alpha_bar, t, x0.shape)
            xt = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise

            pred = model(xt, t)
            loss = F.mse_loss(pred, noise)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            running += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{running/(pbar.n+1):.4f}")
            #pbar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{running/(i+1):.4f}")

            print(f"epoch {ep} | loss {running/len(dl):.4f}")

    return model, (betas, alphas, alpha_bar), T, device

# ----------------------------
# 5) Sampling (DDPM ancestral)
# ----------------------------
@torch.no_grad()
def sample_ddpm(model, schedule, T, device, n=16):
    betas, alphas, alpha_bar = schedule
    model.eval()

    x = torch.randn(n, 1, 28, 28, device=device)  # start noise

    for t_inv in range(T - 1, -1, -1):
        t = torch.full((n,), t_inv, device=device, dtype=torch.long)

        beta_t = betas[t_inv]
        alpha_t = alphas[t_inv]
        ab_t = alpha_bar[t_inv]

        eps = model(x, t)

        # Predict x0 from xt and eps:
        # x0 = (xt - sqrt(1 - ab) * eps) / sqrt(ab)
        x0 = (x - torch.sqrt(1 - ab_t) * eps) / torch.sqrt(ab_t)
        x0 = torch.clamp(x0, -1, 1)

        # Compute mean of p(x_{t-1} | x_t)
        # mu = 1/sqrt(alpha_t) * (x_t - (beta_t / sqrt(1 - ab_t)) * eps)
        mu = (1.0 / torch.sqrt(alpha_t)) * (x - (beta_t / torch.sqrt(1 - ab_t)) * eps)

        if t_inv > 0:
            z = torch.randn_like(x)
            # Simplified variance: sigma^2 = beta_t
            x = mu + torch.sqrt(beta_t) * z
        else:
            x = mu

    # scale back to [0,1]
    x = (x + 1.0) / 2.0
    return x

if __name__ == "__main__":
    model, schedule, T, device = train_ddpm(epochs=15, T=200, batch_size=64)
    samples = sample_ddpm(model, schedule, T, device, n=16)
    # save a grid
    from torchvision.utils import save_image
    save_image(samples, "mnist_ddpm_samples.png", nrow=4)
    print("Saved mnist_ddpm_samples.png")

