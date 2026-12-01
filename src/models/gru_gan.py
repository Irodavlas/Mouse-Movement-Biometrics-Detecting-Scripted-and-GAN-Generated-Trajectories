import torch
import torch.nn as nn


class GRUGenerator(nn.Module):
    def __init__(
        self,
        latent_dim: int = 32,
        hidden_dim: int = 128,
        num_features: int = 11,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_features = num_features

        self.latent_to_h0 = nn.Linear(latent_dim, num_layers * hidden_dim)
        # Feed step noise + projected latent context at each step
        self.step_noise_dim = latent_dim
        eff_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=self.step_noise_dim + latent_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=eff_dropout,
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_features),
        )

    def forward(
        self,
        batch_size: int,
        seq_len: int,
        mask: torch.Tensor,
        z: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        dev = device if device is not None else mask.device
        if z is None:
            z = torch.randn(batch_size, self.latent_dim, device=dev)

        step_eps = torch.randn(batch_size, seq_len, self.step_noise_dim, device=dev)
        z_seq = z.unsqueeze(1).expand(batch_size, seq_len, self.latent_dim)
        gru_in = torch.cat([step_eps, z_seq], dim=-1)

        h0 = torch.tanh(self.latent_to_h0(z))
        h0 = h0.view(batch_size, self.gru.num_layers, self.hidden_dim).transpose(0, 1).contiguous()

        h_out, _ = self.gru(gru_in, h0)
        x_hat = self.out_proj(h_out)
        return x_hat * mask.unsqueeze(-1).to(x_hat.dtype)


class GRUCritic(nn.Module):
    def __init__(
        self,
        num_features: int = 11,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        eff_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=eff_dropout,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F), mask: (B, T) bool
        masked_x = x * mask.unsqueeze(-1).to(x.dtype)
        h_seq, _ = self.gru(self.in_proj(masked_x))

        lengths = mask.sum(dim=1).clamp(min=1) - 1  # (B,)
        batch_idx = torch.arange(x.size(0), device=x.device)
        last_h = h_seq[batch_idx, lengths]  # (B, H)
        return self.head(last_h).squeeze(-1)  # (B,)