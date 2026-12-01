import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from tqdm import tqdm

from src.models.gru_gan import GRUCritic, GRUGenerator


def compute_gradient_penalty(
    critic: GRUCritic,
    real_x: torch.Tensor,
    fake_x: torch.Tensor,
    mask: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    batch_size = real_x.size(0)
    alpha = torch.rand(batch_size, 1, 1, device=device)
    m = mask.unsqueeze(-1).to(real_x.dtype)

    interp = (alpha * real_x + (1.0 - alpha) * fake_x) * m
    interp.requires_grad_(True)

    scores = critic(interp, mask)
    grad_outputs = torch.ones_like(scores, device=device)
    grads = torch.autograd.grad(
        outputs=scores,
        inputs=interp,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    grads = grads * m
    grad_norm = grads.reshape(batch_size, -1).norm(2, dim=1)
    return ((grad_norm - 1.0) ** 2).mean()


@torch.no_grad()
def eval_critic(
    critic: GRUCritic,
    generator: GRUGenerator,
    val_loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    critic.eval()
    generator.eval()
    real_scores = []
    fake_scores = []

    for real_x, mask in val_loader:
        real_x = real_x.to(device)
        mask = mask.to(device)
        fake_x = generator(real_x.size(0), real_x.size(1), mask, device=device)

        real_scores.append(critic(real_x, mask).cpu())
        fake_scores.append(critic(fake_x, mask).cpu())

    r_mean = float(torch.cat(real_scores).mean().item())
    f_mean = float(torch.cat(fake_scores).mean().item())
    return r_mean, f_mean


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 GRU WGAN-GP on human windows.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/windows"))
    parser.add_argument("--save-dir", type=Path, default=Path("artifacts/gan_stage1"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--n-critic", type=int, default=3)
    parser.add_argument("--gp-lambda", type=float, default=10.0)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--lr-g", type=float, default=1e-4)
    parser.add_argument("--lr-c", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_x = torch.from_numpy(np.load(args.data_dir / "train_x.npy")).float()
    train_mask = torch.from_numpy(np.load(args.data_dir / "train_mask.npy")).bool()
    val_x = torch.from_numpy(np.load(args.data_dir / "val_x.npy")).float()
    val_mask = torch.from_numpy(np.load(args.data_dir / "val_mask.npy")).bool()

    num_features = train_x.size(-1)
    train_loader = DataLoader(
        TensorDataset(train_x, train_mask),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        TensorDataset(val_x, val_mask),
        batch_size=args.batch_size,
        shuffle=False,
    )

    gen = GRUGenerator(
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        num_features=num_features,
        num_layers=args.num_layers,
    ).to(device)
    critic = GRUCritic(
        num_features=num_features,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    ).to(device)

    opt_g = torch.optim.Adam(gen.parameters(), lr=args.lr_g, betas=(0.0, 0.9))
    opt_c = torch.optim.Adam(critic.parameters(), lr=args.lr_c, betas=(0.0, 0.9))

    args.save_dir.mkdir(parents=True, exist_ok=True)
    best_gap = -float("inf")

    for epoch in range(1, args.epochs + 1):
        gen.train()
        critic.train()
        c_losses, gp_losses, g_losses = [], [], []


        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:02d}/{args.epochs:02d}",
            leave=False,
        )
        
        step_in_cycle = 0
        for real_x, mask in pbar:
            real_x = real_x.to(device)
            mask = mask.to(device)
            bsz, seq_len, _ = real_x.shape

            # 1. Train Critic
            opt_c.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake_x = gen(bsz, seq_len, mask, device=device)

            real_score = critic(real_x, mask)
            fake_score = critic(fake_x, mask)
            gp = compute_gradient_penalty(critic, real_x, fake_x, mask, device)
            c_loss = (fake_score.mean() - real_score.mean()) + args.gp_lambda * gp
            c_loss.backward()
            opt_c.step()

            c_losses.append(float(c_loss.item()))
            gp_losses.append(float(gp.item()))

            step_in_cycle += 1
            # 2. Train Generator every n_critic steps
            if step_in_cycle % args.n_critic == 0:
                opt_g.zero_grad(set_to_none=True)
                gen_x = gen(bsz, seq_len, mask, device=device)
                g_loss = -critic(gen_x, mask).mean()
                g_loss.backward()
                opt_g.step()
                g_losses.append(float(g_loss.item()))

            pbar.set_postfix(
                c=f"{c_loss.item():+.2f}",
                gp=f"{gp.item():.2f}",
            )
        val_real, val_fake = eval_critic(critic, gen, val_loader, device)
        val_gap = val_real - val_fake
        g_mean = float(np.mean(g_losses)) if g_losses else 0.0

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"c_loss={np.mean(c_losses):+7.3f} gp={np.mean(gp_losses):6.3f} g_loss={g_mean:+7.3f} | "
            f"val_real={val_real:+6.2f} val_fake={val_fake:+6.2f} gap={val_gap:+6.2f}"
        )

        if val_gap > best_gap:
            best_gap = val_gap
            torch.save(
                {
                    "epoch": epoch,
                    "generator": gen.state_dict(),
                    "critic": critic.state_dict(),
                    "num_features": num_features,
                    "latent_dim": args.latent_dim,
                    "hidden_dim": args.hidden_dim,
                    "num_layers": args.num_layers,
                },
                args.save_dir / "best_stage1.pt",
            )


if __name__ == "__main__":
    main()