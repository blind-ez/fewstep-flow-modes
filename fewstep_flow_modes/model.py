"""The velocity network and its flow matching training loop.

The network is a plain MLP that takes (x_t, t) and predicts the velocity. Training regresses
it onto X1 - X0 at X_t = t X1 + (1 - t) X0 with t uniform in [0, 1] (Lecture 06). Every
coupling uses the same network, optimizer and number of steps, so only the pairing differs.
"""

import numpy as np
import torch
from torch import nn

from .couplings import make_pairs


class VelocityMLP(nn.Module):
    """An MLP with `depth` hidden layers of `width` units and SiLU activations."""

    def __init__(self, dim, width, depth):
        super().__init__()
        self.config = {"dim": dim, "width": width, "depth": depth}
        layers = [nn.Linear(dim + 1, width), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.SiLU()]
        layers.append(nn.Linear(width, dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=1))

    def as_velocity(self):
        """Return a NumPy function v(x, t) for the solvers in sampling.py."""

        def velocity(x, t):
            with torch.no_grad():
                xt = torch.from_numpy(x).float()
                tt = torch.full((x.shape[0], 1), float(t))
                return self(xt, tt).double().numpy()

        return velocity


def train(model, coupling, train_steps, batch_size, lr, seed, ot_batch_size=None, log_every=2000):
    """Train the model in place with Adam and a cosine learning-rate decay. Returns the loss log."""
    rng = np.random.default_rng(seed)
    dim = model.config["dim"]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_steps)
    history = []
    running = 0.0
    for step in range(1, train_steps + 1):
        x0, x1 = make_pairs(coupling, batch_size, dim, rng, ot_batch_size)
        t = rng.uniform(0.0, 1.0, size=(batch_size, 1))
        xt = t * x1 + (1.0 - t) * x0
        target = torch.from_numpy(x1 - x0).float()
        prediction = model(torch.from_numpy(xt).float(), torch.from_numpy(t).float())
        loss = torch.mean((prediction - target) ** 2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        running += loss.item()
        if step % log_every == 0:
            history.append({"step": step, "loss": running / log_every})
            print(f"step {step:6d}  loss {running / log_every:.5f}", flush=True)
            running = 0.0
    return history
