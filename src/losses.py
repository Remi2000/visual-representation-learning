"""SSL objectives. Each takes the projections of two views, [B, D] each, and returns (loss, parts to log)."""

import torch
import torch.nn.functional as F


def nt_xent(z1, z2, temperature=0.2):
    """SimCLR loss. Row i of the 2B views has one positive, row (i + B) mod 2B, and 2B - 2 negatives."""
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.T / temperature
    sim.fill_diagonal_(float("-inf"))
    n = len(z1)
    target = torch.arange(2 * n, device=z.device).roll(n)
    return F.cross_entropy(sim, target), {}


def vicreg(z1, z2, inv_w=25.0, var_w=25.0, cov_w=1.0):
    """VICReg (Bardes et al., 2022): invariance + variance hinge at std 1 + off-diagonal covariance penalty."""

    def var_cov(z):
        z = z - z.mean(0)
        std = torch.sqrt(z.var(0) + 1e-4)
        cov = z.T @ z / (len(z) - 1)
        off_diagonal = cov - torch.diag(torch.diag(cov))
        return F.relu(1 - std).mean(), off_diagonal.pow(2).sum() / z.shape[1]

    inv = F.mse_loss(z1, z2)
    (v1, c1), (v2, c2) = var_cov(z1), var_cov(z2)
    var, cov = (v1 + v2) / 2, c1 + c2
    return inv_w * inv + var_w * var + cov_w * cov, {"inv": inv.item(), "var": var.item(), "cov": cov.item()}
