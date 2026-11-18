"""SSL objectives. Each returns (loss, parts to log). SimCLR and VICReg take the projections of two views,
[B, D] each; LeJEPA takes any number of views at once, [B, V, D]."""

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


def sigreg(z, directions=256, knots=17, t_max=3.0):
    """Sketched isotropic Gaussian regularisation (Balestriero & LeCun, 2025), as in the authors' minimal example.

    z is [V, N, D]. Each view's N projections are projected onto random unit directions, and along each direction
    their empirical characteristic function is compared with that of a standard Gaussian (the Epps-Pulley test,
    integrated over t in [0, t_max] by the trapezoid rule and doubled, since the integrand is even).
    """
    t = torch.linspace(0, t_max, knots, device=z.device)
    gaussian_cf = torch.exp(-t.square() / 2)
    weights = torch.full((knots,), 2 * t_max / (knots - 1), device=z.device)
    weights[[0, -1]] /= 2
    a = torch.randn(z.shape[-1], directions, device=z.device)
    x_t = (z @ (a / a.norm(dim=0))).unsqueeze(-1) * t  # [V, N, directions, knots]
    err = (x_t.cos().mean(-3) - gaussian_cf).square() + x_t.sin().mean(-3).square()
    return ((err @ (weights * gaussian_cf)) * z.shape[-2]).mean()


def lejepa(z, n_global, lam=0.02):
    """LeJEPA: every view predicts the mean projection of the image's full-size views, plus SIGReg on each view.

    z is [B, V, D] with the n_global full-size views first. No stop-gradient, teacher or predictor.
    """
    inv = (z - z[:, :n_global].mean(1, keepdim=True)).square().mean()
    reg = sigreg(z.transpose(0, 1))
    return (1 - lam) * inv + lam * reg, {"inv": inv.item(), "sigreg": reg.item()}
