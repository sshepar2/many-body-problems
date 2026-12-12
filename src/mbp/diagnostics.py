import torch
from .utils import print_section

def autocorr(
    energies: torch.Tensor, # (nsamples, nwalkers)
    kmax: int = None,
    threshold: float = 1e-2
) -> tuple[torch.float, int]:
    """
    Calculates the integrated autocorrelation time, 2τ, up to
    some cutoff offset value, kmax, averaged over walkers.

    τ = 0.5 + Σ ρ(k);  ρ(k) = C(k) / C(0)

        ρ(k): normalized autocorrelation function at lag k.
        C(k): autocovariance at lag k.
        C(0): autocovariance at lag k=0, i.e. the variance.

    Args:
       energies: Raw ordered correlated local energy samples for each walker
       kmax: Cutoff value for the sum over offset values
       threshold: Values below which ρ(k) are considered negligible in the
           sum. Printed output will include a note for each term which falls
           below this value.
    """

    nsamples, nwalkers = energies.shape

    print_section("Diagnostic", f"Autocorrelation time (Walkers: {nwalkers})")

    # quality check nsample
    if nsamples < 20:
        print(f"    Warning: A sample size of {nsamples} is small, the ")
        print("    analysis may be noisy or unreliable. It is recommended")
        print("    to use roughly 10x the expected block size.")

    if kmax:
        # error check kmax (if provided manually)
        if not 1 <= kmax < nsamples:
            raise ValueError(
                f"    kmax ({kmax}) must satisfy 1 <= kmax < nsamples."
            )
        # quality check kmax (if provided manually)
        if kmax < 5 or kmax > min(nsamples // 2, 1000):
            print(f"    Warning: You have provided a kmax value of {kmax}")
            print("    which seems unreasonable. It is recommended to leave")
            print("    kmax as None and let it be handled automatically.")
    else:
        # set kmax if not provided
        kmax = min(nsamples // 2, 1000)

    print(f"    Max k:          {kmax} (should stop sooner)")
    print(f"    ρ(k) threshold: {threshold:.2e} (ρ_min)")
    print(f"    Averaging over: {nwalkers} walkers\n")

    print("    ┌" + "─"*12 + "┬" + "─"*8 + "┬" + "─"*8 + "┬" + "─"*9 + "┐")
    print(f"    │ Offset (k) │  ρ(k)  │ <ρ_min │    2τ   │")
    print("    ├" + "─"*12 + "┼" + "─"*8 + "┼" + "─"*8 + "┼" + "─"*9 + "┤")
    print(f"    │          0 │  0.500 │      N │   1.000 │")

    # subtract global ave to prevent neg. corr. tail
    energies -= torch.mean(energies)  # (nsamples, batch)

    # ensure tau is on same device as energies
    tau = energies.new_tensor(0.5)

    for k in range(1, kmax + 1):
        rho_k = _autocorr_k(energies, k)  # (nwalkers,)
        rho_k = torch.mean(rho_k)         # (1,)
        tau += rho_k
        below = "N"
        if abs(rho_k) < threshold:
            below = "Y"

        print(
            f"    │ {k:10d} │ {rho_k:6.3f} │      {below} │ {2*tau:7.3f} │"
        )
        if k >= 5 * tau and k >= 5 and below == "Y":
            break

    print("    └" + "─"*12 + "┴" + "─"*8 + "┴" + "─"*8 + "┴" + "─"*9 + "┘")

    if not k < kmax:
        print(
            "\n    ┌Warning: Max lag (kmax) reached. May be unreliable."
        )
        print(
            "    │    Try decreasing met_step and increasing total samples."
        )

    return tau, k

def _autocorr_k(
    energies: torch.Tensor, # (nsamples, nwalkers)
    k: int
) -> torch.Tensor: # (nwalkers,)
    """Calculates the normalized autocorrelation function at offest k, ρ(k),
    for each walker. This utility function assumes the raw samples are
    already centered about the mean.

    Args:
        energies: Raw sampled local energies minus the global mean
        k: Offset of correlated local energy samples

    Returns:
        rho_k: normalized autocorrelation function at lag k
    """

    auto_cov_k = torch.mean(energies[k:, :] * energies[:-k, :], dim=0)
    var = torch.var(energies, dim=0, unbiased=False) # /N (biased)
    rho_k = auto_cov_k / var
    return rho_k

def blocked_rho1(
    energies: torch.Tensor, # (nsamples, nwalkers)
    block_size: int
) -> torch.Tensor: #(1,)
    """Calculates ρ_B(k) at k=1 between block averages of size block_size,
    for each walker.

    ρ_B(1) = cov(X_i,X_{i+1}) / var(X_i)

    Args:
        energies: Raw sampled local energies
        block_size: Number of adjacent energies to average

    Returns:
        rho_1: The lag-1 autocorrelation between block averages
    """

    nsamples, nwalkers = energies.shape
    nblocks = nsamples // block_size

    if nblocks < 3:
        raise ValueError("Need at least 3 blocks to calculate ρ_B(1).")

    # drop extra samples (if nsamples | block_size is not true)
    # does not copy data
    blocked = energies[:nblocks * block_size].reshape(
        nblocks, block_size, nwalkers
    ).mean(dim=1)

    # center on mean for _autocorr_k
    blocked.sub_(blocked.mean(dim=0, keepdim=True))

    return torch.mean(_autocorr_k(blocked, 1))


class DensityAccumulator:
    """Manages histogram of sampled positions along z-axis"""
    def __init__(self, zmin=-3.0, zmax=3.0, nbins=200):
        assert nbins % 2 == 0, (
            "Use an even number of bins for mirror symmetry."
        )

        self.zmin = zmin
        self.zmax = zmax
        self.nbins = nbins

        self.hist = None
        self.edges = None

        self.nsamples = 0

        # metrics
        self.left = None
        self.right = None

        self.sum_x = None
        self.sum_x2 = None
        self.sum_x3 = None

    def accumulate(self, positions):
        """
        positions: torch.Tensor(batch, nelec, 3)
        """

        device = positions.device

        if self.hist is None:
            self.hist = torch.zeros(self.nbins, device=device)
            self.edges = torch.linspace(
                self.zmin, self.zmax, self.nbins+1, device=device
            )

            self.left = torch.tensor(0.0, device=device)
            self.right = torch.tensor(0.0, device=device)
            self.sum_z = torch.tensor(0.0, device=device)
            self.sum_z2 = torch.tensor(0.0, device=device)
            self.sum_z3 = torch.tensor(0.0, device=device)

        z_coords = positions[:, :, 2].reshape(-1)

        hist = torch.histc(
            z_coords,
            bins=self.nbins,
            min=self.zmin,
            max=self.zmax
        )

        self.hist += hist
        self.nsamples += z_coords.numel()

        # metrics
        self.left += (z_coords < 0.0).sum()
        self.right += (z_coords > 0.0).sum()
        self.sum_z += z_coords.sum()
        self.sum_z2 += (z_coords**2).sum()
        self.sum_z3 += (z_coords**3).sum()

    def normalize(self):

        eps = 1e-12
        mean_z = self.sum_z / self.nsamples
        mean_z2 = self.sum_z2 / self.nsamples
        mean_z3 = self.sum_z3 / self.nsamples
        var_z = mean_z2 - mean_z**2
        std_z = torch.sqrt(var_z.clamp_min(eps))
        third_central = mean_z3 - 3.0 * mean_z * mean_z2 + 2.0 * mean_z**3
        skew_z = third_central / (std_z**3 + eps)
        imbalance = (
            self.right - self.left) / (self.left + self.right
        ).clamp_min(1.0)

        print(
            f"Mean z: {mean_z.item():.2f} StDev z: {std_z.item():.3} "
            f"Skew z: {skew_z.item():.3f} Imbalance: {imbalance.item():.2f} "
            f"Counts: {self.nsamples:,d}"
        )

        dz = (self.zmax - self.zmin) / self.nbins

        if self.nsamples == 0:
            return self.hist

        rho = self.hist / (self.nsamples * dz)
        return rho

    def reset(self):
        if self.hist is not None:
            self.hist.zero_()
            self.left.zero_()
            self.right.zero_()
            self.sum_z.zero_()
            self.sum_z2.zero_()
            self.sum_z3.zero_()
        self.nsamples = 0

