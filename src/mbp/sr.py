import torch

from tqdm import tqdm

from collections.abc import Callable

from .wavefunction import WaveFunction


def sr_update(
    wf: WaveFunction,
    atoms: torch.Tensor, # (natoms, ndim)
    positions: torch.Tensor, # (nsteps, nwalkers, nelec, ndim)
    energies: torch.Tensor,  # (nsteps, nwalkers)
    parameters: list[torch.nn.Parameter],
    lr: float = 1e-2,
    diag_shift: float = 1e-3,
    n_sr: int | None = None,
    batch_sr: int = 1,
    method: str = 'sr',
    solver: str = 'cg',
) -> dict:
    """
    Perform a stochastic reconfiguration parameter update.

    Args:
        wf: WaveFunction object
        atoms: atomic positions
        positions: sampled electron positions
        energies: samples energies
        parameters: trainable parameters selected for SR
        lr: SR learning rate
        diag_shift: daigonal regularization of the SR matrix
        n_sr: max number of configurations used for SR
        batch_sr: batch size for constructing O matrix
        method: SR method, currently 'sr' or 'minsr'
        solver: solver method, currently 'cg', 'pcg', or 'cholesky'

    Returns:
        Dictionary of SR diagnostics
    """

    if not parameters:
        raise ValueError("No parameters selected for SR update.")

    if diag_shift <= 0:
        raise ValueError("diag_shift must be positive.")

    if method not in ("sr", "minsr"):
        raise ValueError(f"Unsupported SR method: {method}")

    if solver not in ("cg", "pcg", "cholesky"):
        raise ValueError(f"Unsupported SR solver: {solver}")

    positions_flat = positions.reshape(-1, *positions.shape[-2:])
    energies_flat = energies.reshape(-1)

    nsamples = positions_flat.shape[0]  # (epoch_steps * nwalkers)
    if energies_flat.numel() != nsamples:
        raise ValueError("Position and energy sample counts do not match.")

    # Use a small random subset for SR.
    if n_sr is not None:
        if not 1 <= n_sr <= nsamples:
            raise ValueError(f"n_sr must be between 1 and {nsamples}.")

        if n_sr < nsamples:
            idx = torch.randperm(
                nsamples, device=positions_flat.device
            )[:n_sr]

            positions_flat = positions_flat[idx]
            energies_flat  = energies_flat[idx]

    sr_energies = energies_flat.detach()

    # constructing per-configuration log-wavefunction derivatives
    O_rows = []

    prog = tqdm(
        positions_flat.split(batch_sr),
        desc="    ┌Optimizing (SR)",
        unit=" Configs",
        ncols=62,
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} {rate_fmt}"
    )

    for pos_batch in prog:
        _, logpsi = wf(pos_batch, atoms)
        logpsi = logpsi.reshape(-1)
        b = logpsi.numel()

        # dlogpsi/dparameter for <psi_i|psi_j> for different R
        grads = torch.autograd.grad(
            logpsi,
            parameters,
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
            grad_outputs=torch.eye(
                b, device=logpsi.device, dtype=logpsi.dtype
            ),
            is_grads_batched=True,
        )

        O_rows.append(torch.cat([
            grad.reshape(b, -1) if grad is not None
            else p.new_zeros(b, p.numel())
            for grad, p in zip(grads, parameters)
        ], dim=1))


    # first row: psi_1(R1), psi_2(R1),...
    O = torch.cat(O_rows, dim=0).detach().double()  # (n_sr, nparameters)
    # first row: psi_1(R1)-<psi_1>, psi_2(R1)-<psi_2>,...
    O.sub_(O.mean(dim=0, keepdim=True))

    # O construction complete
    prog.close()  # timer reliable for CPU, add sync call for GPU

    sr_energies = sr_energies.double()  # (n_sr,)
    E = sr_energies - sr_energies.mean()

    n, nparameters = O.shape

    # used as preconditioner as well, calculating anyway for diagnostic
    diag_S = O.square().sum(dim=0) / n
    # diagnostic only
    trace_S = diag_S.sum().item()

    # negative vmc gradient, kept for diagnostic O(Ns x Np)
    g = -2.0 * (O.T @ E) / n  # (nparameters,)

    # g(j,):
    #    2/n * [ (psi_j(R1)-<psi_j>)*E(R1) + (psi_j(R2)-<psi_j>)*E(R2) + ... ]
    #  = 2/n * sum_i (psi_j(R_i)-<psi_j>)*E(R_i)
    #  = 2 * < E(R)*psi_j(R) - E(R)*<psi_j> >_R

    print(f"    ├ O Construction Time: {prog.format_dict['elapsed']:.3f} s")
    print(f"    │ Method,Solver:      {method} {solver}")

    if method == "sr":
        b = g
        shift = diag_shift
        A_left, A_right = O.T, O
        scale = n
        M_inv = 1.0 / (diag_S + shift) if solver == 'pcg' else None
    elif method == "minsr":
        b = -2.0 * E
        shift = n * diag_shift
        A_left, A_right = O, O.T
        scale = 1
        M_inv = 1.0 / (O.square().sum(dim=1) + shift) if solver == 'pcg' else None

    if solver in ("cg", "pcg"):
        def matvec(v):
            return A_left @ (A_right @ v) / scale + shift * v
        x = solve_pcg(matvec, b, M_inv=M_inv)
    elif solver == 'cholesky':
        A = A_left @ A_right / scale
        A.diagonal().add_(shift)
        x = solve_cholesky(A, b)

    dp = O.T @ x if method == "minsr" else x

    # apply parameter update
    with torch.no_grad():
        idx = 0
        for p in parameters:
            np = p.numel()
            step = dp[idx:idx+np].reshape_as(p).to(p.dtype)
            p.add_(step, alpha=lr)
            idx += np

    dE = (-lr * torch.dot(g, dp)).item()

    print(f"    │ SR Samples:      {n:,d}")
    print(f"    │ SR Parameters:   {nparameters:,d}")
    print(f"    │ Gradient Norm:  {g.norm().item():10.3e}")
    print(f"    │ Parameter Norm: {dp.norm().item():10.3e}")
    print(f"    │ Cov. Mat Trace: {trace_S:10.3e}")
    print(f"    └ Predicted dE:   {dE:10.3e}")

    return {
        "nsamples": n,
        "nparameters": nparameters,
        "g_norm": g.norm().item(),
        "dp_norm": dp.norm().item(),
        "trace_S": trace_S,
        "predicted_dE": dE,
    }


@torch.no_grad()
def solve_pcg(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    M_inv: torch.Tensor | None = None,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> torch.Tensor:
    """
    Solve Ax = b using conjugate gradients with optional preconditioner.

    Note: default tol and max_iter may not be optimal. SR shows stable
        optimization even when only converging to 1e-2 or even 1e-1,
        without preconditioning. Preconditioning should in principle
        improve gradients, but may not be worth the overhead.

    Args:
        matvec: a function computing A @ v for a given vector v.
        b: right-hand side vector
        M_inv: preconditioner
        tol: relative residual tolerance (internal for now)
        max_iter: maximum CG iterations (internal for now)

    Returns:
        Approximate solution, x.
    """
    x = torch.zeros_like(b)
    r = b.clone()

    z = r if M_inv is None else M_inv * r

    p = z.clone()

    rz = torch.dot(r, z)
    r0 = r.norm()

    if r0 == 0:
        return x

    converged = False

    prog = tqdm(
        range(1, max_iter + 1),
        desc="        ┌CG-ing",
        unit=" CG Iters",
        ncols=62,
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} {rate_fmt}"
    )

    for iteration in prog:
        Ap = matvec(p)
        alpha = rz / torch.dot(p, Ap)

        x.add_(alpha * p)
        r.add_(-alpha * Ap)

        if r.norm() / r0 < tol:
            converged = True
            break

        z = r if M_inv is None else M_inv * r
        rz_new = torch.dot(r, z)

        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new

    prog.close()
    # timer reliable for CPU, add sync call for GPU

    true_residual = (b - matvec(x)).norm() / b.norm()
    print(f"        ├ CG Time:    {prog.format_dict['elapsed']:.3f} s")
    print(f"        │ Converged:  {converged}")
    print(f"        │ Iterations: {iteration}/{max_iter}")
    print(f"        └ Residual:   {true_residual.item():.3e}")

    return x


@torch.no_grad()
def solve_cholesky(A: torch.Tensor, b: torch.Tensor,) -> torch.Tensor:
    """
    Solves Ax=b for x using Cholesky decomposition.

    Specifically for SR

        (S + diag_shift * I) dp = g

    where S is the covariance matrix or 1/4 Fisher information matrix or
    quantum geometric tensor.

        S = O.T @ O / n  # (nparameters, nparameters)

        S(1,1): 1/n [ (psi_1(R1)-<psi_1>)*(psi_1(R1)-<psi_1>)
                    + (psi_1(R2)-<psi_1>)*(psi_1(R2)-<psi_1>) + ...]
        S(2,1): 1/n [ (psi_2(R1)-<psi_2>)*(psi_1(R1)-<psi_1>)
                    + (psi_2(R2)-<psi_2>)*(psi_1(R2)-<psi_1>) + ...]

    S in symmetric and positive definite, Cholesky can be applied.

    Args:
        A: positive-definite symmetric matrix
        b: right-hand side vector

    Returns:
        Solution, x
    """
    dim, _ = A.shape

    if dim > 5000:
        raise ValueError(
            f"Cholesky with matrix dimension {dim}x{dim} is too expensive."
        )

    L = torch.linalg.cholesky(A)
    return torch.cholesky_solve(b.unsqueeze(1), L).squeeze(1)

