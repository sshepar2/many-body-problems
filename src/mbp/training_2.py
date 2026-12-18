import torch
import math
from tqdm import tqdm

from .wavefunction import WaveFunction
from .sampler import thermalize, metropolis_step, estimate_energy_tensor
from .hamiltonian import kinetic_energy, potential_energy, Vnn
#from .hamiltonian import kinetic_energy_jvp
from .sr import sr_update
from .utils import print_section, print_epoch
from .checkpoint import load_checkpoint, save_checkpoint, resolve_state_dict
from .config import WaveFunctionConfig, VmcConfig

def run_vmc(
    wf_cfg: WaveFunctionConfig,
    vmc_cfg: VmcConfig,
    atoms: torch.Tensor,
    device: torch.device,
):
    """Runs a variational Monte Carlo optimization.
    For all epochs, the standard errors are calculated using accumulators
    of raw samples to avoid extra memory costs (take caution
    reporting/relying on this error). A final sampling is performed
    after the final epoch which uses block averages to calculate estimators 
    for a more accurate estimate of the standard error.

    Args:
        wf_cfg: Wave function configuration.
        vmc_cfg: VMC sampling and optimization configuration.
        atoms: Atomic positions defining the finite system.
        device: PyTorch device on which to run the calculation.
    """

    # load wf config if provided
    checkpoint = None
    wf_conflicts = False

    if wf_cfg.checkpoint_load_path:
        wf_cfg_loaded, checkpoint = load_checkpoint(
            wf_cfg.checkpoint_load_path, device
        )
        # avoids non-match due to load file name
        wf_cfg_loaded.checkpoint_load_path = wf_cfg.checkpoint_load_path
        if wf_cfg != wf_cfg_loaded:
            wf_conflicts = True
        else:
            wf_cfg = wf_cfg_loaded
        print("Wave function loaded from checkpoint.")

    # print configs
    print_section("Config", "Wavefunction")
    for attr, value in wf_cfg.__dict__.items():
        print(f"   │ {attr}: {value}")
    print_section("Config", "VMC Setup")
    for attr, value in vmc_cfg.__dict__.items():
        print(f"   │ {attr}: {value}")

    print(f"{'─'*62}")

    # instantiate wavefunction
    wf = WaveFunction(wf_cfg).to(device)

    # get wf parameters from checkpoint
    if checkpoint:
        if not wf_conflicts:
            try:
                wf.load_state_dict(checkpoint["model_state"])

            except Exception as e:
                print(f"    ❌ Error loading wave function state: {e}")
        else:
            try:
                print("    Attempting to resolve wave function state...")
                resolve_state_dict(wf, checkpoint["model_state"])
            except Exception as e:
                print(f"    ❌ Error loading wave function state: {e}")

    # freeze parameters
    if 'symmetric_layers' in vmc_cfg.freeze:
        wf.layers.requires_grad_(False)

    if 'ci' in vmc_cfg.freeze:
        wf.det_coefficients.requires_grad = False

    if 'jastrow' in vmc_cfg.freeze:
        wf.jastrow_ee.requires_grad_(False)
        wf.jastrow_en.requires_grad_(False)

    if 'orbital' in vmc_cfg.freeze:
        wf.orbitals.orbital_layers.requires_grad_(False)
        wf.orbitals.envelopes.requires_grad_(False)

    # collect parameters to be optimized
    params = [p for p in wf.parameters() if p.requires_grad]
    nparams = sum(p.numel() for p in params)

    # initialize optimizer, scheduler, and lr
    optimizer = None
    scheduler = None

    opt_name = vmc_cfg.optimizer.lower()
    lr = vmc_cfg.lr
    initial_lr = lr if lr is not None else 1e-2
    curr_lr = initial_lr

    if opt_name not in ('sr', 'minsr'):

        if opt_name == 'sgd':
            optimizer = torch.optim.SGD(params, lr=initial_lr)
        elif opt_name == 'adam':
            optimizer = torch.optim.Adam(params, lr=initial_lr)
        else:
            raise ValueError(f"    Unknown optimization method: {opt_name}.")

        # restore optimizer state from checkpoint
        if checkpoint and opt_name == checkpoint.get("optimizer_type", "").lower():
            try:
                optimizer.load_state_dict(checkpoint["optimizer_state"])
                # explcit config lr overrides checkpoint lr
                if lr is not None:
                    for group in optimizer.param_groups:
                        group['lr'] = lr
                print("    Optimizer loaded from checkpoint.")

            except Exception as e:
                print(f"    ❌ Error loading optimizer state: {e}")
        elif checkpoint:
            print("    Optimizer conflict: checkpoint != VmcConfig.optimizer")
            print(f"    {checkpoint.get('optimizer_type')} != {opt_name}")
            print("    Optimizer state not loaded.")

        if vmc_cfg.scheduler:
            scheduler = torch.optim.lr_scheduler.ExponentialLR(
                optimizer, gamma=vmc_cfg.gamma
            )
        curr_lr = optimizer.param_groups[0]['lr']

    print_section("Start", f"VMC Optimization (Epochs {vmc_cfg.epochs:,d})")

    # set variables
    nelec = sum(wf_cfg.n_electrons)
    ndim = wf_cfg.n_dim
    nwalkers = vmc_cfg.n_walkers
    nblocks = vmc_cfg.n_blocks
    nsteps = vmc_cfg.n_steps
    Z = torch.as_tensor(wf_cfg.charges, device=device)
    Vnn_val = Vnn(atoms, Z)

    # initial walkers
    if vmc_cfg.seed:
        torch.manual_seed(vmc_cfg.seed)
    pos = torch.randn(nwalkers, nelec, ndim, device=device)

    # initial thermalize
    pos = thermalize(
        pos, wf, atoms, n_therm=vmc_cfg.n_therm, step_size=vmc_cfg.met_step
    )
    pos.requires_grad_(True)

    # jvp laplacian
    #D = ndim * nelec
    #coord_basis = torch.eye(
    #    D,
    #    device=device,
    #    dtype=torch.get_default_dtype(),
    #).reshape(D, nelec, ndim)
    #laplacian_chunk_size = None

    print("    Starting optimization loop.")

    consecutive_wf_write_failures = 0

    # training loop
    for epoch in range(vmc_cfg.epochs):

        # initialize structures
        if optimizer is not None: # adam, sgd
            grad_psi = [torch.empty_like(p) for p in params]
            torch._foreach_zero_(grad_psi)
            optimizer.zero_grad(set_to_none=True)
        else: # sr, minsr for now
            sr_positions = []
            sr_energies = []

        # stats
        e = k = p = e2 = k2 = p2 = 0.
        acc = 0

        # epoch block ramping
        epoch_blocks = int(nblocks * vmc_cfg.block_ramp**epoch)
        epoch_steps = nsteps * epoch_blocks
        tot_samples = epoch_steps * nwalkers
        errfac = 1.0 / (epoch_blocks * nwalkers)**0.5

        print_epoch(epoch + 1, vmc_cfg.epochs, epoch_steps, nwalkers)

        # per epoch thermalization
        if epoch > 0:
            pos = thermalize(
                pos,
                wf,
                atoms,
                n_therm=vmc_cfg.n_therm // 2,
                step_size=vmc_cfg.met_step
            )
            pos.requires_grad_(True)

        prog = tqdm(
                range(epoch_steps),
                desc="    ┌Sampling",
                unit=" Batch Steps",
                ncols=62,
                bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} {rate_fmt}"
        )

        # sampling loop
        for step in prog:

            with torch.no_grad():
                pos, accepted = metropolis_step(
                    pos,
                    wf,
                    atoms,
                    step_size=vmc_cfg.met_step
                )
                if accepted:
                    acc += accepted

            pos_sample = pos.detach().requires_grad_(True)  # share storage
            _, logpsi = wf(pos_sample, atoms)               # (nwalkers,)

            # pass wf model and store forward pass as a function
            #kin = kinetic_energy_jvp(
            #        wf=wf,
            #        pos=pos_sample,
            #        atoms=atoms,
            #        coord_basis=coord_basis,
            #        chunk_size=laplacian_chunk_size,
            #) # (nwalkers,)

            kin = kinetic_energy(logpsi, pos_sample)      # (nwalkers,)
            pot = potential_energy(pos_sample, atoms, Z)  # (nwalkers,)
            E_loc = (kin + pot).detach()                  # (nwalkers,)

            ke = kin.detach()
            pe = pot.detach()

            k += ke.sum().item()
            p += pe.sum().item()
            e += (ke + pe).sum().item()

            k2 += torch.dot(ke, ke).item()
            p2 += torch.dot(pe, pe).item()
            e2 += torch.dot(E_loc, E_loc).item()

            # retain data for grad
            if optimizer is not None: # adam, sgd
                # g(loss) = <grad(E_loc*logpsi)> - grad(<E_loc><grad(logpsi)>)
                torch.autograd.backward(
                    logpsi,
                    grad_tensors=E_loc,
                    retain_graph=True,  # for the next gradient
                )
                # logpsi grad slot storing grad(E_loc*logpsi)
                # current sample grad(logpsi) alone
                grad_psi_step = torch.autograd.grad(
                    logpsi,
                    params,
                    grad_outputs=torch.ones_like(logpsi),
                )
                # accumulate grad_psi for grad(<E_loc><grad(logpsi)>)
                torch._foreach_add_(grad_psi, grad_psi_step)
            else: # sr, minsr for now
                sr_positions.append(pos_sample.detach())
                sr_energies.append(E_loc)

        prog.close()

        del E_loc, kin, pot, ke, pe

        # stats
        e_mean = e / tot_samples
        k_mean = k / tot_samples
        p_mean = p / tot_samples

        e_var = (e2 - 2*e_mean*e + tot_samples*e_mean**2) / (tot_samples - 1)
        k_var = (k2 - 2*k_mean*k + tot_samples*k_mean**2) / (tot_samples - 1)
        p_var = (p2 - 2*p_mean*p + tot_samples*p_mean**2) / (tot_samples - 1)

        # sem validity relies on nblock validity
        e_sem = e_var**0.5 * errfac
        k_sem = k_var**0.5 * errfac
        p_sem = p_var**0.5 * errfac
   
        # virial theorem, V = -2T or R = V / (-2T), R=1.0 at geom equil.
        v_mean = p_mean + Vnn_val
        r_mean = -(v_mean) / 2.0 / k_mean
        cov_kp = (e_var - k_var - p_var) / 2.0
        r_var = (
            p_var / 4.0 / k_mean**2.0
            + v_mean**2.0 * k_var / 4.0 / k_mean**4.0
            - v_mean / 2.0 / k_mean**3.0 * cov_kp
        )
        r_sem = r_var**0.5 * errfac

        print(f"    ├ Sampling Time    =   {prog.format_dict['elapsed']:.3f} s")
        print(f"    │ Local Energy     = {e_mean+Vnn_val:12.8f} ± {e_sem:.8f} Ha")
        print(f"    │ Kinetic Energy   = {k_mean:12.8f} ± {k_sem:.8f} Ha")
        print(f"    │ Potential Energy = {p_mean+Vnn_val:12.8f} ± {p_sem:.8f} Ha")
        print(f"    │ Virial Ratio     = {r_mean:12.8f} ± {r_sem:.8f}")
        print(f"    │ Energy Variance  = {e_var:12.8f} ± N/A Ha²")
        print(f"    └ Acceptance       =   {acc / epoch_steps:.3f}")

        # update parameters
        if optimizer is not None: # adam, sgd
            scale = 2.0 / tot_samples
            grads = [p.grad for p in params]
            torch._foreach_add_(
                grads,
                grad_psi,
                alpha=-e_mean,
            )
            torch._foreach_mul_(
                grads,
                scale,
            )

            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)

            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            curr_lr = optimizer.param_groups[0]['lr']
        else: # sr, minsr
            sr_stats = sr_update(
                wf,
                atoms,
                torch.cat(sr_positions, dim=0),
                torch.cat(sr_energies, dim=0),
                params,
                curr_lr,
                diag_shift=1e-3,
                batch_sr=min(nwalkers, 128),
                method=opt_name,
                solver='cg'
            )
            del sr_positions, sr_energies

        print(f"    ┌Parameters updated: {nparams:,d}")
        print(f"    └ LR:                {curr_lr:.6f}")

        # save intermediate checkpoints
        if (epoch + 1) % 1 == 0:
            metrics = {
                "electronic_energy": e_mean,
                "total_energy": e_mean + Vnn_val,
                "error": e_sem,
                "local_energy_variance": e_var,
                "local_energy_variance_error": 0.,
            }

            if vmc_cfg.checkpoint_save_path:
                path=f"{vmc_cfg.checkpoint_save_path[:-3]}-{epoch+1}of{vmc_cfg.epochs}.pt"
                if save_checkpoint(
                    path,
                    wf,
                    optimizer,
                    wf_cfg,
                    epoch + 1,
                    metrics
                ):
                    consecutive_wf_write_failures = 0
                    print(f"    ┼Checkpoint saved to {path}.")
                else:
                    print("    Checkpoint failed to save.")
                    consecutive_wf_write_failures += 1

            if consecutive_wf_write_failures >= 3:
                raise RuntimeError("Checkpoint saving failed 3 consecutive times")


        #torch.cuda.empty_cache()
    # end training loop
    print(f"\n{'─'*62}")


    # final energy estimate
    print_section("Start", "Final Energy Sampling")

    pos = thermalize(
        pos, wf, atoms, n_therm=vmc_cfg.n_therm, step_size=vmc_cfg.met_step
    )

    max_blocks = int(nblocks * vmc_cfg.block_ramp**vmc_cfg.epochs)

    ke_tensor, pe_tensor, _ = estimate_energy_tensor(
        pos,
        wf,
        atoms,
        Z,
        nsamples=nsteps * max_blocks,
        step_size=vmc_cfg.met_step
    )

    energies_tensor = ke_tensor + pe_tensor

    del ke_tensor, pe_tensor

    e_block_means = energies_tensor.view(
        max_blocks,
        nsteps,
        nwalkers
    ).mean(dim=1) # (epoch_blocks, nwalkers)

    e_means_flat = e_block_means.reshape(-1)
    e_mean = e_means_flat.mean()
    e_std = e_means_flat.std(unbiased=True)
    e_sem = e_std / e_means_flat.numel()**0.5

    del e_std, e_means_flat, e_block_means

    e_local_var = energies_tensor.reshape(-1).var(unbiased=True)
    e_block_vars = energies_tensor.view(
        max_blocks,
        nsteps,
        nwalkers
    ).var(dim=1, unbiased=True) # (epoch_blocks, nwalkers)

    e_vars_flat = e_block_vars.reshape(-1)
    e_var_std = e_vars_flat.std(unbiased=True)
    e_var_sem = e_var_std / e_vars_flat.numel()**0.5

    del e_var_std, e_vars_flat, e_block_vars

    # TODO
    #ke_block_means = ke_tensor.view(epoch_blocks, nsteps, nwalkers).mean(dim=1) # (epoch_blocks, nwalkers)
    #ke_means_flat = ke_block_means.reshape(-1) # (epoch_blocks*nwalkers)
    #ke_mean = ke_means_flat.mean()
    #ke_std = ke_means_flat.std(unbiased=True)
    #ke_sem = ke_std / ke_means_flat.numel()**0.5

    print(f"\n{'─'*62}")
    print_section(
        " Final Electronic Energy",
        f"{e_mean.item():.8f} ± {e_sem.item():.8f} Ha"
    )
    print_section(" Total Energy", f"{e_mean + Vnn_val:.8f} ± {e_sem:.8f} Ha")
    print(f"{'─'*62}")

    # save final checkpoint
    metrics = {
                "electronic_energy": e_mean.item(),
                "total_energy": e_mean + Vnn_val,
                "error": e_sem,
                "local_energy_variance": e_local_var,
                "local_energy_variance_error": e_var_sem,
    }

    if vmc_cfg.checkpoint_save_path:
        if save_checkpoint(
            vmc_cfg.checkpoint_save_path,
            wf,
            optimizer,
            wf_cfg,
            vmc_cfg.epochs,
            metrics
        ):
            print(f"┼Checkpoint saved to {vmc_cfg.checkpoint_save_path}.")
        else:
            print("Final checkpoint failed to save.")

