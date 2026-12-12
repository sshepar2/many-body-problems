from typing import List, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from .config import WaveFunctionConfig

class Orbitals(nn.Module):
    """
    Transform one-electron features into orbitals and apply envelope.
    Handles both full_det and spin-factored cases.
    """

    def __init__(self, config: WaveFunctionConfig):
        super().__init__()
        self.config = config
        self.nup, self.ndn = config.n_electrons
        self.nelec = self.nup + self.ndn
        self.natoms = config.n_atoms

        # Determine dimensions from last hidden layer
        self.dim_in = config.hidden_dims[-1][0]  # One-electron stream output

        # Orbital projection layers (one per occupied spin channel)
        self.orbital_layers = nn.ModuleList()

        self.envelopes = nn.ModuleList()

        active_spins = [s for s in config.n_electrons if s > 0]

        self.shared_spin_orbitals = (
            config.tie_spin_orbitals
            and not config.full_det
            and self.nup == self.ndn
            and self.nup > 0
        )
        
        if config.tie_spin_orbitals and not self.shared_spin_orbitals:
            raise ValueError(
                "Could not tie spin orbitals requires "
                "nup == ndn > 0 and full_det=False."
                "\nFound: "
                f"nup: {self.nup}, ndn: {self.ndn}"
                f"full_det={config.full_det}."
            )

        if config.init_orbitals_as_constant and not config.bias_orbitals:
            raise ValueError(
                "WaveFunctionConfig.init_orbitals_as_constant=True requires"
                "\nWaveFunctionConfig.bias_orbitals=True"
                "to initialize constant orbitals."
            )

        # restricted HF-like (not exactly)
        if self.shared_spin_orbitals:
            print("    Sharing orbitals between spin channels.")
            # only need one set of spin orbitals
            norbitals = self.nup *  config.n_determinants
            
            layer = nn.Linear(
                self.dim_in, norbitals, bias=config.bias_orbitals
            )

            if config.init_orbitals_as_constant:
                with torch.no_grad():
                    layer.weight.zero_()
                    layer.bias.fill_(1.0)

            self.orbital_layers.append(layer)

            if config.envelope_type:
                self.envelopes.append(
                    Envelope(
                        norbitals=norbitals,
                        Z=config.charges,
                        kind=config.envelope_type,
                        nodeless=config.envelope_nodeless,
                        b_trainable=config.envelope_train_b,
                    )
                )
            else:
                self.envelopes.append(NoEnvelope())


        else: # unrestricted
            for nspin in active_spins:
                if config.full_det:
                    # Need n_total_electrons * n_dets orbitals per electron
                    norbitals = self.nelec * config.n_determinants
                else:
                    # Need n_spin * n_dets orbitals per electron
                    norbitals = nspin * config.n_determinants

                layer = nn.Linear(self.dim_in, norbitals, bias=config.bias_orbitals)

                if config.init_orbitals_as_constant:
                    with torch.no_grad():
                        layer.weight.zero_()
                        layer.bias.fill_(1.0)

                self.orbital_layers.append(layer)

                # apply envelope
                if config.envelope_type:
                    self.envelopes.append(
                        Envelope(
                            norbitals=norbitals,
                            Z=config.charges,
                            kind=config.envelope_type,
                            nodeless=config.envelope_nodeless,
                            b_trianable=config.envelope_train_b,
                        )
                    )
                else:
                    self.envelopes.append(NoEnvelope())


    def forward(
        self,
        h1: torch.Tensor,   # (batch, nelec, dim_in)
        r_ae: torch.Tensor, # (batch, nelec, natoms, 1)
    ) -> List[torch.Tensor]:
        """
        Args:
            h1: preprocessed 1 electron features
            r_ae: electron-atom distances

        Returns:
            shaped_orbitals: A list of orbital matrices, one per spin channel
              (or combined if full_det). Each element has shape:
              (n_dets, n_elec_channel, n_orb_channel)
        """

        batch, _, _ = h1.shape

        r_ae = r_ae.squeeze(-1)  # (batch, nelec, natoms)

        h1_channels = []
        r_channels = []
        active_spins = []

        if self.nup > 0:
            h1_channels.append(h1[:, :self.nup])
            r_channels.append(r_ae[:, :self.nup])
            active_spins.append(self.nup)

        if self.ndn > 0:
            h1_channels.append(h1[:, self.nup:])
            r_channels.append(r_ae[:, self.nup:])
            active_spins.append(self.ndn)

        # Project to orbitals
        orbitals = []

        if self.shared_spin_orbitals:
            # single shared spatial orbital map for both spin channels
            layer = self.orbital_layers[0]  # a single layer at this point
            envelope = self.envelopes[0]    # a single envelope at this point
            
            for h1_spin, r_spin in zip(h1_channels, r_channels):
                orb = layer(h1_spin)         # (batch, nspin, norbitals)
                orb = envelope(orb, r_spin)  # envelope or identity
                orbitals.append(orb)        
        else:    

            for h1_spin, r_spin, layer, envelope in zip(
                h1_channels,
                r_channels,
                self.orbital_layers,
                self.envelopes,
            ):
                orb = layer(h1_spin)         # (batch, nspin, norbitals)
                orb = envelope(orb, r_spin)  # envelope or identity
                orbitals.append(orb)


        # Reshape into determinant matrices
        shaped_orbitals = []

        for orb, nspin in zip(orbitals, active_spins):
            # orb shape full_det OR spin factored
            # (batch, nspin, ndets * nelec) OR (batch, nspin, ndets * nspin)

            # (batch, nspin, ndets, nelec) OR (batch, nspin, ndets, nspin)
            orb = orb.reshape(batch, nspin, self.config.n_determinants, -1)

            # (batch, ndets, nspin, nelec) OR (batch, ndets, nspin, nspin)
            orb = orb.permute(0, 2, 1, 3)
            # last dim can also be thought of as norbitals_per_spin

            shaped_orbitals.append(orb)

        # If full_det, concatenate spin channels along electron dimension
        if self.config.full_det:
            # Concatenate:
            # (batch, ndets, nup, nelec) and (batch, ndets, ndown, nelec)
            # To: (batch, ndets, nelec, nelec)
            shaped_orbitals = [torch.cat(shaped_orbitals, dim=2)]

        return shaped_orbitals


class NoEnvelope(nn.Module):
    """Identity envelope: leaves orbital outputs unchanged."""

    def forward(
        self,
        orb: torch.Tensor,    # (batch, nspin, norbitals)
        r_spin: torch.Tensor, # (batch, nspin, natoms)
    ) -> torch.Tensor:
        return orb


class Envelope(nn.Module):
    """Generic atom-centered envelope function.

    Use exp_smooth (cuspless) if J_en being used.

    kind = "exp"
        envelope_ik = sum_A c_kA exp(-alpha_kA r_iA)
    kind = "exp_smooth"
        envelope_ik = sum_A c_kA exp(-alpha_kA\sqrt[r_iA**2 + b**2] - b)
    kind = "gaussian"
        envelope_ik = sum_A c_kA exp(-alpha_kA r_iA**2)
    """
    def __init__(
        self,
        norbitals: int,
        Z: Sequence[int], # natoms
        kind: str = "exp_smooth",
        nodeless: bool = True,
        b_trainable: bool = False,
    ):
        super().__init__()

        if kind not in ("exp", "exp_smooth", "gaussian"):
            raise ValueError(f"Unknown envelope kind: {kind}")

        self.kind = kind
        self.nodeless = nodeless
        Z = torch.as_tensor(Z, dtype=torch.get_default_dtype())
        natoms = Z.numel()

        # Gaussian alpha 1/bohr**2
        # Exponential alpha 1/bohr
        if kind == "gaussian":
            alpha_init = 0.5 * Z**2
        else:
            alpha_init = Z

        alpha_raw = torch.log(torch.expm1(alpha_init))

        self.alpha_raw = nn.Parameter(
            alpha_raw.unsqueeze(0).expand(norbitals, natoms).clone()
        )

        # atomic coeffs
        if nodeless:
            coeff_init = torch.zeros(norbitals, natoms)
        else:
            coeff_init = torch.ones(norbitals, natoms) / natoms

        self.coeff_raw = nn.Parameter(coeff_init)

        # smoothing param b = 1/Z
        if kind == "exp_smooth":
            b_init = 1.0 / Z
            b_raw = torch.log(torch.expm1(b_init))

            b_raw = b_raw.unsqueeze(0).expand(norbitals, natoms).clone()

            if b_trainable:
                self.b_raw = nn.Parameter(b_raw)
            else:
                self.register_buffer("b_raw", b_raw)

    def forward(
        self,
        orb: torch.Tensor,    # (batch, nspin, norbitals)
        r_spin: torch.Tensor, # (batch, nspin, natoms)
    ) -> torch.Tensor:

        alpha = F.softplus(self.alpha_raw) + 1e-6

        # Coefficients: positive or signed
        if self.nodeless:
            coeff = F.softmax(self.coeff_raw, dim=-1)
        else:
            coeff = self.coeff_raw

        # (batch, nspin, norbitals, natoms)
        r = r_spin.unsqueeze(2)

        if self.kind == "exp_smooth":
            b = F.softplus(self.b_raw) + 1e-6
            b = b.unsqueeze(0).unsqueeze(0)

            radial = r**2 / (torch.sqrt(r**2 + b**2)+b)
        elif self.kind == "exp":
            radial = r
        elif self.kind == "gaussian":
            radial = r**2

        exp_terms = torch.exp(
            -alpha.unsqueeze(0).unsqueeze(0) * radial
        )

        envelope = torch.sum(
            exp_terms * coeff.unsqueeze(0).unsqueeze(0),
            dim=-1,
        )

        return orb * envelope

