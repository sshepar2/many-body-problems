import torch
from torch import nn
import torch.nn.functional as F

class JastrowEN(nn.Module):
    def __init__(
        self,
        Z: torch.Tensor, # (natoms,)
        poly_order: int,
        scaled: bool = True
    ):
        """
        Args:
            Z: charges on each atom
            poly_order: highest order poylnomial in expansion (>= 1)
            scaled: scales >=2 poly terms for numerical stability
        """
        super().__init__()

        assert poly_order >= 1
        self.poly_order = poly_order

        self.scaled = scaled

        # unique Z and mapping back to atom numbers
        Z_types, atom_map = torch.unique(Z, return_inverse=True)

        ntypes = len(Z_types)
        self.register_buffer("Z", Z)                # (natoms,)
        self.register_buffer("atom_map", atom_map)  # (natoms,)

        # initialize learnable Pade denominator, ensure positive
        a0_init = torch.full((ntypes,), 0.1, dtype=Z.dtype)
        a0_raw = torch.log(torch.expm1(a0_init))
        self.a0_raw = nn.Parameter(a0_raw)

        # higher order polynomials
        if poly_order >= 2:
            self.a = nn.Parameter(torch.zeros(ntypes, poly_order - 1))
        else:
            self.a = None

    def forward(
        self,
        r_ae: torch.Tensor # (batch, nelec, natoms, 1)
    ):
        """
        Args:
            r_ae: electron-nucleus distances

        Returns:
            J_en (batch,) - electron-nucleus Jastrow term 
        """

        if r_ae.shape[2] != self.Z.numel():
            raise ValueError(
                f"r_ae has {r_ae.shape[2]} atoms, but JastrowEN has "
                f"{self.Z.numel()} charges"
            )

        rij = r_ae.squeeze(-1)  # (batch, nelec, natoms)

        a0 = F.softplus(self.a0_raw)[self.atom_map] + 1e-6

        # bounded coords
        u = rij / (1.0 + a0 * rij)

        # Pade cusp term
        pade = -self.Z * u

        total = pade

        # higher order polynomials
        if self.poly_order >= 2:
            r_scale = u if self.scaled else rij

            powers = torch.stack(
                [r_scale ** (k + 2) for k in range(self.poly_order - 1)],
                dim=-1
            ) # (batch, nelec, natoms, poly_order - 1)

            a = self.a[self.atom_map]  # (atoms, poly_order-1)

            poly = torch.sum(powers * a, dim=-1)

            total = total + poly

        # Sum over electrons and nuclei
        return torch.sum(total, dim=(1, 2))  # (batch,)

class JastrowEE(nn.Module):
    def __init__(
        self,
        nup: int,
        ndn: int,
        poly_order: int,
        scaled: bool = True
    ):
        """
        Args:
            nup: number of spin up electrons
            ndn: number of spin down electrons
            poly_order: highest order polynomial in expansion (>= 1)
            scaled: scales >=2 poly terms for numerical stability

        TODO:
            e-e cusp correction via analytic laplacian terms,
            backflow, coordinate transforms
        """
        super().__init__()
        assert poly_order >= 1

        self.poly_order = poly_order

        self.scaled = scaled

        # fixed constants (cusp conditions)
        self.b0_equ = 1.0 / 4.0
        self.b0_opp = 1.0 / 2.0

        # initialize learnable Pade denominator passed through softmax
        b1_init = torch.tensor(0.5)
        b1_raw = torch.log(torch.expm1(b1_init))
        self.b1_equ_raw = nn.Parameter(b1_raw.clone())
        self.b1_opp_raw = nn.Parameter(b1_raw.clone())

        # learnable higher order coefficients, order 2 and higher
        if poly_order >= 2:
            self.b_equ = nn.Parameter(torch.zeros(poly_order - 1))
            self.b_opp = nn.Parameter(torch.zeros(poly_order - 1))
        else:
            self.b_equ = None
            self.b_opp = None

        # spin masks
        nelec = nup + ndn

        spin = torch.zeros(nelec)
        spin[:nup] = 1.0
        equ_spin = (spin.unsqueeze(0) == spin.unsqueeze(1)).float()
        opp_spin = 1.0 - equ_spin

        eye = torch.eye(nelec)
        equ_spin = equ_spin * (1.0 - eye)
        opp_spin = opp_spin * (1.0 - eye)

        upper = torch.triu(torch.ones(nelec, nelec), diagonal=1)
        equ_spin = equ_spin * upper
        opp_spin = opp_spin * upper

        self.register_buffer("mask_equ", equ_spin)
        self.register_buffer("mask_opp", opp_spin)

    def forward(
        self,
        r_ee: torch.Tensor # (batch, nelec, nelec, 1)
    ):
        """
        Args:
            r_ee: electron-electron distances

        Returns:
            J_ee: (batch,) - electron-electron Jastrow term
        """

        rij = r_ee.squeeze(-1)  # (batch, nelec, nelec)

        # Pade term passed through a softplus
        b1_equ = F.softplus(self.b1_equ_raw) + 1e-6
        b1_opp = F.softplus(self.b1_opp_raw) + 1e-6
        pade_equ = (self.b0_equ * rij) / (1.0 + b1_equ * rij)
        pade_opp = (self.b0_opp * rij) / (1.0 + b1_opp * rij)

        total_equ = pade_equ
        total_opp = pade_opp

        # higher order terms
        if self.poly_order >= 2:

            # scale coords for stability if using scaled
            r_equ = rij / (1.0 + b1_equ * rij) if self.scaled else rij
            r_opp = rij / (1.0 + b1_opp * rij) if self.scaled else rij

            powers_equ = torch.stack(
                [r_equ ** (k + 2) for k in range(self.poly_order - 1)],
                dim=-1
            ) # (batch, nelec, nelec, poly_order - 1)

            powers_opp = torch.stack(
                [r_opp ** (k + 2) for k in range(self.poly_order - 1)],
                dim=-1
            ) # (batch, nelec, nelec, poly_order - 1)

            poly_equ = torch.sum(powers_equ * self.b_equ, dim=-1)
            poly_opp = torch.sum(powers_opp * self.b_opp, dim=-1)

            total_equ = total_equ + poly_equ
            total_opp = total_opp + poly_opp

        # apply masks
        J_equ = torch.sum(total_equ * self.mask_equ, dim=(1, 2))
        J_opp = torch.sum(total_opp * self.mask_opp, dim=(1, 2))

        return J_equ + J_opp  # (batch,)
