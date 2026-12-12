from typing import Tuple

import torch
from torch import nn
import torch.nn.functional as F

class InputFeatures(nn.Module):
    """Construct geometric features from electron and nucleus positions."""

    def __init__(self, natoms: int, ndim: int = 3):
        super().__init__()

    def forward(
        self,
        pos: torch.Tensor,   # (batch, nelec, ndim,)
        atoms: torch.Tensor, # (natoms, ndim)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            ae: (batch, nelec, natoms, ndim) electron-atom distance vectors
            r_ae: (batch, nelec, natoms, 1) electron-atom distances
            ee: (batch, nelec, nelec, ndim) electron-electron distance vectors
            r_ee: (batch, nelec, nelec, 1) electron-electron distances
        """
        _, nelec, _ = pos.shape

        # Electron-atom features

        # (batch, nelec, natoms, ndim)
        ae = pos.unsqueeze(2) - atoms.unsqueeze(0).unsqueeze(0)
        # (batch, nelec, natoms, 1)
        r_ae = torch.norm(ae, dim=3, keepdim=True)

        # Electron-electron features

        # (batch, nelec, nelec, ndim)
        ee = pos.unsqueeze(2) - pos.unsqueeze(1)
        # Mask diagonal to avoid division by zero in gradients
        eye = torch.eye(nelec, device=pos.device)
        eye = eye.unsqueeze(0).unsqueeze(-1)  # (1, nelec, nelec, 1)
        r_ee = torch.norm(ee + eye, dim=3, keepdim=True) * (1.0 - eye)

        return ae, r_ae, ee, r_ee


class FeatureLayer(nn.Module):
    """Create initial features for one- and two-electron streams."""

    def __init__(
        self,
        natoms: int,
        ndim: int = 3,
        Z: torch.Tensor = None, # (natoms,)
        en_feature: str = 'raw',
        en_b_trainable: bool = False,
        ee_feature: str = 'raw',
        ee_b_trainable: bool = False,
    ):
        super().__init__()

        if en_feature not in ("raw", "squared", "smooth"):
            raise ValueError(f"Unkown en_feature: {en_feature}")

        self.en_feature = en_feature

        if ee_feature not in ("raw", "squared", "smooth"):
            raise ValueError(f"Unkown ee_feature: {ee_feature}")

        self.ee_feature = ee_feature

        # Output dimensions
        self.one_electron_features = natoms * (ndim + 1)
        self.two_electron_features = ndim + 1

        if en_feature == "smooth":
            if Z is None:
                raise ValueError("Z is required for smooth en_features.")

            if Z.numel() != natoms:
                raise ValueError("Z must contain one charge per atom.")

            b_init = 1.0 / Z
            b_raw = torch.log(torch.expm1(b_init))

            if en_b_trainable:
                self.en_b_raw = nn.Parameter(b_raw)
            else:
                self.register_buffer("en_b_raw", b_raw)

        if ee_feature == "smooth":
            b_init = torch.tensor(1.0)
            b_raw = torch.log(torch.expm1(b_init))

            if ee_b_trainable:
                self.ee_b_raw = nn.Parameter(b_raw)
            else:
                self.register_buffer("ee_b_raw", b_raw)


    def forward(
        self,
        ae: torch.Tensor,    # (batch, nelec, natoms, ndim)
        r_ae: torch.Tensor,  # (batch, nelec, natoms, 1)
        ee: torch.Tensor,    # (batch, nelec, nelec, ndim)
        r_ee: torch.Tensor,  # (batch, nelec, nelec, 1)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            ae: electron-atom distance vectors
            r_ae: electron-atom distances
            ee: electron-electron distance vectors
            r_ee: electron-electron distances

        Returns:
            h1: (nelec, natoms * (ndim+1)) one-electron features
            h2: (nelec, nelec, ndim+1) two-electron features
        """

        batch, nelec, _, _ = ae.shape

        if self.en_feature == "raw":
            r_ae_feature = r_ae
        elif self.en_feature == "squared":
            r_ae_feature = torch.sum(r_ae**2, dim=-1, keepdim=True)
        elif self.en_feature == "smooth":
            b = F.softplus(self.en_b_raw) + 1e-6
            b = b.view(1, 1, -1, 1)
            r2 = torch.sum(ae**2, dim=-1, keepdim=True)
            r_ae_feature = r2 / (torch.sqrt(r2 + b**2) + b)

        # One-electron: concatenate distances and vectors, then flatten

        # (batch, nelec, natoms, ndim+1)
        ae_features = torch.cat([r_ae_feature, ae], dim=3)
        # (batch, nelec, natoms*(ndim+1))
        h1 = ae_features.reshape(batch, nelec, -1)

        if self.ee_feature == "raw":
            r_ee_feature = r_ee
        elif self.ee_feature == "squared":
            r_ee_feature = torch.sum(ee**2, dim=-1, keepdim=True)
        elif self.ee_feature == "smooth":
            b = F.softplus(self.ee_b_raw) + 1e-6
            r2 = torch.sum(ee**2, dim=-1, keepdim=True)
            r_ee_feature = r2 / (torch.sqrt(r2 + b**2) + b)

        # Two-electron: concatenate distances and vectors

        # (batch, nelec, nelec, ndim+1)
        h2 = torch.cat([r_ee_feature, ee], dim=3)

        return h1, h2
