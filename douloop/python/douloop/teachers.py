"""Zero-dependency pure-Python loaders for BOTH orthogonal 3P teachers:

1. `PerfectDouCPP` (`u600000`, MIT): reads raw float32 storages directly from
   TorchScript zip archives (`actor0..2.pt`) — works natively on PyTorch 2.x / macOS arm64!
2. `DouZero-ADP` (ICML 2021): loads official `.ckpt` state_dicts directly.
"""

from __future__ import annotations

from pathlib import Path
import zipfile

import numpy as np
import torch
import torch.nn as nn


class PdcActor(nn.Module):
    """Exact replica of PerfectDouCPP `torch_nn::ActorImpl`."""

    def __init__(self, hidden: int = 256, lstm_hidden: int = 128) -> None:
        super().__init__()
        self.lstm = nn.LSTM(540, lstm_hidden, batch_first=True)
        self.l1 = nn.Linear(1676 + lstm_hidden + 186, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.l3 = nn.Linear(hidden, hidden)
        self.l4 = nn.Linear(hidden, hidden * 2)
        self.head = nn.Linear(hidden * 2, 1)

    @torch.no_grad()
    def score_single(
        self,
        x_imp: torch.Tensor,
        seq: torch.Tensor,
        act_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Scores `M` legal candidate actions for one game state.

        x_imp: [1676], seq: [10, 540], act_feats: [M, 186] -> returns [M] logits.
        """
        m = act_feats.size(0)
        lstm_out, _ = self.lstm(seq.unsqueeze(0))
        h_last = lstm_out[0, -1]  # [128]
        node = torch.cat([x_imp, h_last], dim=-1).unsqueeze(0).expand(m, -1)
        x = torch.cat([node, act_feats], dim=-1)
        x = torch.relu(self.l1(x))
        x = torch.relu(self.l2(x))
        x = torch.relu(self.l3(x))
        x = torch.relu(self.l4(x))
        return self.head(x).squeeze(-1)


def load_pdc_actor(pt_path: Path | str, device: str = "cpu") -> PdcActor:
    """Loads a TorchScript `actor{0,1,2}.pt` from PerfectDouCPP directly on PyTorch 2.x."""
    pt_path = Path(pt_path)
    model = PdcActor()
    with zipfile.ZipFile(pt_path, "r") as z:
        prefix = z.namelist()[0].split("/", 1)[0]
        raw0 = np.frombuffer(z.read(f"{prefix}/data/0"), dtype=np.float32)
        if raw0.size != 343040:
            raise ValueError(f"Unexpected LSTM storage size {raw0.size} in {pt_path}")

        def read_f32(idx: int, shape: tuple[int, ...]) -> torch.Tensor:
            arr = np.frombuffer(z.read(f"{prefix}/data/{idx}"), dtype=np.float32).copy()
            return torch.from_numpy(arr.reshape(shape))

        sd = {
            "lstm.weight_ih_l0": torch.from_numpy(raw0[0:276480].copy().reshape(512, 540)),
            "lstm.weight_hh_l0": torch.from_numpy(raw0[276480:342016].copy().reshape(512, 128)),
            "lstm.bias_ih_l0": torch.from_numpy(raw0[342016:342528].copy().reshape(512)),
            "lstm.bias_hh_l0": torch.from_numpy(raw0[342528:343040].copy().reshape(512)),
            "l1.weight": read_f32(1, (256, 1990)),
            "l1.bias": read_f32(2, (256,)),
            "l2.weight": read_f32(3, (256, 256)),
            "l2.bias": read_f32(4, (256,)),
            "l3.weight": read_f32(5, (256, 256)),
            "l3.bias": read_f32(6, (256,)),
            "l4.weight": read_f32(7, (512, 256)),
            "l4.bias": read_f32(8, (512,)),
            "head.weight": read_f32(9, (1, 512)),
            "head.bias": read_f32(10, (1,)),
        }
    model.load_state_dict(sd, strict=True)
    model.eval().to(device)
    return model


class DouZeroModel(nn.Module):
    """Exact replica of DouZero-ADP `LandlordLstmModel` / `FarmerLstmModel`."""

    def __init__(self, x_dim: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(162, 128, batch_first=True)
        self.dense1 = nn.Linear(x_dim + 128, 512)
        self.dense2 = nn.Linear(512, 512)
        self.dense3 = nn.Linear(512, 512)
        self.dense4 = nn.Linear(512, 512)
        self.dense5 = nn.Linear(512, 512)
        self.dense6 = nn.Linear(512, 1)

    @torch.no_grad()
    def score_single(self, z: torch.Tensor, x_batch: torch.Tensor) -> torch.Tensor:
        """z: [5, 162], x_batch: [M, x_dim] -> returns [M] expected ADP values."""
        m = x_batch.size(0)
        lstm_out, _ = self.lstm(z.unsqueeze(0))
        h = lstm_out[0, -1].unsqueeze(0).expand(m, -1)
        x = torch.cat([h, x_batch], dim=-1)
        x = torch.relu(self.dense1(x))
        x = torch.relu(self.dense2(x))
        x = torch.relu(self.dense3(x))
        x = torch.relu(self.dense4(x))
        x = torch.relu(self.dense5(x))
        return self.dense6(x).squeeze(-1)


def load_douzero_model(ckpt_path: Path | str, is_landlord: bool, device: str = "cpu") -> DouZeroModel:
    x_dim = 373 if is_landlord else 484
    model = DouZeroModel(x_dim)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(sd, strict=True)
    model.eval().to(device)
    return model


class DualTeacherBundle:
    """Holds both orthogonal 3P teachers: PerfectDouCPP (PPO+Oracle) & DouZero-ADP (DMC)."""

    def __init__(
        self,
        pdc_dir: Path | str = "third_party/PerfectDouCPP/checkpoints/u600000",
        dz_dir: Path | str = "third_party/PerfectDouCPP/baselines/douzero_ADP",
        device: str = "cpu",
    ) -> None:
        pdc_dir = Path(pdc_dir)
        dz_dir = Path(dz_dir)
        self.pdc = [
            load_pdc_actor(pdc_dir / "actor0.pt", device),
            load_pdc_actor(pdc_dir / "actor1.pt", device),
            load_pdc_actor(pdc_dir / "actor2.pt", device),
        ]
        self.dz = [
            load_douzero_model(dz_dir / "landlord.ckpt", True, device),
            load_douzero_model(dz_dir / "landlord_down.ckpt", False, device),
            load_douzero_model(dz_dir / "landlord_up.ckpt", False, device),
        ]
        self.device = device
