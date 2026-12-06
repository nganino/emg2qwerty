# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
from torchmetrics import MetricCollection

from emg2qwerty import utils
from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData, WindowedEMGDataset
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import (
    MultiBandRotationInvariantMLP,
    SpectrogramNorm,
    TDSConvEncoder,
)
from emg2qwerty.transforms import Transform

FINGER = {
    **{c: 0 for c in "qaz1`"}, **{c: 1 for c in "wsx2"}, **{c: 2 for c in "edc3"},
    **{c: 3 for c in "rfvtgb45"}, **{c: 4 for c in "yhnujm67"}, **{c: 5 for c in "ik,8"},
    **{c: 6 for c in "ol.9"}, **{c: 7 for c in "p;/'[]-=0"}, " ": 8,
}

# Physical ANSI QWERTY layout: (unshifted row, shifted row, x-centre of first key in
# key-widths, row index). Used to define which keys are physical neighbours.
_KEY_ROWS = [
    ("`1234567890-=", "~!@#$%^&*()_+", 0.5, 0),
    ("qwertyuiop[]\\", "QWERTYUIOP{}|", 2.0, 1),
    ("asdfghjkl;'", 'ASDFGHJKL:"', 2.25, 2),
    ("zxcvbnm,./", "ZXCVBNM<>?", 2.75, 3),
]
_EXTRA_KEYS = {"⌫": (14.0, 0), "⏎": (13.875, 2)}  # backspace, enter


def keyboard_neighbor_matrix(radius: float = 1.3) -> torch.Tensor:
    """(num_classes, num_classes) row-stochastic matrix spreading each key's mass
    uniformly over its physical neighbours (centre distance <= radius key-widths),
    keeping the same shift state. Rows of keys without neighbours (blank, space,
    shift, ...) are all-zero, so they receive no smoothing."""
    cs = charset()
    pos: dict[str, tuple[float, float, bool]] = {}
    for plain, shifted, x0, row in _KEY_ROWS:
        for i, (p, s) in enumerate(zip(plain, shifted)):
            pos[p] = (x0 + i, row, False)
            pos[s] = (x0 + i, row, True)
    for ch, (x, row) in _EXTRA_KEYS.items():
        pos[ch] = (x, row, False)

    chars = {i: LabelData.from_labels([i]).text for i in range(cs.num_classes) if i != cs.null_class}
    M = torch.zeros(cs.num_classes, cs.num_classes)
    for i, ci in chars.items():
        if ci not in pos:
            continue
        xi, ri, si = pos[ci]
        for j, cj in chars.items():
            if j == i or cj not in pos:
                continue
            xj, rj, sj = pos[cj]
            if sj == si and ((xi - xj) ** 2 + (ri - rj) ** 2) ** 0.5 <= radius:
                M[i, j] = 1.0
    return M / M.sum(dim=1, keepdim=True).clamp(min=1.0)


# Touch-typing home column of each finger (0-3 left pinky..index, 4-7 right index..pinky),
# in the logical column grid where q/a/z/1 are column 0.
_HOME_COL = {0: 0, 1: 1, 2: 2, 3: 3, 4: 6, 5: 7, 6: 8, 7: 9}


def key_factors() -> dict[str, torch.Tensor]:
    """Describe every charset class that is a physical key by the motor action producing it.

    Returns index tensors over the key classes:
      classes: charset class ids that are keys (space, backspace, enter, shift, blank are not)
      finger:  0..7 (left pinky .. right pinky), from FINGER (unmapped keys -> right pinky)
      row:     0 number, 1 top, 2 home, 3 bottom
      reach:   0 inward (toward the other hand), 1 finger's home column,
               2 / 3 / 4 = one / two / three-or-more columns outward
      shift:   0 plain, 1 shifted (uppercase / shifted symbol)
    """
    cs = charset()
    lookup: dict[str, tuple[str, int, int, int]] = {}  # char -> (plain key, row, col, shift)
    for plain, shifted, _, row in _KEY_ROWS:
        for i, (p, s) in enumerate(zip(plain, shifted)):
            col = i - 1 if row == 0 else i  # number row is offset one key left of q
            lookup[p] = (p, row, col, 0)
            lookup[s] = (p, row, col, 1)
    out = {k: [] for k in ("classes", "finger", "row", "reach", "shift")}
    for i in range(cs.num_classes):
        if i == cs.null_class:
            continue
        ch = LabelData.from_labels([i]).text
        if ch not in lookup:
            continue
        plain, row, col, shift = lookup[ch]
        f = FINGER.get(plain, 7)
        d = col - _HOME_COL[f]
        inward = d if f <= 3 else -d
        reach = 0 if inward >= 1 else min(1 - inward, 4)  # 0 in, 1 home, 2/3/4 = 1/2/3+ out
        for k, v in zip(out, (i, f, row, reach, shift)):
            out[k].append(v)
    return {k: torch.tensor(v) for k, v in out.items()}


def finger_neighbor_matrix() -> torch.Tensor:
    """(num_classes, num_classes) row-stochastic matrix spreading each key's mass
    uniformly over the other keys typed by the same finger (FINGER map), keeping the
    same shift state. E.g. r -> {t, f, g, v, b, 4, 5}. Non-key classes get zero rows."""
    cs = charset()
    kf = key_factors()
    M = torch.zeros(cs.num_classes, cs.num_classes)
    keys, finger, shift = kf["classes"], kf["finger"], kf["shift"]
    same = (finger[:, None] == finger[None, :]) & (shift[:, None] == shift[None, :])
    same.fill_diagonal_(False)
    M[keys[:, None], keys[None, :]] = same.float()
    return M / M.sum(dim=1, keepdim=True).clamp(min=1.0)


class HandSplitEncoder(nn.Module):
    """Separate TDS encoder + output layer per wristband, each scoring only its own hand's keys.

    Input: (T, N, bands=2, num_features) from MultiBandRotationInvariantMLP, band 0 =
    emg_left, band 1 = emg_right. Left-hand keys (FINGER fingers 0-3) are scored only by
    the left path, right-hand keys (fingers 4-7, plus backspace / enter) only by the right
    path. Space, shift and the CTC blank can come from either hand, so they get the sum
    of both paths' logits. Returns (T', N, num_classes) logits.
    """

    LEFT, RIGHT, SHARED = 0, 1, 2

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int],
        kernel_width: int,
        dropout: float,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.paths = nn.ModuleList(
            nn.Sequential(
                nn.Dropout(dropout),
                TDSConvEncoder(num_features, block_channels, kernel_width),
                nn.Dropout(dropout),
                nn.Linear(num_features, num_classes),
            )
            for _ in range(2)
        )
        hand = self.hand_of_class(num_classes)
        mask = torch.stack([(hand == self.LEFT) | (hand == self.SHARED),
                            (hand == self.RIGHT) | (hand == self.SHARED)]).float()  # (2, C)
        self.register_buffer("hand_mask", mask, persistent=False)

    @classmethod
    def hand_of_class(cls, num_classes: int) -> torch.Tensor:
        cs = charset()
        hand = torch.full((num_classes,), cls.SHARED)  # blank, space, shift
        kf = key_factors()
        hand[kf["classes"]] = torch.where(kf["finger"] <= 3, cls.LEFT, cls.RIGHT)
        for i in range(num_classes):
            if i != cs.null_class and LabelData.from_labels([i]).text in ("⌫", "⏎"):
                hand[i] = cls.RIGHT  # right pinky, as in FINGER's default
        return hand

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left = self.paths[0](x[:, :, 0])
        right = self.paths[1](x[:, :, 1])
        return left * self.hand_mask[0] + right * self.hand_mask[1]


class FactorizedKeyHead(nn.Module):
    """Character output layer whose logits are built from shared motor factors.

    For a key class c:
        logit[c] = sum_f m[c, f] * u_f.h + u_row(c).h + u_reach(c).h + u_shift(c).h
                   + residual_scale * w_c.h
    where m is the class->finger map (one-hot from FINGER, or learnable around it).
    The row / reach / shift vectors are shared across all fingers: that sharing is the
    inductive bias (a plain softmax would be recovered with no sharing). The per-key
    residual w_c starts at zero and is scaled down so it only corrects what the
    structure cannot explain. Non-key classes (space, backspace, enter, shift, blank)
    keep ordinary independent output rows.
    """

    N_FINGER, N_ROW, N_REACH, N_SHIFT = 8, 4, 5, 2

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        residual_scale: float = 0.1,
        learn_finger_map: bool = False,
        finger_map_confidence: float = 0.9,
    ) -> None:
        super().__init__()
        kf = key_factors()
        keys = kf["classes"]
        is_key = torch.zeros(num_classes, dtype=torch.bool)
        is_key[keys] = True
        self.register_buffer("is_key", is_key, persistent=False)

        # Fixed class -> (row, reach, shift) membership, (C, 10)
        n_other = self.N_ROW + self.N_REACH + self.N_SHIFT
        A = torch.zeros(num_classes, n_other)
        A[keys, kf["row"]] = 1.0
        A[keys, self.N_ROW + kf["reach"]] = 1.0
        A[keys, self.N_ROW + self.N_REACH + kf["shift"]] = 1.0
        self.register_buffer("factor_map", A, persistent=False)

        F = torch.zeros(num_classes, self.N_FINGER)
        F[keys, kf["finger"]] = 1.0
        self.register_buffer("finger_prior", F, persistent=False)
        if learn_finger_map:
            # Learnable logits = log prior + delta; weight decay on delta pulls toward the prior.
            off = (1 - finger_map_confidence) / (self.N_FINGER - 1)
            self.register_buffer(
                "finger_log_prior",
                torch.where(F > 0, finger_map_confidence, off).log(),
                persistent=False,
            )
            self.finger_delta = nn.Parameter(torch.zeros(num_classes, self.N_FINGER))
        else:
            self.finger_delta = None

        self.factor = nn.Linear(in_features, self.N_FINGER + n_other)
        self.residual = nn.Linear(in_features, num_classes)
        with torch.no_grad():  # key residuals start at zero; non-keys keep default init
            self.residual.weight[is_key] = 0.0
            self.residual.bias[is_key] = 0.0
        scale = torch.where(is_key, torch.tensor(float(residual_scale)), torch.tensor(1.0))
        self.register_buffer("residual_gain", scale, persistent=False)

    def finger_map(self) -> torch.Tensor:
        """(C, 8) class -> finger weights (rows of non-key classes are zero)."""
        if self.finger_delta is None:
            return self.finger_prior
        m = (self.finger_log_prior + self.finger_delta).softmax(dim=-1)
        return m * self.is_key[:, None].to(m.dtype)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.factor(h)
        z_finger, z_other = z[..., : self.N_FINGER], z[..., self.N_FINGER :]
        structured = z_finger @ self.finger_map().T + z_other @ self.factor_map.T
        return structured + self.residual(h) * self.residual_gain

class WindowedEMGDataModule(pl.LightningDataModule):
    def __init__(
        self,
        window_length: int,
        padding: tuple[int, int],
        batch_size: int,
        num_workers: int,
        train_sessions: Sequence[Path],
        val_sessions: Sequence[Path],
        test_sessions: Sequence[Path],
        train_transform: Transform[np.ndarray, torch.Tensor],
        val_transform: Transform[np.ndarray, torch.Tensor],
        test_transform: Transform[np.ndarray, torch.Tensor],
    ) -> None:
        super().__init__()

        self.window_length = window_length
        self.padding = padding

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.train_sessions = train_sessions
        self.val_sessions = val_sessions
        self.test_sessions = test_sessions

        self.train_transform = train_transform
        self.val_transform = val_transform
        self.test_transform = test_transform

    def setup(self, stage: str | None = None) -> None:
        self.train_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.train_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=True,
                )
                for hdf5_path in self.train_sessions
            ]
        )
        self.val_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.val_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=False,
                )
                for hdf5_path in self.val_sessions
            ]
        )
        self.test_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.test_transform,
                    # Feed the entire session at once without windowing/padding
                    # at test time for more realism
                    window_length=None,
                    padding=(0, 0),
                    jitter=False,
                )
                for hdf5_path in self.test_sessions
            ]
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

    def test_dataloader(self) -> DataLoader:
        # Test dataset does not involve windowing and entire sessions are
        # fed at once. Limit batch size to 1 to fit within GPU memory and
        # avoid any influence of padding (while collating multiple batch items)
        # in test scores.
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )


class TDSConvCTCModule(pl.LightningModule):
    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        dropout: float = 0.0,
        aux_loss_weight: float = 0.8,
        finger_fusion_weight: float = 0.0,
        hand_fusion_weight: float = 0.0,
        fuse_blank: bool = False,
        neighbor_smoothing: float = 0.0,
        neighbor_radius: float = 1.3,
        neighbor_type: str = "physical",
        output_head: str = "linear",
        residual_scale: float = 0.1,
        learn_finger_map: bool = False,
        encoder: str = "stock",
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]

        # Model
        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        if encoder == "hand_split":
            # mlp_features[-1] is the per-hand width; ~528 matches the stock parameter count
            if aux_loss_weight > 0 or finger_fusion_weight or hand_fusion_weight or output_head != "linear":
                raise ValueError("encoder=hand_split supports neither aux heads, fusion nor factorized heads")
            self.model = nn.Sequential(
                SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
                MultiBandRotationInvariantMLP(
                    in_features=in_features, mlp_features=mlp_features, num_bands=self.NUM_BANDS
                ),  # (T, N, bands=2, mlp_features[-1])
                HandSplitEncoder(
                    mlp_features[-1], block_channels, kernel_width, dropout, charset().num_classes
                ),  # (T, N, num_classes)
                nn.LogSoftmax(dim=-1),
            )
        elif encoder != "stock":
            raise ValueError(f"encoder must be 'stock' or 'hand_split', got {encoder!r}")
        else:
            self.model = nn.Sequential(
                # (T, N, bands=2, C=16, freq)
                SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
                # (T, N, bands=2, mlp_features[-1])
                MultiBandRotationInvariantMLP(
                    in_features=in_features,
                    mlp_features=mlp_features,
                    num_bands=self.NUM_BANDS,
                ),
                # (T, N, num_features)
                nn.Flatten(start_dim=2),
                nn.Dropout(dropout),
                TDSConvEncoder(
                    num_features=num_features,
                    block_channels=block_channels,
                    kernel_width=kernel_width,
                ),  # (T, N, num_classes)
                nn.Dropout(dropout),
                (
                    FactorizedKeyHead(
                        num_features,
                        charset().num_classes,
                        residual_scale=residual_scale,
                        learn_finger_map=learn_finger_map,
                    )
                    if output_head == "factorized"
                    else nn.Linear(num_features, charset().num_classes)
                ),
                nn.LogSoftmax(dim=-1),
            )

        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)
        if neighbor_type == "physical":
            neighbor_matrix = keyboard_neighbor_matrix(neighbor_radius)
        elif neighbor_type == "finger":
            neighbor_matrix = finger_neighbor_matrix()
        else:
            raise ValueError(f"neighbor_type must be 'physical' or 'finger', got {neighbor_type!r}")
        self.register_buffer("neighbor_matrix", neighbor_matrix, persistent=False)

        cs = charset()
        finger_of = []
        for i in range(cs.num_classes):
            if i == cs.null_class:
                finger_of.append(9)                                  # aux blank
            else:
                ch = LabelData.from_labels([i]).text.lower()         # verify .text in data.py
                finger_of.append(FINGER.get(ch, 7))                  # ⌫, ⏎, etc. -> right pinky
        self.register_buffer("finger_of", torch.tensor(finger_of))
        self.register_buffer("hand_of_finger", torch.tensor([0,0,0,0,1,1,1,1,2,3]))  # L,R,thumb, blank=3

        self.finger_head = nn.Sequential(nn.Linear(num_features, 10), nn.LogSoftmax(dim=-1))
        self.hand_head = nn.Sequential(nn.Linear(num_features, 4), nn.LogSoftmax(dim=-1))
        self.finger_ctc = nn.CTCLoss(blank=9)
        self.hand_ctc = nn.CTCLoss(blank=3)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Remap checkpoints from the stock (pre-dropout) layout.

        Stock emg2qwerty: model = [Norm, MLP, Flatten, TDSEncoder, Linear, LogSoftmax], so the
        encoder is model.3 and the output layer model.4. Adding the two nn.Dropout layers moved
        them to model.4 and model.6; without this remap a non-strict load silently leaves them
        randomly initialised."""
        sd = checkpoint["state_dict"]
        legacy = any(k.startswith("model.3.tds_conv_blocks") for k in sd) and "model.4.weight" in sd
        if not legacy:
            return
        remapped = {}
        for k, v in sd.items():
            if k.startswith("model.3."):
                k = "model.4." + k[len("model.3."):]
            elif k.startswith("model.4."):
                k = "model.6." + k[len("model.4."):]
            remapped[k] = v
        checkpoint["state_dict"] = remapped

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], *args, **kwargs
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)  # batch_size
        
        if self.hparams.get("encoder", "stock") == "hand_split":
            features = None  # no single shared feature tensor; aux heads/fusion are disabled
            emissions = self.model(inputs)
        else:
            features = self.model[:-2](inputs)      # encoder output, (T', N, num_features)
            emissions = self.model[-2:](features)   # Linear (or factorized head) + LogSoftmax

        # Shrink input lengths by an amount equivalent to the conv encoder's
        # temporal receptive field to compute output activation lengths for CTCLoss.
        # NOTE: This assumes the encoder doesn't perform any temporal downsampling
        # such as by striding.
        T_diff = inputs.shape[0] - emissions.shape[0]
        emission_lengths = input_lengths - T_diff

        loss = self.ctc_loss(
            log_probs=emissions,  # (T, N, num_classes)
            targets=targets.transpose(0, 1),  # (T, N) -> (N, T)
            input_lengths=emission_lengths,  # (N,)
            target_lengths=target_lengths,  # (N,)
        )

        eps = self.hparams.get("neighbor_smoothing", 0.0)
        if eps > 0 and phase == "train":  # training-only regulariser (eval runs under inference_mode)
            smooth = self.neighbor_smoothing_loss(emissions, targets, emission_lengths, target_lengths)
            self.log(f"{phase}/ctc_loss", loss, batch_size=N, sync_dist=True)
            self.log(f"{phase}/smooth_loss", smooth, batch_size=N, sync_dist=True)
            loss = (1 - eps) * loss + eps * smooth

        if self.hparams.aux_loss_weight > 0:
            finger_targets = self.finger_of[targets.long().clamp(min=0)]
            hand_targets = self.hand_of_finger[finger_targets]
            aux = self.finger_ctc(self.finger_head(features), finger_targets.transpose(0, 1),
                                  emission_lengths, target_lengths) \
                + self.hand_ctc(self.hand_head(features), hand_targets.transpose(0, 1),
                                emission_lengths, target_lengths)
            self.log(f"{phase}/aux_loss", aux, batch_size=N, sync_dist=True)
            loss = loss + self.hparams.aux_loss_weight * aux

        # Decode emissions, optionally fused with the finger/hand head posteriors
        # (decode-time prior; does not affect the training loss)
        decode_emissions = emissions if phase == "train" else self.fuse_emissions(emissions, features)
        predictions = self.decoder.decode_batch(
            emissions=decode_emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        # Update metrics
        metrics = self.metrics[f"{phase}_metrics"]
        targets = targets.detach().cpu().numpy()
        target_lengths = target_lengths.detach().cpu().numpy()
        for i in range(N):
            # Unpad targets (T, N) for batch entry
            target = LabelData.from_labels(targets[: target_lengths[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss

    def ctc_alignment(
        self,
        emissions: torch.Tensor,
        targets: torch.Tensor,
        emission_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Soft CTC alignment gamma[t, n, c] = P(frame t emits class c | x, y), (T, N, C).

        PyTorch's CTC backward treats log_probs as log-softmax outputs and returns
        d(-log p(y|x)) / d(log_probs) = softmax - gamma, so gamma = exp(lp) - grad.
        Frames past emission_lengths and samples with infeasible alignments are zeroed.
        """
        with torch.enable_grad():
            lp = emissions.detach().float().requires_grad_(True)
            nll = nn.functional.ctc_loss(
                lp, targets.transpose(0, 1), emission_lengths, target_lengths,
                blank=charset().null_class, reduction="none", zero_infinity=False,
            )
            valid = torch.isfinite(nll)
            (grad,) = torch.autograd.grad(nll[valid].sum(), lp)
        gamma = (lp.detach().exp() - grad).clamp(min=0.0)
        T = emissions.shape[0]
        frame_mask = torch.arange(T, device=gamma.device)[:, None] < emission_lengths[None, :]
        return gamma * (frame_mask & valid[None, :]).unsqueeze(-1).to(gamma.dtype)

    def neighbor_smoothing_loss(
        self,
        emissions: torch.Tensor,
        targets: torch.Tensor,
        emission_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Keyboard-neighbour label smoothing for CTC: cross-entropy between each
        frame's posterior and the CTC-aligned key's physical neighbours. Normalised
        like nn.CTCLoss(reduction='mean'): per-sample sum / target length, batch mean."""
        gamma = self.ctc_alignment(emissions, targets, emission_lengths, target_lengths)
        q = gamma @ self.neighbor_matrix  # (T, N, C): neighbour mass per frame
        per_sample = -(q * emissions).sum(dim=(0, 2))  # (N,)
        return (per_sample / target_lengths.clamp(min=1)).mean()

    def fuse_emissions(self, emissions: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """Frame-level product of experts between the char head and the aux heads:
        log p'(c|t) = log p_char(c|t) + a*log p_finger(finger(c)|t) + b*log p_hand(hand(c)|t) - log Z_t
        """
        a = self.hparams.get("finger_fusion_weight", 0.0)
        b = self.hparams.get("hand_fusion_weight", 0.0)
        if a == 0 and b == 0:
            return emissions
        finger_lp = self.finger_head(features)  # (T, N, 10)
        hand_lp = self.hand_head(features)  # (T, N, 4)
        prior = (
            a * finger_lp[..., self.finger_of]
            + b * hand_lp[..., self.hand_of_finger[self.finger_of]]
        )  # (T, N, num_classes)
        if not self.hparams.get("fuse_blank", False):
            prior[..., charset().null_class] = 0.0
        return (emissions + prior).log_softmax(dim=-1)

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()

    def training_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("train", *args, **kwargs)

    def validation_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("val", *args, **kwargs)

    def test_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("test", *args, **kwargs)

    def on_train_epoch_end(self) -> None:
        self._epoch_end("train")

    def on_validation_epoch_end(self) -> None:
        self._epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end("test")

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.hparams.optimizer,
            lr_scheduler_config=self.hparams.lr_scheduler,
        )
