"""Agent for OBELIX evaluation using trained D3QN+PER weights.

"""

from __future__ import annotations
from typing import Optional
import os
import numpy as np
import torch
import torch.nn as nn

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]


class DuelingDQN(nn.Module):
    def __init__(self, in_dim: int = 18, n_actions: int = 5, hidden: int = 64):
        super().__init__()
        self.encoder    = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(),
            nn.Linear(32, 1)
        )
        self.adv_head   = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(),
            nn.Linear(32, n_actions)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        V    = self.value_head(feat)
        A    = self.adv_head(feat)
        return V + (A - A.mean(dim=1, keepdim=True))


_model:        Optional[DuelingDQN] = None
_last_action:  Optional[int]        = None
_repeat_count: int = 0
_step_count:   int = 0
_MAX_REPEAT    = 2
_CLOSE_Q_DELTA = 0.05


def _load_once() -> None:
    global _model
    if _model is not None:
        return
    wpath = os.path.join(os.path.dirname(__file__), "weights.pth")
    if not os.path.exists(wpath):
        raise FileNotFoundError("weights.pth not found.")
    m = DuelingDQN()
    m.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True))
    m.eval()
    _model = m


@torch.no_grad()
def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _last_action, _repeat_count, _step_count

    _load_once()

    _step_count += 1
    if _step_count % 1000 == 1:
        _last_action  = None
        _repeat_count = 0

    q_vals = _model(torch.tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
    best   = int(np.argmax(q_vals))

    if _last_action is not None:
        order = np.argsort(-q_vals)
        if (float(q_vals[order[0]]) - float(q_vals[order[1]])) < _CLOSE_Q_DELTA:
            if _repeat_count < _MAX_REPEAT:
                best = _last_action
                _repeat_count += 1
            else:
                _repeat_count = 0
        else:
            _repeat_count = 0

    _last_action = best
    return ACTIONS[best]