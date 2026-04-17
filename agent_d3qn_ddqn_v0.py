"""Agent """

from __future__ import annotations
from typing import Optional
from collections import deque
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
ANGLE_CHANGES = [45.0, 22.5, 0.0, -22.5, -45.0]
NUM_ACTIONS = 5
OBS_DIM = 18
STUCK_SCALE = 100.0
MEMORY_STEPS = 5
STUCK_PRED_THRESHOLD = 0.6
STUCK_PRED_PENALTY = 200.0
STUCK_DECAY = 0.65


def scale_obs(obs):
    o = obs.copy()
    o[17] = o[17] * STUCK_SCALE
    return o.astype(np.float32)


class StuckActionGRU(nn.Module):
    def __init__(self, n_actions=NUM_ACTIONS, gru_hidden=32):
        super().__init__()
        self.gru = nn.GRU(input_size=1 + n_actions, hidden_size=gru_hidden,
                          batch_first=True)
        self.gru_hidden = gru_hidden

    def forward(self, stuck_seq_scaled, action_seq):
        B, T = stuck_seq_scaled.shape
        action_oh = F.one_hot(action_seq.long(), NUM_ACTIONS).float()
        gru_input = torch.cat([stuck_seq_scaled.unsqueeze(-1), action_oh], dim=-1)
        _, h_n = self.gru(gru_input)
        return h_n.squeeze(0)


class StuckPredictor(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, n_actions=NUM_ACTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + n_actions, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, obs_scaled, action_onehot):
        return self.net(torch.cat([obs_scaled, action_onehot], dim=-1)).squeeze(-1)

    def predict_all_actions(self, obs_scaled):
        B = obs_scaled.shape[0]
        probs = []
        for a in range(NUM_ACTIONS):
            ah = torch.zeros(B, NUM_ACTIONS, device=obs_scaled.device)
            ah[:, a] = 1.0
            probs.append(torch.sigmoid(self.forward(obs_scaled, ah)))
        return torch.stack(probs, dim=1)


class PhaseClassifier(nn.Module):
    def __init__(self, obs_dim=OBS_DIM):
        super().__init__()
        self.sensor_embed = nn.Linear(obs_dim - 1, 32)
        self.memory = StuckActionGRU(gru_hidden=16)
        self.classifier = nn.Sequential(
            nn.Linear(32 + 16, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, obs_scaled, sh, ah):
        feat = F.relu(self.sensor_embed(obs_scaled[:, :17]))
        mem = self.memory(sh, ah)
        return self.classifier(torch.cat([feat, mem], dim=-1)).squeeze(-1)

    def predict(self, obs_scaled, sh, ah):
        return torch.sigmoid(self.forward(obs_scaled, sh, ah)) > 0.5


class FindDuelingDQN(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, n_actions=NUM_ACTIONS, hidden=64,
                 gru_hidden=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim - 1, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU())
        self.memory = StuckActionGRU(n_actions=n_actions, gru_hidden=gru_hidden)
        c = hidden + gru_hidden
        self.value_head = nn.Sequential(nn.Linear(c, 32), nn.ReLU(), nn.Linear(32, 1))
        self.adv_head = nn.Sequential(nn.Linear(c, 32), nn.ReLU(), nn.Linear(32, n_actions))
        self.stuck_pathway = nn.Sequential(
            nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, n_actions))

    def forward(self, obs, sh, ah):
        sensors = obs[:, :17]
        stuck = obs[:, 17:18] / STUCK_SCALE
        feat = self.encoder(sensors)
        mem = self.memory(sh, ah)
        combined = torch.cat([feat, mem], dim=-1)
        V = self.value_head(combined)
        A = self.adv_head(combined)
        Q = V + (A - A.mean(dim=1, keepdim=True))
        return Q * torch.sigmoid(self.stuck_pathway(stuck))


class PushDDQN(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, n_actions=NUM_ACTIONS, hidden=32,
                 gru_hidden=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim - 1, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU())
        self.memory = StuckActionGRU(n_actions=n_actions, gru_hidden=gru_hidden)
        c = hidden + gru_hidden
        self.q_head = nn.Sequential(nn.Linear(c, 32), nn.ReLU(), nn.Linear(32, n_actions))
        self.stuck_pathway = nn.Sequential(
            nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, n_actions))

    def forward(self, obs, sh, ah):
        sensors = obs[:, :17]
        stuck = obs[:, 17:18] / STUCK_SCALE
        feat = self.encoder(sensors)
        mem = self.memory(sh, ah)
        combined = torch.cat([feat, mem], dim=-1)
        Q = self.q_head(combined)
        return Q * torch.sigmoid(self.stuck_pathway(stuck))


class DecayingSuppression:
    def __init__(self):
        self.suppression = np.zeros(NUM_ACTIONS, dtype=np.float64)

    def update(self, stuck_probs):
        for a in range(NUM_ACTIONS):
            if stuck_probs[a] > STUCK_PRED_THRESHOLD:
                self.suppression[a] = max(self.suppression[a], STUCK_PRED_PENALTY)
        current = self.suppression.copy()
        self.suppression *= STUCK_DECAY
        return current

    def reset(self):
        self.suppression[:] = 0.0


# Agent state
_q_find: Optional[FindDuelingDQN] = None
_q_push: Optional[PushDDQN] = None
_classifier: Optional[PhaseClassifier] = None
_predictor: Optional[StuckPredictor] = None
_stuck_hist: Optional[deque] = None
_action_hist: Optional[deque] = None
_suppression: Optional[DecayingSuppression] = None
_last_action: Optional[int] = None
_repeat_count: int = 0
_step_count: int = 0
_phase_latched: bool = False
_MAX_REPEAT = 2
_CLOSE_Q_DELTA = 0.05


def _load_once():
    global _q_find, _q_push, _classifier, _predictor
    if _q_find is not None:
        return
    wpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ckpt_ep1000.pth")
    ckpt = torch.load(wpath, map_location="cpu", weights_only=True)
    hf, hp = ckpt.get('hidden_find', 64), ckpt.get('hidden_push', 32)
    gf, gp = ckpt.get('gru_find', 32), ckpt.get('gru_push', 16)
    _q_find = FindDuelingDQN(hidden=hf, gru_hidden=gf)
    _q_find.load_state_dict(ckpt['q_find']); _q_find.eval()
    _q_push = PushDDQN(hidden=hp, gru_hidden=gp)
    _q_push.load_state_dict(ckpt['q_push']); _q_push.eval()
    _classifier = PhaseClassifier()
    _classifier.load_state_dict(ckpt['classifier']); _classifier.eval()
    _predictor = StuckPredictor()
    _predictor.load_state_dict(ckpt['predictor']); _predictor.eval()


def _reset():
    global _stuck_hist, _action_hist, _suppression, _last_action
    global _repeat_count, _step_count, _phase_latched
    _stuck_hist = deque([0.0] * MEMORY_STEPS, maxlen=MEMORY_STEPS)
    _action_hist = deque([2] * MEMORY_STEPS, maxlen=MEMORY_STEPS)
    _suppression = DecayingSuppression()
    _last_action = None
    _repeat_count = 0
    _step_count = 0
    _phase_latched = False


@torch.no_grad()
def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _stuck_hist, _action_hist, _suppression, _last_action
    global _repeat_count, _step_count, _phase_latched

    _load_once()
    _step_count += 1
    if _step_count % 2000 == 1:
        _reset()
    if _stuck_hist is None:
        _reset()

    obs_scaled = scale_obs(obs)
    sh = np.array(list(_stuck_hist), dtype=np.float32)
    ah = np.array(list(_action_hist), dtype=np.int64)
    obs_t = torch.from_numpy(obs_scaled).unsqueeze(0)
    sh_t = torch.tensor(sh, dtype=torch.float32).unsqueeze(0)
    ah_t = torch.tensor(ah, dtype=torch.long).unsqueeze(0)

    # Phase classifier
    if not _phase_latched:
        if _classifier.predict(obs_t, sh_t, ah_t).item():
            _phase_latched = True

    # Q-values
    q_net = _q_push if _phase_latched else _q_find
    qs = q_net(obs_t, sh_t, ah_t).squeeze(0).numpy()

    # Stuck predictor 
    stuck_probs = _predictor.predict_all_actions(obs_t).squeeze(0).numpy()
    sup = _suppression.update(stuck_probs)
    qs = qs - sup

    if obs[17] == 1:
        qs[2] = -float('inf')

    best = int(np.argmax(qs))

    # Tie breaking
    if _last_action is not None:
        valid_q = qs[qs > -float('inf')]
        gap = (float(np.sort(valid_q)[-1]) - float(np.sort(valid_q)[-2])) \
            if len(valid_q) >= 2 else 999.0
        if gap < _CLOSE_Q_DELTA:
            if _repeat_count < _MAX_REPEAT:
                if _last_action != 2 or obs[17] == 0:
                    best = _last_action
                _repeat_count += 1
            else:
                _repeat_count = 0
        else:
            _repeat_count = 0

    _stuck_hist.append(float(obs[17]) * STUCK_SCALE)
    _action_hist.append(best)
    _last_action = best
    return ACTIONS[best]