"""Dual Phase v3 — Decaying Stuck Suppression + Angle Logging.

Changes from v2:
  - StuckPredictor sees sensors(17) + stuck_flag — predicts future stuck
  - Prediction persists with decay: suppression[a] *= decay each step
  - Facing angle tracked and logged per checkpoint (avg angle at stuck events)
  - Hyperparameters tuned for this specific problem

Four networks:
  1. Q_find (D3QN): sensor navigation to find box
  2. Q_push (DDQN): FW-biased, turn on stuck, push to boundary
  3. PhaseClassifier: predicts push phase from obs+history
  4. StuckPredictor: predicts P(stuck|sensors,stuck_flag,action)
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import random
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
ANGLE_CHANGES = [45.0, 22.5, 0.0, -22.5, -45.0]  
NUM_ACTIONS = len(ACTIONS)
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


# GRU Memory — scaled stuck, longer history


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
    """Predicts P(stuck at t+1 | obs_t, action).
    Sees all 18 obs dims including stuck flag. The stuck flag helps
    (if currently stuck, FW is definitely stuck again), but the sensors
    are the main signal for predicting NEW stuck events."""

    def __init__(self, obs_dim=OBS_DIM, n_actions=NUM_ACTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + n_actions, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, obs_scaled, action_onehot):
        x = torch.cat([obs_scaled, action_onehot], dim=-1)
        return self.net(x).squeeze(-1)

    def predict_all_actions(self, obs_scaled):
        B = obs_scaled.shape[0]
        probs = []
        for a in range(NUM_ACTIONS):
            ah = torch.zeros(B, NUM_ACTIONS, device=obs_scaled.device)
            ah[:, a] = 1.0
            logit = self.forward(obs_scaled, ah)
            probs.append(torch.sigmoid(logit))
        return torch.stack(probs, dim=1)



class PhaseClassifier(nn.Module):
    def __init__(self, obs_dim=OBS_DIM):
        super().__init__()
        self.sensor_embed = nn.Linear(obs_dim - 1, 32)
        self.memory = StuckActionGRU(gru_hidden=16)
        self.classifier = nn.Sequential(
            nn.Linear(32 + 16, 16), nn.ReLU(), nn.Linear(16, 1),
        )

    def forward(self, obs_scaled, stuck_hist_scaled, action_hist):
        sensors = obs_scaled[:, :17]
        feat = F.relu(self.sensor_embed(sensors))
        mem = self.memory(stuck_hist_scaled, action_hist)
        return self.classifier(torch.cat([feat, mem], dim=-1)).squeeze(-1)

    def predict(self, obs_scaled, stuck_hist_scaled, action_hist):
        return torch.sigmoid(self.forward(obs_scaled, stuck_hist_scaled,
                                          action_hist)) > 0.5



class FindDuelingDQN(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, n_actions=NUM_ACTIONS, hidden=64,
                 gru_hidden=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim - 1, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.memory = StuckActionGRU(n_actions=n_actions, gru_hidden=gru_hidden)
        combined = hidden + gru_hidden
        self.value_head = nn.Sequential(
            nn.Linear(combined, 32), nn.ReLU(), nn.Linear(32, 1),
        )
        self.adv_head = nn.Sequential(
            nn.Linear(combined, 32), nn.ReLU(), nn.Linear(32, n_actions),
        )
        self.stuck_pathway = nn.Sequential(
            nn.Linear(1, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, obs, stuck_seq_scaled, action_seq):
        sensors = obs[:, :17]
        stuck_current = obs[:, 17:18] / STUCK_SCALE
        feat = self.encoder(sensors)
        mem = self.memory(stuck_seq_scaled, action_seq)
        combined = torch.cat([feat, mem], dim=-1)
        V = self.value_head(combined)
        A = self.adv_head(combined)
        Q = V + (A - A.mean(dim=1, keepdim=True))
        gate = torch.sigmoid(self.stuck_pathway(stuck_current))
        Q = Q * gate
        return Q



class PushDDQN(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, n_actions=NUM_ACTIONS, hidden=32,
                 gru_hidden=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim - 1, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.memory = StuckActionGRU(n_actions=n_actions, gru_hidden=gru_hidden)
        combined = hidden + gru_hidden
        self.q_head = nn.Sequential(
            nn.Linear(combined, 32), nn.ReLU(), nn.Linear(32, n_actions),
        )
        self.stuck_pathway = nn.Sequential(
            nn.Linear(1, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, obs, stuck_seq_scaled, action_seq):
        sensors = obs[:, :17]
        stuck_current = obs[:, 17:18] / STUCK_SCALE
        feat = self.encoder(sensors)
        mem = self.memory(stuck_seq_scaled, action_seq)
        combined = torch.cat([feat, mem], dim=-1)
        Q = self.q_head(combined)
        gate = torch.sigmoid(self.stuck_pathway(stuck_current))
        Q = Q * gate
        return Q



# Transition + PER + SuccessBuffer 


@dataclass
class Transition:
    s: np.ndarray
    a: int
    r: float
    r_raw: float
    s2: np.ndarray
    done: bool
    mc_return: float
    phase: int
    is_success: bool
    is_stuck: bool
    stuck_hist: np.ndarray
    action_hist: np.ndarray
    stuck_hist2: np.ndarray
    action_hist2: np.ndarray


class SumTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data = [None] * capacity
        self.ptr = 0
        self.size = 0

    def _propagate(self, idx, delta):
        p = (idx - 1) // 2
        self.tree[p] += delta
        if p != 0:
            self._propagate(p, delta)

    def update(self, idx, prio):
        delta = prio - self.tree[idx]
        self.tree[idx] = prio
        self._propagate(idx, delta)

    def add(self, prio, data):
        leaf = self.ptr + self.capacity - 1
        self.data[self.ptr] = data
        self.update(leaf, prio)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _retrieve(self, idx, s):
        l, r = 2 * idx + 1, 2 * idx + 2
        if l >= len(self.tree):
            return idx
        return self._retrieve(l, s) if s <= self.tree[l] \
            else self._retrieve(r, s - self.tree[l])

    def sample(self, s):
        leaf = self._retrieve(0, s)
        return leaf, self.tree[leaf], self.data[leaf - self.capacity + 1]

    @property
    def total(self):
        return float(self.tree[0])

    def __len__(self):
        return self.size


class PER:
    def __init__(self, cap, alpha=0.7, beta=0.4, beta_steps=300000,
                 eps=1e-6, push_mult=3.0, success_mult=50.0, stuck_mult=20.0):
        self.tree = SumTree(cap)
        self.alpha = alpha
        self.beta_start = beta
        self.beta_steps = beta_steps
        self.eps = eps
        self.max_prio = 1.0
        self.push_mult = push_mult
        self.success_mult = success_mult
        self.stuck_mult = stuck_mult

    def _priority(self, t, td=None):
        prio = ((abs(td) if td else self.max_prio) + self.eps) ** self.alpha
        if t.is_stuck:
            prio *= self.stuck_mult
        if t.phase == 1:
            prio *= self.push_mult
        if t.is_success:
            prio *= self.success_mult
        return prio

    def add(self, t):
        self.tree.add(self._priority(t), t)

    def sample(self, batch, step):
        if self.tree.size < batch:
            return None
        beta = min(1.0, self.beta_start +
                   step * (1.0 - self.beta_start) / self.beta_steps)
        segment = self.tree.total / batch
        idxs, prios, trans = [], [], []
        for i in range(batch):
            s = random.uniform(segment * i, segment * (i + 1))
            idx, prio, t = self.tree.sample(s)
            if t is None:
                continue
            idxs.append(idx)
            prios.append(prio)
            trans.append(t)
        while len(trans) < batch:
            s = random.uniform(0, self.tree.total)
            idx, prio, t = self.tree.sample(s)
            if t is not None:
                idxs.append(idx)
                prios.append(prio)
                trans.append(t)
        probs = np.clip(np.array(prios, np.float64) / self.tree.total, 1e-8, None)
        ws = (len(self.tree) * probs) ** (-beta)
        ws /= ws.max()
        return trans, idxs, ws.astype(np.float32)

    def update_priorities(self, idxs, td_errors):
        for idx, err in zip(idxs, td_errors):
            t = self.tree.data[(idx - self.tree.capacity + 1) % self.tree.capacity]
            if t is not None:
                prio = self._priority(t, td=float(err))
            else:
                prio = (abs(float(err)) + self.eps) ** self.alpha
            self.max_prio = max(self.max_prio, prio)
            self.tree.update(idx, prio)

    def __len__(self):
        return self.tree.size


class SuccessBuffer:
    def __init__(self, capacity=5000):
        self.buf = deque(maxlen=capacity)

    def add_episode(self, transitions):
        for t in transitions:
            self.buf.append(t)

    def sample(self, batch):
        if len(self.buf) < batch:
            return None
        indices = np.random.choice(len(self.buf), size=batch, replace=False)
        return [self.buf[i] for i in indices]

    def __len__(self):
        return len(self.buf)


# Rewards


def backward_propagate_success(raw_rewards, is_stuck_flags, is_success,
                                success_decay=0.995):
    if not is_success:
        return raw_rewards.copy()
    modified = raw_rewards.copy()
    bonus = 200.0
    for t in reversed(range(len(modified))):
        if not is_stuck_flags[t]:
            modified[t] += bonus
        bonus *= success_decay
        if bonus < 0.1:
            break
    return modified


def compute_mc_returns(rewards, gamma=0.99):
    T = len(rewards)
    returns = np.zeros(T, dtype=np.float32)
    G = 0.0
    for t in reversed(range(T)):
        G = rewards[t] + gamma * G
        returns[t] = G
    return returns



# Training


def focal_td_loss(pred, target, is_weights, focal_gamma=2.0):
    td_err = (pred - target).detach().abs()
    max_td = td_err.max().clamp(min=1.0)
    focal_w = ((td_err / max_td) + 0.01) ** focal_gamma
    base_loss = F.smooth_l1_loss(pred, target, reduction='none')
    return (is_weights * focal_w * base_loss).mean()


def train_step(q_net, tgt_net, optimizer, replay, success_buf, device,
               batch_size, gamma, step, mc_weight, success_sample_ratio,
               focal_gamma):
    result = replay.sample(batch_size, step)
    if result is None:
        return 0.0
    trans, idxs, is_weights = result
    if success_buf and len(success_buf) >= 16:
        suc = success_buf.sample(max(1, int(batch_size * success_sample_ratio)))
        if suc:
            trans = trans + suc

    s = torch.tensor(np.stack([t.s for t in trans]), dtype=torch.float32, device=device)
    a = torch.tensor([t.a for t in trans], dtype=torch.long, device=device)
    r = torch.tensor([t.r for t in trans], dtype=torch.float32, device=device)
    s2 = torch.tensor(np.stack([t.s2 for t in trans]), dtype=torch.float32, device=device)
    d = torch.tensor([float(t.done) for t in trans], dtype=torch.float32, device=device)
    mc = torch.tensor([t.mc_return for t in trans], dtype=torch.float32, device=device)
    sh = torch.tensor(np.stack([t.stuck_hist for t in trans]), dtype=torch.float32, device=device)
    ah = torch.tensor(np.stack([t.action_hist for t in trans]), dtype=torch.long, device=device)
    sh2 = torch.tensor(np.stack([t.stuck_hist2 for t in trans]), dtype=torch.float32, device=device)
    ah2 = torch.tensor(np.stack([t.action_hist2 for t in trans]), dtype=torch.long, device=device)

    ws = np.ones(len(trans), dtype=np.float32)
    ws[:len(is_weights)] = is_weights
    ws_t = torch.tensor(ws, dtype=torch.float32, device=device)

    with torch.no_grad():
        next_a = torch.argmax(q_net(s2, sh2, ah2), dim=1)
        next_val = tgt_net(s2, sh2, ah2).gather(1, next_a.unsqueeze(1)).squeeze(1)
        td_target = r + gamma * (1.0 - d) * next_val

    pred = q_net(s, sh, ah).gather(1, a.unsqueeze(1)).squeeze(1)
    td_loss = focal_td_loss(pred, td_target, ws_t, focal_gamma)
    mc_loss = (ws_t * F.smooth_l1_loss(pred, mc, reduction='none')).mean()
    loss = (1.0 - mc_weight) * td_loss + mc_weight * mc_loss

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q_net.parameters(), 5.0)
    optimizer.step()

    td_errors = (pred[:len(idxs)] - td_target[:len(idxs)]).detach().cpu().numpy()
    replay.update_priorities(idxs, td_errors)
    return loss.item()


def clone_from_success(q_net, optimizer, success_buf, device, batch_size=128):
    if len(success_buf) < batch_size:
        return
    trans = success_buf.sample(batch_size)
    if not trans:
        return
    s = torch.tensor(np.stack([t.s for t in trans]), dtype=torch.float32, device=device)
    a = torch.tensor([t.a for t in trans], dtype=torch.long, device=device)
    sh = torch.tensor(np.stack([t.stuck_hist for t in trans]), dtype=torch.float32, device=device)
    ah = torch.tensor(np.stack([t.action_hist for t in trans]), dtype=torch.long, device=device)
    loss = F.cross_entropy(q_net(s, sh, ah), a)
    optimizer.zero_grad()
    (loss * 0.1).backward()
    nn.utils.clip_grad_norm_(q_net.parameters(), 5.0)
    optimizer.step()


def train_predictor(predictor, opt, data, device, batch_size=256):
    if len(data) < batch_size:
        return 0.0
    idx = np.random.choice(len(data), size=batch_size, replace=False)
    batch = [data[i] for i in idx]
    obs = torch.tensor(np.stack([b[0] for b in batch]), dtype=torch.float32, device=device)
    act = torch.tensor(np.stack([b[1] for b in batch]), dtype=torch.float32, device=device)
    lbl = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=device)
    logits = predictor(obs, act)
    loss = F.binary_cross_entropy_with_logits(logits, lbl)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()


def train_classifier(clf, opt, data, device, batch_size=256):
    if len(data) < batch_size:
        return 0.0
    idx = np.random.choice(len(data), size=batch_size, replace=False)
    batch = [data[i] for i in idx]
    obs = torch.tensor(np.stack([b[0] for b in batch]), dtype=torch.float32, device=device)
    sh = torch.tensor(np.stack([b[1] for b in batch]), dtype=torch.float32, device=device)
    ah = torch.tensor(np.stack([b[2] for b in batch]), dtype=torch.long, device=device)
    lbl = torch.tensor([b[3] for b in batch], dtype=torch.float32, device=device)
    loss = F.binary_cross_entropy_with_logits(clf(obs, sh, ah), lbl)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()



# Decaying suppression


class DecayingSuppression:
    def __init__(self, n_actions=NUM_ACTIONS, penalty=STUCK_PRED_PENALTY,
                 decay=STUCK_DECAY):
        self.suppression = np.zeros(n_actions, dtype=np.float64)
        self.penalty = penalty
        self.decay = decay

    def update(self, stuck_probs, threshold=STUCK_PRED_THRESHOLD):
        """Call each step with predictor outputs."""
        for a in range(len(self.suppression)):
            if stuck_probs[a] > threshold:
                self.suppression[a] = max(self.suppression[a], self.penalty)
        current = self.suppression.copy()
        self.suppression *= self.decay
        return current

    def reset(self):
        self.suppression[:] = 0.0



# Episode collection


def import_obelix(obelix_py):
    spec = importlib.util.spec_from_file_location("obelix_env", obelix_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX


@dataclass
class EpisodeStats:
    raw_return: float = 0.0
    shaped_return: float = 0.0
    attached: bool = False
    is_success: bool = False
    steps: int = 0
    stuck_count: int = 0
    clf_tp: int = 0
    clf_fp: int = 0
    clf_tn: int = 0
    clf_fn: int = 0
    pred_tp: int = 0
    pred_fp: int = 0
    pred_tn: int = 0
    pred_fn: int = 0
    # Angle tracking.
    stuck_angles: list = field(default_factory=list)
    final_angle: float = 0.0


def collect_and_store(
    env_cls, q_find, q_push, classifier, predictor, device,
    env_kwargs, seed, epsilon,
    replay_find, replay_push, success_buf_find, success_buf_push,
    clf_data, pred_data, gamma,
):
    env = env_cls(**env_kwargs, seed=seed)
    raw_obs = env.reset(seed=seed)

    stuck_history = deque([0.0] * MEMORY_STEPS, maxlen=MEMORY_STEPS)
    action_history = deque([2] * MEMORY_STEPS, maxlen=MEMORY_STEPS)
    suppression = DecayingSuppression()

    stats = EpisodeStats()
    done = False
    ep_data = []
    facing_angle = 0.0  

    while not done:
        obs = raw_obs
        is_push_env = bool(env.enable_push)
        phase = 1 if is_push_env else 0

        obs_scaled = scale_obs(obs)
        sh = np.array(list(stuck_history), dtype=np.float32)
        ah = np.array(list(action_history), dtype=np.int64)

        obs_t = torch.tensor(obs_scaled, dtype=torch.float32, device=device).unsqueeze(0)
        sh_t = torch.tensor(sh, dtype=torch.float32, device=device).unsqueeze(0)
        ah_t = torch.tensor(ah, dtype=torch.long, device=device).unsqueeze(0)

        with torch.no_grad():
            clf_pred = classifier.predict(obs_t, sh_t, ah_t).item()
        if clf_pred and is_push_env:
            stats.clf_tp += 1
        elif clf_pred and not is_push_env:
            stats.clf_fp += 1
        elif not clf_pred and not is_push_env:
            stats.clf_tn += 1
        else:
            stats.clf_fn += 1

        clf_data.append((obs_scaled.copy(), sh.copy(), ah.copy(), float(phase)))
        if len(clf_data) > 80000:
            clf_data.pop(0)

        # Get stuck predictions and apply decaying suppression.
        with torch.no_grad():
            stuck_probs = predictor.predict_all_actions(obs_t).squeeze(0).cpu().numpy()
        current_suppression = suppression.update(stuck_probs)

        # Action selection
        if random.random() < epsilon:
            action = random.choice(range(NUM_ACTIONS))

        else:
            q_net = q_push if is_push_env else q_find
            with torch.no_grad():
                qs = q_net(obs_t, sh_t, ah_t).squeeze(0).cpu().numpy()
            action = int(np.argmax(qs))

                
            
        facing_angle = (facing_angle + ANGLE_CHANGES[action]) % 360

        next_obs, raw_reward, done = env.step(ACTIONS[action], render=False)

        if bool(env.enable_push) and not stats.attached:
            stats.attached = True

        is_stuck = bool(next_obs[17])
        if is_stuck:
            stats.stuck_count += 1
            stats.stuck_angles.append(facing_angle)

        chosen_pred_stuck = stuck_probs[action] > 0.5
        if chosen_pred_stuck and is_stuck:
            stats.pred_tp += 1
        elif chosen_pred_stuck and not is_stuck:
            stats.pred_fp += 1
        elif not chosen_pred_stuck and not is_stuck:
            stats.pred_tn += 1
        else:
            stats.pred_fn += 1

        # Predictor training data
        act_oh_np = np.zeros(NUM_ACTIONS, dtype=np.float32)
        act_oh_np[action] = 1.0
        pred_data.append((obs_scaled.copy(), act_oh_np, float(is_stuck)))
        if len(pred_data) > 80000:
            pred_data.pop(0)

        ep_data.append({
            's': obs_scaled.copy(), 'a': action,
            'r_raw': float(raw_reward),
            's2': scale_obs(next_obs), 'done': done,
            'phase': phase, 'is_stuck': is_stuck,
            'stuck_hist': sh.copy(), 'action_hist': ah.copy(),
        })

        stuck_history.append(float(next_obs[17]) * STUCK_SCALE)
        action_history.append(action)
        raw_obs = next_obs
        stats.raw_return += float(raw_reward)
        stats.steps += 1

    stats.is_success = stats.raw_return > 1500
    stats.final_angle = facing_angle

    raw_rewards = np.array([d['r_raw'] for d in ep_data], dtype=np.float32)
    is_stuck_flags = [d['is_stuck'] for d in ep_data]
    shaped_rewards = backward_propagate_success(raw_rewards, is_stuck_flags,
                                                 stats.is_success)
    mc_returns = compute_mc_returns(shaped_rewards, gamma)
    stats.shaped_return = float(np.sum(shaped_rewards))

    find_trans, push_trans = [], []
    for i in range(len(ep_data)):
        d = ep_data[i]
        if i + 1 < len(ep_data):
            sh2 = ep_data[i + 1]['stuck_hist']
            ah2 = ep_data[i + 1]['action_hist']
        else:
            sh2 = np.append(d['stuck_hist'][1:], float(d['s2'][17]))
            ah2 = np.append(d['action_hist'][1:], d['a'])

        t = Transition(
            s=d['s'], a=d['a'], r=shaped_rewards[i], r_raw=raw_rewards[i],
            s2=d['s2'], done=d['done'],
            mc_return=mc_returns[i], phase=d['phase'],
            is_success=stats.is_success, is_stuck=d['is_stuck'],
            stuck_hist=d['stuck_hist'], action_hist=d['action_hist'],
            stuck_hist2=sh2.astype(np.float32), action_hist2=ah2.astype(np.int64),
        )
        if d['phase'] == 0:
            replay_find.add(t)
            find_trans.append(t)
        else:
            replay_push.add(t)
            push_trans.append(t)

    if stats.is_success:
        if find_trans:
            success_buf_find.add_episode(find_trans)
        if push_trans:
            success_buf_push.add_episode(push_trans)

    return stats



# Main


def main():
    ap = argparse.ArgumentParser(description="Dual Phase v3")
    ap.add_argument("--obelix_py", type=str, required=True)
    ap.add_argument("--out", type=str, default="weights.pth")
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--max_steps", type=int, default=2000)
    ap.add_argument("--difficulty", type=int, default=3)
    ap.add_argument("--wall_obstacles", action="store_true")
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)

    # Q-network learning rates
    ap.add_argument("--lr_find", type=float, default=3e-4,
                    help="Find D3QN learning rate")
    ap.add_argument("--lr_push", type=float, default=5e-4,
                    help="Push DDQN learning rate (higher=faster, simpler task)")
    ap.add_argument("--lr_clf", type=float, default=1e-3,
                    help="Phase classifier learning rate")
    ap.add_argument("--lr_pred", type=float, default=1e-3,
                    help="Stuck predictor learning rate")

    # Network sizes
    ap.add_argument("--hidden_find", type=int, default=64,
                    help="Find encoder hidden dim")
    ap.add_argument("--hidden_push", type=int, default=32,
                    help="Push encoder hidden dim (smaller=simpler task)")
    ap.add_argument("--gru_find", type=int, default=32,
                    help="Find GRU hidden dim")
    ap.add_argument("--gru_push", type=int, default=16,
                    help="Push GRU hidden dim")

    # Discount and batch
    ap.add_argument("--gamma", type=float, default=0.99,
                    help="Discount factor")
    ap.add_argument("--batch", type=int, default=256,
                    help="Training batch size")

    # Replay
    ap.add_argument("--replay_cap", type=int, default=150000,
                    help="Replay buffer capacity")
    ap.add_argument("--warmup", type=int, default=5000,
                    help="Steps before training starts")
    ap.add_argument("--target_sync", type=int, default=2000,
                    help="Steps between target net sync")

    # Exploration
    ap.add_argument("--eps_start", type=float, default=1.0,
                    help="Starting epsilon")
    ap.add_argument("--eps_end", type=float, default=0.05,
                    help="Final epsilon")
    ap.add_argument("--eps_decay_steps", type=int, default=3000000,
                    help="Steps over which epsilon decays (SLOW)")

    # PER multipliers
    ap.add_argument("--per_alpha", type=float, default=0.7,
                    help="PER priority exponent")
    ap.add_argument("--per_beta", type=float, default=0.4,
                    help="PER importance sampling start")
    ap.add_argument("--per_beta_steps", type=int, default=500000,
                    help="Steps to anneal beta to 1.0")
    ap.add_argument("--push_mult", type=float, default=3.0,
                    help="Push-phase transition priority boost")
    ap.add_argument("--success_mult", type=float, default=50.0,
                    help="Success transition priority boost")
    ap.add_argument("--stuck_mult", type=float, default=20.0,
                    help="Stuck transition priority boost")

    # Loss tuning
    ap.add_argument("--mc_weight", type=float, default=0.15,
                    help="MC return weight in loss (lower=more TD)")
    ap.add_argument("--success_sample_ratio", type=float, default=0.3,
                    help="Fraction of batch from success buffer")
    ap.add_argument("--focal_gamma", type=float, default=2.0,
                    help="Focal loss exponent")
    ap.add_argument("--clone_every", type=int, default=500,
                    help="Behavioral cloning interval (episodes)")

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--checkpoint_every", type=int, default=100)
    ap.add_argument("--checkpoint_dir", type=str, default=".")

    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    OBELIX = import_obelix(args.obelix_py)

    q_find = FindDuelingDQN(hidden=args.hidden_find, gru_hidden=args.gru_find).to(device)
    tgt_find = FindDuelingDQN(hidden=args.hidden_find, gru_hidden=args.gru_find).to(device)
    tgt_find.load_state_dict(q_find.state_dict())
    tgt_find.eval()

    q_push = PushDDQN(hidden=args.hidden_push, gru_hidden=args.gru_push).to(device)
    tgt_push = PushDDQN(hidden=args.hidden_push, gru_hidden=args.gru_push).to(device)
    tgt_push.load_state_dict(q_push.state_dict())
    tgt_push.eval()

    classifier = PhaseClassifier().to(device)
    predictor = StuckPredictor().to(device)
    clf_opt = optim.Adam(classifier.parameters(), lr=args.lr_clf)
    pred_opt = optim.Adam(predictor.parameters(), lr=args.lr_pred)
    opt_find = optim.Adam(q_find.parameters(), lr=args.lr_find)
    opt_push = optim.Adam(q_push.parameters(), lr=args.lr_push)

    clf_data, pred_data = [], []

    replay_find = PER(args.replay_cap, alpha=args.per_alpha, beta=args.per_beta,
                      beta_steps=args.per_beta_steps, push_mult=1.0,
                      success_mult=args.success_mult, stuck_mult=args.stuck_mult)
    replay_push = PER(args.replay_cap // 2, alpha=args.per_alpha, beta=args.per_beta,
                      beta_steps=args.per_beta_steps, push_mult=args.push_mult,
                      success_mult=args.success_mult, stuck_mult=args.stuck_mult)
    success_buf_find = SuccessBuffer(5000)
    success_buf_push = SuccessBuffer(5000)

    env_kwargs = dict(
        scaling_factor=args.scaling_factor, arena_size=args.arena_size,
        max_steps=args.max_steps, wall_obstacles=args.wall_obstacles,
        difficulty=args.difficulty, box_speed=args.box_speed,
    )

    global_step = 0
    attach_count, success_count = 0, 0
    best_success_rate = 0.0
    best_raw_mean = -float('inf')
    b_raw, b_shaped = [], []
    b_att, b_suc, b_stuck = 0, 0, 0
    b_clf = {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}
    b_pred = {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}
    b_stuck_angles = []

    def eps_by_step(t):
        if t >= args.eps_decay_steps:
            return args.eps_end
        return args.eps_start + (t / args.eps_decay_steps) * (args.eps_end - args.eps_start)

    fp = sum(p.numel() for p in q_find.parameters())
    pp = sum(p.numel() for p in q_push.parameters())
    print("=" * 120)
    print("Dual Phase v3 — Decaying Suppression + Angle Logging")
    print("=" * 120)
    print(f"  Find D3QN: {fp:,} | Push DDQN: {pp:,}")
    print(f"  Stuck: scale={STUCK_SCALE}x, gate=MULTIPLICATIVE, "
          f"pred_threshold={STUCK_PRED_THRESHOLD}, penalty={STUCK_PRED_PENALTY}, "
          f"decay={STUCK_DECAY}")
    print(f"  Memory: GRU {MEMORY_STEPS}-step history")
    print(f"  PER: stuck_mult={args.stuck_mult} push_mult={args.push_mult} "
          f"success_mult={args.success_mult}")
    print(f"  Eps: {args.eps_start}→{args.eps_end} over {args.eps_decay_steps} "
          f"(slow decay)")
    print(f"  MC_weight={args.mc_weight}, focal_gamma={args.focal_gamma}")
    print(f"  Angle tracking: logs avg stuck angle per checkpoint")
    print(f"  Env: diff={args.difficulty}, walls={args.wall_obstacles}")
    print("-" * 120)

    for ep in range(args.episodes):
        epsilon = eps_by_step(global_step)

        stats = collect_and_store(
            OBELIX, q_find, q_push, classifier, predictor, device,
            env_kwargs, seed=args.seed + ep, epsilon=epsilon,
            replay_find=replay_find, replay_push=replay_push,
            success_buf_find=success_buf_find,
            success_buf_push=success_buf_push,
            clf_data=clf_data, pred_data=pred_data, gamma=args.gamma,
        )

        global_step += stats.steps
        b_raw.append(stats.raw_return)
        b_shaped.append(stats.shaped_return)
        b_stuck += stats.stuck_count
        b_stuck_angles.extend(stats.stuck_angles)
        if stats.attached:
            b_att += 1
            attach_count += 1
        if stats.is_success:
            b_suc += 1
            success_count += 1
        for k in ['tp', 'fp', 'tn', 'fn']:
            b_clf[k] += getattr(stats, f'clf_{k}')
            b_pred[k] += getattr(stats, f'pred_{k}')

        # Train Q networks.
        if len(replay_find) >= args.warmup:
            for _ in range(max(1, stats.steps // 50)):
                train_step(q_find, tgt_find, opt_find, replay_find,
                           success_buf_find, device, args.batch, args.gamma,
                           global_step, args.mc_weight,
                           args.success_sample_ratio, args.focal_gamma)

        if len(replay_push) >= min(args.warmup, 500):
            for _ in range(max(1, stats.steps // 50)):
                train_step(q_push, tgt_push, opt_push, replay_push,
                           success_buf_push, device,
                           min(args.batch, len(replay_push)), args.gamma,
                           global_step, args.mc_weight,
                           args.success_sample_ratio, args.focal_gamma)

        # Train aux networks.
        if len(clf_data) >= 1000:
            for _ in range(3):
                train_classifier(classifier, clf_opt, clf_data, device)
        if len(pred_data) >= 1000:
            for _ in range(5):
                train_predictor(predictor, pred_opt, pred_data, device)

        if global_step % args.target_sync < stats.steps:
            tgt_find.load_state_dict(q_find.state_dict())
            tgt_push.load_state_dict(q_push.state_dict())

        if (ep + 1) % args.clone_every == 0:
            clone_from_success(q_find, opt_find, success_buf_find, device)
            clone_from_success(q_push, opt_push, success_buf_push, device)

        if (ep + 1) % args.checkpoint_every == 0:
            n = len(b_raw)
            raw_mean = np.mean(b_raw)
            shaped_mean = np.mean(b_shaped)
            att_rate = b_att / max(1, n)
            suc_rate = b_suc / max(1, n)
            stuck_per = b_stuck / max(1, n)

            clf_total = sum(b_clf.values())
            clf_acc = (b_clf['tp'] + b_clf['tn']) / max(1, clf_total)
            pred_total = sum(b_pred.values())
            pred_acc = (b_pred['tp'] + b_pred['tn']) / max(1, pred_total)
            pred_recall = b_pred['tp'] / max(1, b_pred['tp'] + b_pred['fn'])
            pred_precision = b_pred['tp'] / max(1, b_pred['tp'] + b_pred['fp'])

            # Angle stats
            if b_stuck_angles:
                angle_hist = np.array(b_stuck_angles)
                angle_mean = float(np.mean(angle_hist)) % 360
                angle_std = float(np.std(angle_hist))
                angle_str = f"ang={angle_mean:.0f}±{angle_std:.0f}"
            else:
                angle_str = "ang=N/A"

            improved = False
            if suc_rate > best_success_rate:
                best_success_rate = suc_rate
                improved = True
            elif suc_rate == best_success_rate and raw_mean > best_raw_mean:
                improved = True
            if raw_mean > best_raw_mean:
                best_raw_mean = raw_mean
            if improved:
                torch.save({
                    'q_find': q_find.state_dict(),
                    'q_push': q_push.state_dict(),
                    'classifier': classifier.state_dict(),
                    'predictor': predictor.state_dict(),
                    'hidden_find': args.hidden_find,
                    'hidden_push': args.hidden_push,
                    'gru_find': args.gru_find,
                    'gru_push': args.gru_push,
                }, os.path.join(args.checkpoint_dir, "best_weights.pth"))

            print(
                f"Ep {ep+1:5d}/{args.episodes} | "
                f"raw={raw_mean:9.1f} shp={shaped_mean:9.1f} | "
                f"eps={epsilon:.3f} | stk/ep={stuck_per:5.0f} | "
                f"att={b_att}/{n}({att_rate:.0%}) "
                f"suc={b_suc}/{n}({suc_rate:.0%}) | "
                f"clf={clf_acc:.0%}(fp={b_clf['fp']}fn={b_clf['fn']}) "
                f"pred={pred_acc:.0%}(rc={pred_recall:.0%} "
                f"pr={pred_precision:.0%} fn={b_pred['fn']}) | "
                f"{angle_str} | "
                f"tot_a={attach_count} tot_s={success_count} "
                f"best_s={best_success_rate:.0%}"
            )
            ckpt = os.path.join(args.checkpoint_dir, f"ckpt_ep{ep+1}.pth")
            torch.save({
                'q_find': q_find.state_dict(),
                'q_push': q_push.state_dict(),
                'classifier': classifier.state_dict(),
                'predictor': predictor.state_dict(),
                'hidden_find': args.hidden_find,
                'hidden_push': args.hidden_push,
                'gru_find': args.gru_find,
                'gru_push': args.gru_push,
            }, ckpt)
            print(f"  -> {ckpt}")

            b_raw, b_shaped = [], []
            b_att, b_suc, b_stuck = 0, 0, 0
            b_clf = {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}
            b_pred = {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}
            b_stuck_angles = []

    final = os.path.join(args.checkpoint_dir, args.out)
    torch.save({
        'q_find': q_find.state_dict(),
        'q_push': q_push.state_dict(),
        'classifier': classifier.state_dict(),
        'predictor': predictor.state_dict(),
        'hidden_find': args.hidden_find,
        'hidden_push': args.hidden_push,
        'gru_find': args.gru_find,
        'gru_push': args.gru_push,
    }, final)
    print(f"\nDone. Weights: {final}")


if __name__ == "__main__":
    main()