"""Training for Final Submitted D3QN Agent.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
NUM_ACTIONS = 5



class DuelingDQN(nn.Module):
    def __init__(self, in_dim: int = 18, n_actions: int = 5, hidden: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.adv_head = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(),
            nn.Linear(32, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        V = self.value_head(feat)
        A = self.adv_head(feat)
        return V + (A - A.mean(dim=1, keepdim=True))




@dataclass
class Transition:
    s: np.ndarray
    a: int
    r: float          # modulated reward 
    r_raw: float      # raw env reward 
    s2: np.ndarray
    done: bool
    is_stuck: bool    # for priority boosting
    was_unstuck: bool # FW that cleared stuck flag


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
    def __init__(self, cap, alpha=0.6, beta=0.4, beta_steps=300000,
                 eps=1e-6, stuck_mult=10.0, unstuck_mult=5.0):
        self.tree = SumTree(cap)
        self.alpha = alpha
        self.beta_start = beta
        self.beta_steps = beta_steps
        self.eps = eps
        self.max_prio = 1.0
        self.stuck_mult = stuck_mult
        self.unstuck_mult = unstuck_mult

    def add(self, t):
        prio = self.max_prio ** self.alpha
        if t.is_stuck:
            prio *= self.stuck_mult
        if t.was_unstuck:
            prio *= self.unstuck_mult
        self.tree.add(prio, t)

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
            prio = (abs(float(err)) + self.eps) ** self.alpha
            if t is not None:
                if t.is_stuck:
                    prio *= self.stuck_mult
                if t.was_unstuck:
                    prio *= self.unstuck_mult
            self.max_prio = max(self.max_prio, prio)
            self.tree.update(idx, prio)

    def __len__(self):
        return self.tree.size




def modulate_reward(raw_reward, obs, next_obs, action, prev_stuck,
                    stuck_cap, fw_bonus, unstuck_bonus):

    reward = raw_reward
    currently_stuck = bool(next_obs[17])
    chose_fw = (action == 2)
    sensors_active = int(np.sum(next_obs[:17] > 0))


    if currently_stuck and raw_reward <= -200:
        reward = stuck_cap + (raw_reward + 200)  

    if chose_fw and not currently_stuck and sensors_active > 0:
        reward += fw_bonus

    #unstuck event FW cleared the stuck.
    if chose_fw and prev_stuck and not currently_stuck:
        reward += unstuck_bonus

    # Small bonus any successful FW .
    if chose_fw and not currently_stuck:
        reward += 0.5

    return reward



def smart_epsilon_action(obs, rng_val):
    currently_stuck = bool(obs[17])
    sensors_active = int(np.sum(obs[:17] > 0))

    if currently_stuck:
        # When stuck mostly turns but allow 20% FW to generate escape data
        if rng_val < 0.2:
            return 2  # FW needed to learn escape
        else:
            return random.choice([0, 1, 3, 4])
    elif sensors_active > 0:
        # Sensors firing, not stuck
        r = random.random()
        if r < 0.40:
            return 2  # FW
        elif r < 0.55:
            return 1  # L22 
        elif r < 0.70:
            return 3  # R22 
        elif r < 0.85:
            return 0  # L45
        else:
            return 4  # R45
    else:

        r = random.random()
        if r < 0.30:
            return 2  # FW
        else:
            return random.choice([0, 1, 3, 4])




def import_obelix(path):
    spec = importlib.util.spec_from_file_location("obelix_env", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX




def main():
    ap = argparse.ArgumentParser(description="Train Final D3QN Agent")
    ap.add_argument("--obelix_py", type=str, required=True)
    ap.add_argument("--out", type=str, default="weights.pth")
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--max_steps", type=int, default=2000)
    ap.add_argument("--difficulty", type=int, default=0)
    ap.add_argument("--wall_obstacles", action="store_true")
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)

    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--replay_cap", type=int, default=100000)
    ap.add_argument("--warmup", type=int, default=5000)
    ap.add_argument("--target_sync", type=int, default=2000)

    ap.add_argument("--eps_start", type=float, default=1.0)
    ap.add_argument("--eps_end", type=float, default=0.05)
    ap.add_argument("--eps_decay_steps", type=int, default=1500000)

    ap.add_argument("--per_alpha", type=float, default=0.7)
    ap.add_argument("--per_beta", type=float, default=0.4)
    ap.add_argument("--per_beta_steps", type=int, default=300000)
    ap.add_argument("--stuck_mult", type=float, default=10.0)
    ap.add_argument("--unstuck_mult", type=float, default=5.0)

    # Reward modulation params
    ap.add_argument("--stuck_cap_start", type=float, default=-50.0,
                    help="Initial stuck penalty cap (ramps to -200)")
    ap.add_argument("--stuck_cap_ramp", type=float, default=0.3,
                    help="Fraction of training to ramp stuck cap to full")
    ap.add_argument("--fw_bonus", type=float, default=2.0,
                    help="Bonus for FW + sensors + not stuck")
    ap.add_argument("--unstuck_bonus", type=float, default=20.0,
                    help="Bonus for clearing stuck via FW")

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--checkpoint_every", type=int, default=50)
    ap.add_argument("--checkpoint_dir", type=str, default=".")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    OBELIX = import_obelix(args.obelix_py)

    q = DuelingDQN(hidden=args.hidden).to(device)
    tgt = DuelingDQN(hidden=args.hidden).to(device)
    tgt.load_state_dict(q.state_dict())
    tgt.eval()

    opt = optim.Adam(q.parameters(), lr=args.lr)
    replay = PER(args.replay_cap, args.per_alpha, args.per_beta,
                 args.per_beta_steps, stuck_mult=args.stuck_mult,
                 unstuck_mult=args.unstuck_mult)
    global_step = 0
    total_episodes = args.episodes
    ramp_steps = int(total_episodes * args.max_steps * args.stuck_cap_ramp)

    def get_stuck_cap(step):
        if step >= ramp_steps:
            return -200.0
        progress = step / ramp_steps
        return args.stuck_cap_start + progress * (-200.0 - args.stuck_cap_start)

    def eps_by_step(t):
        if t >= args.eps_decay_steps:
            return args.eps_end
        return args.eps_start + (t / args.eps_decay_steps) * (args.eps_end - args.eps_start)

    attach_count, success_count = 0, 0
    best_raw_mean = -float('inf')
    b_raw, b_mod = [], []
    b_att, b_suc, b_stuck, b_unstuck = 0, 0, 0, 0
    b_fw_count, b_turn_count = 0, 0

    params = sum(p.numel() for p in q.parameters())


    for ep in range(total_episodes):
        env = OBELIX(
            scaling_factor=args.scaling_factor, arena_size=args.arena_size,
            max_steps=args.max_steps, wall_obstacles=args.wall_obstacles,
            difficulty=args.difficulty, box_speed=args.box_speed,
            seed=args.seed + ep,
        )
        obs = env.reset(seed=args.seed + ep)
        ep_raw, ep_mod = 0.0, 0.0
        attached = False
        ep_stuck, ep_unstuck = 0, 0
        ep_fw, ep_turn = 0, 0
        prev_stuck = False

        for step_i in range(args.max_steps):
            eps = eps_by_step(global_step)
            stuck_cap = get_stuck_cap(global_step)

            # Action selection.
            if random.random() < eps:
                action = smart_epsilon_action(obs, random.random())
            else:
                obs_t = torch.tensor(obs, dtype=torch.float32,
                                     device=device).unsqueeze(0)
                with torch.no_grad():
                    qs = q(obs_t).squeeze(0).cpu().numpy()
                action = int(np.argmax(qs))

            if action == 2:
                ep_fw += 1
            else:
                ep_turn += 1

            next_obs, raw_reward, done = env.step(ACTIONS[action], render=False)

            if bool(env.enable_push) and not attached:
                attached = True

            next_stuck = bool(next_obs[17])
            was_unstuck = (prev_stuck and not next_stuck and action == 2)

            if next_stuck:
                ep_stuck += 1
            if was_unstuck:
                ep_unstuck += 1

            # Modulate reward for training.
            mod_reward = modulate_reward(
                raw_reward, obs, next_obs, action, prev_stuck,
                stuck_cap, args.fw_bonus, args.unstuck_bonus,
            )

            ep_raw += float(raw_reward)
            ep_mod += mod_reward

            replay.add(Transition(
                s=obs.astype(np.float32), a=action,
                r=mod_reward, r_raw=float(raw_reward),
                s2=next_obs.astype(np.float32), done=bool(done),
                is_stuck=next_stuck, was_unstuck=was_unstuck,
            ))

            prev_stuck = next_stuck
            obs = next_obs
            global_step += 1

            # Train
            if len(replay) >= max(args.warmup, args.batch):
                result = replay.sample(args.batch, global_step)
                if result is not None:
                    trans, idxs, ws = result
                    sb = torch.tensor(np.stack([t.s for t in trans]),
                                      dtype=torch.float32, device=device)
                    ab = torch.tensor([t.a for t in trans],
                                      dtype=torch.long, device=device)
                    rb = torch.tensor([t.r for t in trans],
                                      dtype=torch.float32, device=device)
                    s2b = torch.tensor(np.stack([t.s2 for t in trans]),
                                       dtype=torch.float32, device=device)
                    db = torch.tensor([float(t.done) for t in trans],
                                      dtype=torch.float32, device=device)
                    ws_t = torch.tensor(ws, dtype=torch.float32, device=device)

                    with torch.no_grad():
                        next_a = torch.argmax(q(s2b), dim=1)
                        next_val = tgt(s2b).gather(1, next_a.unsqueeze(1)).squeeze(1)
                        y = rb + args.gamma * (1.0 - db) * next_val

                    pred_q = q(sb).gather(1, ab.unsqueeze(1)).squeeze(1)
                    loss = (ws_t * F.smooth_l1_loss(pred_q, y,
                                                     reduction='none')).mean()

                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(q.parameters(), 5.0)
                    opt.step()

                    td_err = (pred_q - y).detach().cpu().numpy()
                    replay.update_priorities(idxs, td_err)

                    if global_step % args.target_sync == 0:
                        tgt.load_state_dict(q.state_dict())

            if done:
                break

        b_raw.append(ep_raw)
        b_mod.append(ep_mod)
        b_stuck += ep_stuck
        b_unstuck += ep_unstuck
        b_fw_count += ep_fw
        b_turn_count += ep_turn
        if attached:
            b_att += 1
            attach_count += 1
        if ep_raw > 1500:
            b_suc += 1
            success_count += 1

        if (ep + 1) % args.checkpoint_every == 0:
            n = len(b_raw)
            raw_mean = np.mean(b_raw)
            mod_mean = np.mean(b_mod)
            att_rate = b_att / max(1, n)
            suc_rate = b_suc / max(1, n)
            stuck_per = b_stuck / max(1, n)
            unstuck_per = b_unstuck / max(1, n)
            fw_ratio = b_fw_count / max(1, b_fw_count + b_turn_count)
            cur_cap = get_stuck_cap(global_step)

            if raw_mean > best_raw_mean:
                best_raw_mean = raw_mean
                torch.save(q.state_dict(),
                           os.path.join(args.checkpoint_dir, "best_weights.pth"))

            print(
                f"Ep {ep+1:5d}/{total_episodes} | "
                f"raw={raw_mean:9.1f} mod={mod_mean:9.1f} | "
                f"eps={eps_by_step(global_step):.3f} cap={cur_cap:.0f} | "
                f"stk/ep={stuck_per:5.0f} unstk={unstuck_per:4.0f} | "
                f"fw%={fw_ratio:.0%} | "
                f"att={b_att}/{n}({att_rate:.0%}) "
                f"suc={b_suc}/{n}({suc_rate:.0%}) | "
                f"tot_a={attach_count} tot_s={success_count} "
                f"best={best_raw_mean:.0f}"
            )
            ckpt = os.path.join(args.checkpoint_dir, f"ckpt_ep{ep+1}.pth")
            torch.save(q.state_dict(), ckpt)
            print(f"  -> {ckpt}")

            b_raw, b_mod = [], []
            b_att, b_suc, b_stuck, b_unstuck = 0, 0, 0, 0
            b_fw_count, b_turn_count = 0, 0

    final = os.path.join(args.checkpoint_dir, args.out)
    torch.save(q.state_dict(), final)
    print(f"\nDone. Weights: {final}")
    print(f"Attach: {attach_count}/{total_episodes}  "
          f"Success: {success_count}/{total_episodes}")


if __name__ == "__main__":
    main()