"""Visualize agent performance with live rendering.

Usage:
  python visualize.py --agent_file agent.py --runs 5
  python visualize.py --agent_file agent.py --runs 3 --difficulty 3 --wall_obstacles
  python visualize.py --agent_file agent.py --runs 1 --speed 50

Controls:
  Press any key to start next episode (after each episode ends).
  Press 'q' during episode to skip to next.
  Press ESC to quit entirely.
"""

import argparse
import importlib.util
import os
import sys
import time
from types import ModuleType

import cv2
import numpy as np

from obelix import OBELIX


def load_agent_module(path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location("agent", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load agent from: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_episode(env, agent_policy, rng, max_steps, speed_ms, show_info=True):
    """Run one episode with live rendering. Returns total reward."""
    obs = env.reset()
    env.render_frame()

    total_reward = 0.0
    attached = False
    stuck_count = 0

    for step in range(1, max_steps + 1):
        action = agent_policy(obs, rng)

        obs, reward, done = env.step(action, render=True)
        total_reward += reward

        if bool(env.enable_push) and not attached:
            attached = True

        if obs[17] == 1:
            stuck_count += 1

        # Draw info overlay.
        if show_info:
            info_frame = np.zeros((120, 500, 3), dtype=np.uint8)
            cv2.putText(info_frame, f"Step: {step}/{max_steps}",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1)
            cv2.putText(info_frame, f"Reward: {total_reward:.0f}",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0) if total_reward > 0 else (0, 0, 255), 1)
            cv2.putText(info_frame, f"Action: {action}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 0), 1)
            cv2.putText(info_frame, f"Stuck: {'YES' if obs[17] else 'no'}  "
                        f"(total: {stuck_count})",
                        (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 255) if obs[17] else (200, 200, 200), 1)
            cv2.putText(info_frame, f"Attached: {'YES' if attached else 'no'}  "
                        f"Phase: {'PUSH' if env.enable_push else 'FIND'}",
                        (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0) if attached else (200, 200, 200), 1)
            cv2.imshow("Agent Info", info_frame)

        key = cv2.waitKey(speed_ms)
        if key == 27:  # ESC
            return total_reward, stuck_count, attached, True  # quit flag
        if key == ord('q'):
            break

        if done:
            # Flash success/failure.
            if total_reward > 1500:
                flash = np.zeros((120, 500, 3), dtype=np.uint8)
                cv2.putText(flash, "SUCCESS! +2000",
                            (100, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                            (0, 255, 0), 3)
                cv2.imshow("Agent Info", flash)
                cv2.waitKey(1000)
            break

    return total_reward, stuck_count, attached, False


def main():
    parser = argparse.ArgumentParser(description="Visualize agent performance")
    parser.add_argument("--agent_file", type=str, required=True,
                        help="Path to agent .py file")
    parser.add_argument("--runs", type=int, default=3,
                        help="Number of episodes to visualize")
    parser.add_argument("--seed", type=int, default=67,
                        help="Starting seed")
    parser.add_argument("--scaling_factor", type=int, default=5)
    parser.add_argument("--arena_size", type=int, default=500)
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--wall_obstacles", action="store_true")
    parser.add_argument("--difficulty", type=int, default=0)
    parser.add_argument("--box_speed", type=int, default=2)
    parser.add_argument("--speed", type=int, default=30,
                        help="Delay between frames in ms (lower=faster, 1=max speed)")
    parser.add_argument("--no_info", action="store_true",
                        help="Hide info overlay")
    args = parser.parse_args()

    # Load agent.
    agent_mod = load_agent_module(args.agent_file)
    if not hasattr(agent_mod, "policy"):
        raise AttributeError("Agent must define: policy(obs, rng) -> action_str")
    policy_fn = agent_mod.policy

    print(f"Agent: {args.agent_file}")
    print(f"Runs: {args.runs}, Seed: {args.seed}")
    print(f"Env: diff={args.difficulty}, walls={args.wall_obstacles}, "
          f"box_speed={args.box_speed}, max_steps={args.max_steps}")
    print(f"Speed: {args.speed}ms/frame")
    print("-" * 60)
    print("Controls: any key = next episode, 'q' = skip, ESC = quit")
    print("-" * 60)

    results = []

    for run in range(args.runs):
        seed = args.seed + run
        rng = np.random.default_rng(seed)

        env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            wall_obstacles=args.wall_obstacles,
            difficulty=args.difficulty,
            box_speed=args.box_speed,
            seed=seed,
        )

        print(f"\n--- Episode {run + 1}/{args.runs} (seed={seed}) ---")
        print("Press any key to start...")
        cv2.waitKey(0)

        reward, stucks, attached, quit_flag = run_episode(
            env, policy_fn, rng, args.max_steps, args.speed,
            show_info=not args.no_info,
        )

        success = reward > 1500
        results.append({
            'reward': reward, 'stucks': stucks,
            'attached': attached, 'success': success,
        })

        print(f"  Reward: {reward:.0f} | Stucks: {stucks} | "
              f"Attached: {attached} | Success: {success}")

        if quit_flag:
            print("\nQuit by user.")
            break

    # Summary.
    if results:
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        rewards = [r['reward'] for r in results]
        stucks = [r['stucks'] for r in results]
        attach_rate = sum(1 for r in results if r['attached']) / len(results)
        success_rate = sum(1 for r in results if r['success']) / len(results)
        print(f"  Episodes: {len(results)}")
        print(f"  Mean reward: {np.mean(rewards):.0f} ± {np.std(rewards):.0f}")
        print(f"  Mean stucks: {np.mean(stucks):.0f}")
        print(f"  Attach rate: {attach_rate:.0%}")
        print(f"  Success rate: {success_rate:.0%}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()