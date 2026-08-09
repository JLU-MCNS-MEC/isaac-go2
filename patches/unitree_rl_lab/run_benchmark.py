#!/usr/bin/env python
"""Run the full Go2 locomotion benchmark suite and produce a summary report.

Usage:
  python scripts/rsl_rl/run_benchmark.py --checkpoint <ckpt> --task <task> --headless \\
    --kit_args "..."

Each test is a call to eval_protocol.py with the right flags. Outputs a single JSON
summary to /tmp/benchmark_summary.json.
"""

import argparse
import json
import os
import subprocess
import sys
import time

PARSER = argparse.ArgumentParser(description="Run full Go2 benchmark suite.")
PARSER.add_argument("--checkpoint", type=str, required=True)
PARSER.add_argument("--task", type=str, default="Unitree-Go2-Velocity")
PARSER.add_argument("--headless", action="store_true", default=True)
PARSER.add_argument("--num_envs", type=int, default=256)
PARSER.add_argument("--fast", action="store_true", help="shorter episodes for quick check")
KIT = "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false"


def run(cmd: list[str], timeout_s: int = 600) -> dict | None:
    tag = None
    for i, a in enumerate(cmd):
        if a == "--tag" and i + 1 < len(cmd):
            tag = cmd[i + 1]
    print(f"\n{'='*60}\n[bench] {tag or ' '.join(cmd[-6:])}\n{'='*60}", flush=True)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s,
                                env={**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES"})
        json_path = f"/tmp/eval_{tag}.json"
        if os.path.exists(json_path):
            with open(json_path) as f:
                return json.load(f)
        else:
            print(f"[bench] WARNING: no output JSON at {json_path}")
            print(result.stderr[-500:] if result.stderr else "(no stderr)")
            return None
    except subprocess.TimeoutExpired:
        print(f"[bench] TIMEOUT after {timeout_s}s")
        return None
    except Exception as exc:
        print(f"[bench] ERROR: {exc}")
        return None


def main():
    args, unknown = PARSER.parse_known_args()
    base = [
        sys.executable, "scripts/rsl_rl/eval_protocol.py",
        "--task", args.task,
        "--headless",
        "--checkpoint", args.checkpoint,
        "--num_envs", str(args.num_envs),
        "--kit_args", KIT,
    ]
    steps = 200 if args.fast else 1000

    results = {}
    start = time.time()

    # ── Category 1: Flat Ground ──────────────────────────────────────────
    # 1.1 Rated speed 0.8 m/s forward
    r = run(base + ["--vx", "0.8", "--rows", "1", "--steps", str(steps), "--tag", "b1_1_rated_speed"])
    results["1.1_rated_speed"] = r["overall"] if r else None

    # 1.3 Straight line (already covered in 1.1 — vy/drift is in per-level)

    # 1.4 Stop distance (separate script)
    r = run([sys.executable, "scripts/rsl_rl/test_flat_advanced.py",
             "--task", args.task, "--headless", "--test", "stop_distance",
             "--num_envs", "64", "--vx", "0.8", "--steps", "400",
             "--tag", "b1_4_stop", "--checkpoint", args.checkpoint,
             "--kit_args", KIT])
    results["1.4_stop_distance"] = r if r else None

    # 1.5 Endurance (short version if --fast)
    endur_steps = 500 if args.fast else 3000
    r = run(base + ["--vx", "0.8", "--rows", "1", "--steps", str(endur_steps),
                     "--infinite_plane", "--tag", "b1_5_endurance"])
    results["1.5_endurance"] = r["overall"] if r else None

    # 1.6 Turn in place
    r = run(base + ["--vx", "0.0", "--vy", "0.0", "--wz", "1.0", "--rows", "1",
                     "--steps", str(steps), "--tag", "b1_6_turn"])
    results["1.6_turn"] = r["overall"] if r else None

    # 1.7 Payload (separate script, 8 kg)
    r = run([sys.executable, "scripts/rsl_rl/test_flat_advanced.py",
             "--task", args.task, "--headless", "--test", "payload",
             "--num_envs", "64", "--vx", "0.8", "--mass_add", "8.0",
             "--steps", str(steps), "--tag", "b1_7_payload",
             "--checkpoint", args.checkpoint, "--kit_args", KIT])
    results["1.7_payload_8kg"] = r if r else None

    # 1.8 Lateral / backward / diagonal
    for name, vx, vy, wz in [
        ("1_8a_lateral", 0.0, 0.4, 0.0),
        ("1_8b_backward", -0.5, 0.0, 0.0),
        ("1_8c_diagonal", 0.5, 0.3, 0.0),
    ]:
        r = run(base + ["--vx", str(vx), "--vy", str(vy), "--wz", str(wz),
                         "--rows", "1", "--steps", str(steps), "--tag", f"b{name}"])
        results[name] = r["overall"] if r else None

    # ── Category 2: Stairs ──────────────────────────────────────────────
    for sub, label in [("pyramid_stairs", "2_stairs_up"), ("pyramid_stairs_inv", "2_stairs_down")]:
        r = run(base + ["--vx", "0.8", "--rows", "6", "--subterrain", sub,
                         "--steps", str(steps), "--tag", f"b{label}"])
        if r:
            results[label] = {"overall": r["overall"], "per_level": r["per_level"]}
        else:
            results[label] = None

    # ── Category 3: Slopes ──────────────────────────────────────────────
    for sub, label in [
        ("hf_pyramid_slope", "3_slope_up"),
        ("hf_pyramid_slope_inv", "3_slope_down"),
    ]:
        r = run(base + ["--vx", "0.8", "--rows", "5", "--subterrain", sub,
                         "--steps", str(steps), "--tag", f"b{label}"])
        if r:
            results[label] = {"overall": r["overall"], "per_level": r["per_level"]}
        else:
            results[label] = None

    # ── Category 4: Rough Terrain ───────────────────────────────────────
    for sub, label in [
        ("boxes", "4_1_boxes"),
        ("random_rough", "4_2_rough"),
    ]:
        r = run(base + ["--vx", "0.8", "--rows", "5", "--subterrain", sub,
                         "--steps", str(steps), "--tag", f"b{label}"])
        if r:
            results[label] = {"overall": r["overall"], "per_level": r["per_level"]}
        else:
            results[label] = None

    # ── Category 5: Robustness ──────────────────────────────────────────
    # 5.1 Push ±0.5 (standard)
    r = run(base + ["--vx", "0.8", "--rows", "1", "--steps", str(steps),
                     "--tag", "b5_1_push_std"])
    results["5.1_push_std"] = r["overall"] if r else None

    # 5.2 Push ±1.0 (strong)
    r = run(base + ["--vx", "0.8", "--rows", "1", "--steps", str(steps),
                     "--push_vel", "1.0", "--push_interval", "3,8",
                     "--tag", "b5_2_push_strong"])
    results["5.2_push_strong"] = r["overall"] if r else None

    # 5.4 Noise ×5
    r = run(base + ["--vx", "0.8", "--rows", "1", "--steps", str(steps),
                     "--noise", "--noise_scale", "5.0", "--tag", "b5_4_noise5x"])
    results["5.4_noise_5x"] = r["overall"] if r else None

    elapsed = (time.time() - start) / 60
    print(f"\n{'='*60}")
    print(f"[bench] DONE in {elapsed:.0f} min — {len(results)} tests")
    print(f"{'='*60}")

    # ── Summary ─────────────────────────────────────────────────────────
    summary = {}
    for name, r in results.items():
        if r is None:
            summary[name] = {"status": "FAILED_TO_RUN"}
        elif "vx" in r:
            summary[name] = {
                "status": "PASS" if r.get("survived", 0) > 0.5 and abs(r.get("vx", 0)) > 0.1 else "FAIL",
                "vx": r.get("vx"),
                "tracking_pct": round(r.get("vx", 0) / 0.8 * 100, 1) if r.get("vx") else 0,
                "survived": r.get("survived"),
                "height": r.get("height"),
            }
        elif "overall" in r:
            o = r["overall"]
            summary[name] = {
                "status": "PASS" if o.get("survived", 0) > 0.5 else "FAIL",
                "vx": o.get("vx"),
                "dz": o.get("dz"),
                "survived": o.get("survived"),
                "height": o.get("height"),
            }
        else:
            summary[name] = r

    with open("/tmp/benchmark_summary.json", "w") as f:
        json.dump({"results": results, "summary": summary, "elapsed_min": round(elapsed, 1)}, f, indent=2)
    print(f"[bench] summary → /tmp/benchmark_summary.json")

    # Print pass/fail table
    print(f"\n{'Test':<30} {'Status':<10} {'vx':>8} {'Surv':>8}")
    print("-" * 60)
    for name, s in summary.items():
        status = s.get("status", "?")
        vx = s.get("vx", "-")
        surv = s.get("survived", "-")
        print(f"{name:<30} {status:<10} {str(vx):>8} {str(surv):>8}")


if __name__ == "__main__":
    main()
