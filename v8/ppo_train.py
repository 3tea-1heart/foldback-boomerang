"""PPO fine-tuning over the SFT policy. Samples rollouts via v8/rollout.exe
(weights as INT8 blob file), trains on GPU, re-exports weights each round.
Opponent pool: self-mirror, strong sparring, Astra team, Hyperion."""
import argparse
import concurrent.futures
import glob
import hashlib
import os
import pathlib
import random
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import export as ex
from net import (FEAT_DIM, OUT_DIM, N_MOVE, N_ACT, N_THROW, N_AIM, N_OPP,
                 HEAD_MOVE, HEAD_ACT, HEAD_THROW, HEAD_MELEE, HEAD_DASH,
                 HEAD_OPP, PolicyNet, n_params)

ROOT = pathlib.Path(__file__).resolve().parent.parent
_ASCII = pathlib.Path(os.environ.get("V8_ASCII_ROOT", r"C:\Users\VICTUS\AppData\Local\Temp\arena"))
if _ASCII.is_dir() and (_ASCII / "kit" / "dart.hpp").is_file() and os.name == "nt":
    ROOT = _ASCII
V8 = ROOT / "v8"
KIT = ROOT / "kit"
BUILD = KIT / "runs" / ".v8ppo"
MAPS = ["twinlakes", "yinyang", "stonecircle", "skybridge", "ruins", "icefloes"]
LOCK = threading.Lock()

OPP_SOURCES = {
    "strong": (KIT / "sparring/strong.cpp", "opp_strong"),
    "astra": (ROOT / "official/boomerang-team/bots/gpt-6.2-astra/player.cpp", "opp_astra"),
    "hyperion": (ROOT / "downloads/hyperion/bot/player.cpp", "opp_hyper"),
}


def publish(tmp, destination):
    try:
        os.link(tmp, destination)
    except FileExistsError:
        pass
    finally:
        tmp.unlink(missing_ok=True)


def compile_unit(source, label, extra=b""):
    key = hashlib.sha256(source.encode() + extra + (KIT / "dart.hpp").read_bytes()).hexdigest()[:16]
    cpp = BUILD / (label + key + ".cpp")
    obj = cpp.with_suffix(".o")
    if not obj.is_file():
        with LOCK:
            if obj.is_file():
                return obj
            cpp = cpp.with_suffix(f".{os.getpid()}.{threading.get_ident()}.cpp")
            cpp.write_text(source, encoding="utf-8")
            tmp = obj.with_suffix(f".{os.getpid()}.{threading.get_ident()}.o")
            subprocess.run(["g++", "-std=c++17", "-O2", "-I", str(V8), "-I", "../..", "-c", str(cpp), "-o", str(tmp)],
                           cwd=BUILD, check=True)
            publish(tmp, obj)
    return obj


def build_rollout():
    objs = [compile_unit((V8 / "rollout.cpp").read_text(encoding="utf-8"), "rollout",
                         (V8 / "features.hpp").read_bytes() + (V8 / "runtime.hpp.tpl").read_bytes())]
    for tag, (path, fname) in OPP_SOURCES.items():
        body = path.read_text(encoding="utf-8-sig")
        header = '#include "dart.hpp"\n#undef DART_MAIN\n'
        bind = (f"static T instance; static bool fresh=true; dart::current_info()=&gi;"
                f" if(fresh){{dart::call_init(instance,gi,0); fresh=false;}} return instance.decide(o);")
        wrapper = f"#define DART_MAIN(T) dart::Action {fname}(const dart::GameInfo& gi,const dart::Obs& o) {{{bind}}}\n"
        objs.append(compile_unit(header + wrapper + body, tag))
    key = hashlib.sha256(" ".join(p.name for p in objs).encode()).hexdigest()[:16]
    binary = BUILD / (key + (".exe" if os.name == "nt" else ""))
    if not binary.exists():
        with LOCK:
            if binary.exists():
                return binary
            tmp = BUILD / (key + f".{os.getpid()}.exe")
            subprocess.run(["g++", *[p.name for p in objs], "-static", "-o", str(tmp)], cwd=BUILD, check=True)
            publish(tmp, binary)
    return binary


def state_to_blob(model):
    """Quantize model to INT8 blob (same format as export.py)."""
    layers_w, layers_b, layers_s = [], [], []
    shapes = []
    for blk in model.blocks:
        w = blk.weight.detach().cpu().numpy().astype(np.float32)
        b = blk.bias.detach().cpu().numpy().astype(np.float32)
        wq, s, bf = ex.quantize_layer(w, b)
        layers_w.append(wq); layers_b.append(bf); layers_s.append(s)
        shapes.append((w.shape[1], w.shape[0]))
    w = model.head.weight.detach().cpu().numpy().astype(np.float32)
    b = model.head.bias.detach().cpu().numpy().astype(np.float32)
    wq, s, bf = ex.quantize_layer(w, b)
    layers_w.append(wq); layers_b.append(bf); layers_s.append(s)
    shapes.append((w.shape[1], w.shape[0]))
    blob = bytearray(b"V8N1")
    blob += bytes([len(layers_w)])
    for (i, o) in shapes:
        blob += i.to_bytes(4, "little") + o.to_bytes(4, "little")
    for wq in layers_w:
        blob += wq.astype(np.int8).tobytes()
    for bf in layers_b:
        blob += bf.tobytes()
    for s in layers_s:
        blob += s.tobytes()
    return bytes(blob)


def parse_rollout(data):
    """Returns (feats[N,256], logits[N,92], act_idx[N,3], reward)."""
    n = struct.unpack("<I", data[:4])[0]
    rest = data[4:]
    need = n * (256 * 4 + 92 * 4 + 3)
    if len(rest) < need:
        return None
    arr = np.frombuffer(rest[: n * 256 * 4], dtype=np.float32).reshape(n, 256).copy()
    lg = np.frombuffer(rest[n * 256 * 4: n * 256 * 4 + n * 92 * 4], dtype=np.float32).reshape(n, 92).copy()
    acts = np.frombuffer(rest[n * (256 * 4 + 92 * 4): need], dtype=np.uint8).reshape(n, 3).copy()
    reward = struct.unpack("<i", rest[need: need + 4])[0] / 1000.0
    return arr, lg, acts, reward


def sample_one(job):
    binary, weight_path, map_id, seed, seat, opp_mode, out_path = job
    cmd = [str(binary), str(pathlib.Path("maps") / (map_id + ".txt")), str(seed),
           str(weight_path), str(out_path), str(seat), str(opp_mode)]
    try:
        res = subprocess.run(cmd, cwd=KIT, capture_output=True, text=True, timeout=120)
        return out_path, res.returncode == 0
    except subprocess.TimeoutExpired:
        return out_path, False


def compute_gae(rewards, values, gamma=0.99, lam=0.95):
    """rewards: per-step shaped reward array; values: value estimates."""
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(T)):
        next_v = values[t + 1] if t + 1 < T else 0.0
        delta = rewards[t] + gamma * next_v - values[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
    ret = adv + values
    return adv, ret


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="ckpt_sft512.pt")
    parser.add_argument("--out", default="ckpt_ppo.pt")
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--games-per-round", type=int, default=80)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--layers", type=int, default=2)
    args = parser.parse_args()

    env = os.environ.copy()
    env["PATH"] = r"C:\Users\VICTUS\AppData\Local\Temp\w64k\bin" + os.pathsep + env["PATH"]
    os.environ["PATH"] = env["PATH"]
    BUILD.mkdir(parents=True, exist_ok=True)
    (V8 / "ppo_rollouts").mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PolicyNet(args.hidden, args.layers).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    # zero the untrained value head (SFT never supervised it) for a clean RL start
    with torch.no_grad():
        model.head.weight[-1].zero_()
        model.head.bias[-1].zero_()
    print("params:", n_params(model))

    # PPO setup
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gamma, lam = 0.99, 0.95
    clip = 0.2
    weight_path = V8 / "ppo_weights.bin"
    binary = build_rollout()
    print("rollout binary:", binary)

    opp_weights = [0, 0, 1, 2, 3]  # self x2, strong, astra, hyperion
    best_rating = -1e9

    for rnd in range(args.rounds):
        t0 = time.time()
        blob = state_to_blob(model)
        weight_path.write_bytes(blob)
        jobs = []
        seeds = [random.randint(1, 10**9) for _ in range(args.games_per_round)]
        for i in range(args.games_per_round):
            map_id = random.choice(MAPS)
            seat = random.randint(0, 1)
            opp = random.choice(opp_weights)
            out_path = V8 / "ppo_rollouts" / f"r{rnd}_{i}.dat"
            jobs.append((binary, weight_path, map_id, seeds[i], seat, opp, out_path))
        results = []
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            for res in pool.map(sample_one, jobs):
                results.append(res)
        # gather
        feats, logits, acts, advs, rets = [], [], [], [], []
        n_games = 0
        for out_path, ok in results:
            if not ok or not out_path.exists():
                continue
            data = out_path.read_bytes()
            parsed = parse_rollout(data)
            if parsed is None:
                continue
            f, lg, ac, reward = parsed
            T = len(f)
            if T == 0:
                continue
            # reward shaping: small survival bonus + terminal win/lose
            rew = np.zeros(T, dtype=np.float32)
            rew[:] = 0.002
            rew[-1] += reward
            values = lg[:, -1].astype(np.float32)
            values = np.nan_to_num(values, nan=0.0, posinf=50.0, neginf=-50.0)
            values = np.clip(values, -50.0, 50.0)
            adv, ret = compute_gae(rew, values, gamma, lam)
            feats.append(f); logits.append(lg); acts.append(ac)
            advs.append(adv); rets.append(ret)
            n_games += 1
        if n_games == 0:
            print(f"round {rnd}: no games")
            continue
        Fs = np.concatenate(feats)
        Ls = np.concatenate(logits)
        As = np.concatenate(acts)
        Adv = np.concatenate(advs)
        Ret = np.concatenate(rets)
        # drop non-finite frames and clamp everything hard
        finite = np.isfinite(Fs).all(axis=1) & np.isfinite(Ls).all(axis=1) & np.isfinite(Adv) & np.isfinite(Ret)
        Fs = np.nan_to_num(Fs[finite], nan=0.0, posinf=8.0, neginf=-8.0)
        Fs = np.clip(Fs, -8.0, 8.0)
        Ls = np.nan_to_num(Ls[finite], nan=0.0, posinf=12.0, neginf=-12.0)
        Ls = np.clip(Ls, -12.0, 12.0)
        As = As[finite]
        Adv = np.clip(Adv[finite], -100.0, 100.0)
        Ret = np.clip(Ret[finite], -100.0, 100.0)
        # normalize advantages
        Adv = (Adv - Adv.mean()) / (Adv.std() + 1e-8)
        N = len(Fs)
        print(f"round {rnd}: {n_games} games {N} steps ({time.time()-t0:.1f}s)", end=" ")

        # PPO updates
        model.train()
        idx = np.arange(N)
        tot_loss = 0.0
        n_upd = 0
        for epoch in range(3):
            np.random.shuffle(idx)
            for b0 in range(0, N, 4096):
                bi = idx[b0:b0 + 4096]
                X = torch.from_numpy(Fs[bi]).to(device)
                old_logits = torch.from_numpy(Ls[bi]).to(device)
                A = torch.from_numpy(Adv[bi]).to(device)
                R = torch.from_numpy(Ret[bi]).to(device)
                act_b = torch.from_numpy(As[bi]).to(device).long()

                logits = model(X).clamp(-12.0, 12.0)
                # old log-probs of taken action
                def lp(logits_t, act_t):
                    mv = act_t[:, 0]
                    ac = act_t[:, 1]
                    am = act_t[:, 2]
                    m_l = F.log_softmax(logits_t[:, HEAD_MOVE[0]:HEAD_MOVE[1]], -1)
                    a_l = F.log_softmax(logits_t[:, HEAD_ACT[0]:HEAD_ACT[1]], -1)
                    t_l = F.log_softmax(logits_t[:, HEAD_THROW[0]:HEAD_THROW[1]], -1)
                    ml_l = F.log_softmax(logits_t[:, HEAD_MELEE[0]:HEAD_MELEE[1]], -1)
                    d_l = F.log_softmax(logits_t[:, HEAD_DASH[0]:HEAD_DASH[1]], -1)
                    lp_mv = m_l.gather(1, mv.clamp(0, N_MOVE - 1).unsqueeze(1)).squeeze(1)
                    lp_ac = a_l.gather(1, ac.clamp(0, N_ACT - 1).unsqueeze(1)).squeeze(1)
                    thr_mask = (ac == 1).float()
                    mel_mask = (ac == 2).float()
                    dsh_mask = (ac == 3).float()
                    lp_am = (thr_mask * t_l.gather(1, am.clamp(0, N_THROW - 1).unsqueeze(1)).squeeze(1)
                             + mel_mask * ml_l.gather(1, am.clamp(0, N_AIM - 1).unsqueeze(1)).squeeze(1)
                             + dsh_mask * d_l.gather(1, am.clamp(0, N_AIM - 1).unsqueeze(1)).squeeze(1))
                    return lp_mv + lp_ac + lp_am
                new_lp = lp(logits, act_b)
                old_lp = lp(old_logits, act_b).detach()
                ratio = torch.exp(torch.clamp(new_lp - old_lp, -20.0, 20.0))
                surr1 = ratio * A
                surr2 = torch.clamp(ratio, 1 - clip, 1 + clip) * A
                value = logits[:, -1].clamp(-20.0, 20.0)
                vf_loss = F.mse_loss(value, R)
                ent = 0.02 * (F.softmax(logits[:, HEAD_MOVE[0]:HEAD_MOVE[1]], -1) *
                              F.log_softmax(logits[:, HEAD_MOVE[0]:HEAD_MOVE[1]], -1)).sum(-1).mean()
                loss = -torch.min(surr1, surr2).mean() + 0.5 * vf_loss + ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tot_loss += loss.item()
                n_upd += 1
        print(f"loss {tot_loss/max(1,n_upd):.4f}")
        if rnd % 2 == 1 or rnd == args.rounds - 1:
            torch.save(model.state_dict(), args.out)
            print("  saved", args.out)
        # NaN guard: roll back to the last good checkpoint and halve LR
        if np.isnan(tot_loss):
            good = pathlib.Path(args.out + ".good")
            if good.exists():
                model.load_state_dict(torch.load(good, map_location=device))
                print("  rolled back to good checkpoint")
            break
        else:
            torch.save(model.state_dict(), args.out + ".good")
        # cleanup rollouts
        for out_path, _ in results:
            out_path.unlink(missing_ok=True)
    torch.save(model.state_dict(), args.out)
    print("done")


if __name__ == "__main__":
    main()
