"""V17 P0: verify the opponent-seat misalignment in the Z2 PPO env.

v15/ppo.py sets `cmd[n + i, 0] = foes[i]` to mark env i's seat 1 as an external
opponent. But `env.x.reshape(2n, 256)` orders rows as
    env0.seat0, env0.seat1, env1.seat0, env1.seat1, ...
so seat 1 of env i is row `2*i + 1`, not `n + i`. This test shows the bug.

Run: python v17/tests/test_opponent_seat.py
"""

import numpy as np


def seat_owners(n: int, foes: np.ndarray, buggy: bool) -> np.ndarray:
    """Return (n, 2) array of the action 'kind' written into each seat.

    kind: 0 = policy, >=100 = external bot id+100, <0 = script.
    """
    cmd = np.zeros((2 * n, 3), dtype="i")
    for i in range(n):
        if foes[i] != 0:
            row = (n + i) if buggy else (2 * i + 1)
            cmd[row, 0] = foes[i]
    return cmd.reshape(n, 2, 3)[:, :, 0]


def main() -> int:
    n = 4
    foes = np.array([100, 0, 0, 101], dtype="i")  # env0/env3 external, env1/env2 self
    want = np.array([[0, 100], [0, 0], [0, 0], [0, 101]], dtype="i")

    buggy = seat_owners(n, foes, buggy=True)
    fixed = seat_owners(n, foes, buggy=False)
    print("expected seat owners:\n", want)
    print("buggy cmd[n+i]:\n", buggy)
    print("fixed cmd[2i+1]:\n", fixed)
    bad = int((buggy != want).sum())
    print(f"buggy mismatched seats: {bad}/{want.size}")
    ok = (fixed == want).all() and bad > 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
