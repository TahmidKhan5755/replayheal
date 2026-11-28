"""Thin wrapper around BrowserGym's MiniWoB++ tasks.

An ``Episode`` owns one BrowserGym environment instance. It exposes the goal,
the Playwright page (so compiled scripts and drift mutations act on the same
page the reward checker reads), BrowserGym-style actions for the explorer, and
a ``finish()`` call that returns the task reward.
"""
from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass, field

import gymnasium as gym

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_DEFAULT_MINIWOB = _REPO_ROOT / "third_party" / "miniwob-plusplus" / "miniwob" / "html" / "miniwob"


def ensure_miniwob_url() -> str:
    """Point BrowserGym at the local MiniWoB++ HTML files (see scripts/setup.sh)."""
    url = os.environ.get("MINIWOB_URL")
    if not url:
        if not _DEFAULT_MINIWOB.exists():
            raise RuntimeError(
                "MiniWoB++ not found. Run `bash scripts/setup.sh` or set MINIWOB_URL "
                "to file:///.../miniwob-plusplus/miniwob/html/miniwob/"
            )
        url = _DEFAULT_MINIWOB.as_uri() + "/"
        os.environ["MINIWOB_URL"] = url
    return url


@dataclass
class Episode:
    task: str
    seed: int
    headless: bool = True
    env: object = field(init=False, default=None)
    obs: dict = field(init=False, default=None)
    reward: float | None = field(init=False, default=None)

    def __post_init__(self):
        ensure_miniwob_url()
        import browsergym.miniwob  # noqa: F401  (registers the environments)

        self.env = gym.make(f"browsergym/miniwob.{self.task}", headless=self.headless)
        self.obs, _ = self.env.reset(seed=self.seed)

    # ------------------------------------------------------------------ access
    @property
    def goal(self) -> str:
        return self.obs["goal"]

    @property
    def page(self):
        return self.env.unwrapped.page

    def axtree_text(self) -> str:
        from browsergym.utils.obs import flatten_axtree_to_str

        return flatten_axtree_to_str(self.obs["axtree_object"])

    # ----------------------------------------------------------------- acting
    def step(self, action: str):
        """Run one BrowserGym action string, e.g. ``click('12')``. Returns (obs, reward, done)."""
        self.obs, reward, terminated, truncated, _ = self.env.step(action)
        if terminated or truncated:
            self.reward = float(reward)
        return self.obs, float(reward), bool(terminated or truncated)

    def refresh_obs(self):
        """Re-extract the observation (and re-mark bids) without acting."""
        return self.step("noop(0)")

    def finish(self, wait_ms: int = 300) -> float:
        """Let the task's JS settle and return its reward (1.0 success, <=0 failure)."""
        if self.reward is None:
            _, r, done = self.step(f"noop({wait_ms})")
            self.reward = r if done else 0.0
        return self.reward

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
