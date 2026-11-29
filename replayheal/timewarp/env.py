"""Episode wrapper and local servers for TimeWarp Shop tasks (same interface as replayheal.env.Episode)."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field

import playwright.sync_api
from browsergym.core.env import BrowserEnv
from browsergym.core.task import AbstractBrowserTask

from .evaluators import evaluator_router

HERE = pathlib.Path(__file__).resolve().parent
TASKS = {t["task_id"]: t for t in json.loads((HERE / "webshop_tasks.json").read_text())}
VERSIONS = {1: "2000", 2: "2005", 3: "2010", 4: "2015", 5: "2025", 6: "classic"}
BASE_PORT = int(os.environ.get("RH_TW_BASE_PORT", "5100"))
WEBSHOP_DIR = pathlib.Path(os.environ.get("RH_TW_WEBSHOP", HERE.parents[1] / "third_party" / "timewarp" / "env" / "webshop"))


def url(version: int) -> str:
    return f"http://localhost:{BASE_PORT + version}/abc"


def ensure_servers(versions=range(1, 7), timeout: float = 90) -> None:
    """Start the Flask shop for each UI version if it is not already answering."""
    procs = []
    for v in versions:
        try:
            urllib.request.urlopen(url(v), timeout=3)
            continue
        except Exception:  # noqa: BLE001
            pass
        log = open(f"/tmp/rh_shop_{v}.log", "w")
        procs.append(subprocess.Popen(["python3", "-m", "web_agent_site.app", f"-{v}", f"--port={BASE_PORT + v}"],
                                      cwd=WEBSHOP_DIR, stdout=log, stderr=subprocess.STDOUT))
    t0 = time.time()
    for v in versions:
        while True:
            try:
                urllib.request.urlopen(url(v), timeout=3)
                break
            except Exception:  # noqa: BLE001
                if time.time() - t0 > timeout:
                    raise RuntimeError(f"shop version {v} did not start; see /tmp/rh_shop_{v}.log")
                time.sleep(1)


class ShopTask(AbstractBrowserTask):
    """One TimeWarp Shop question on one UI version; scored by TimeWarp's deterministic checkers."""

    def __init__(self, seed: int, task_id: int, version: int):
        super().__init__(seed)
        self.viewport = {"width": 1280, "height": 720}
        self.timeout = 10000
        self.config = TASKS[task_id]
        self.version = version
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(self.config, f)
        f.close()
        self.config_file = f.name
        self.evaluator = evaluator_router(self.config_file)

    @classmethod
    def get_task_id(cls):
        return "timewarp-shop"

    def setup(self, page: playwright.sync_api.Page):
        page.goto(url(self.version), timeout=self.timeout)
        return self.config["intent"], {"task_id": self.config["task_id"], "version": self.version}

    def teardown(self):
        try:
            os.unlink(self.config_file)
        except OSError:
            pass

    def validate(self, page, chat_messages):
        if chat_messages and chat_messages[-1]["role"] == "assistant":
            answer = chat_messages[-1]["message"].strip()
            score = self.evaluator(trajectory=[{}, {"action_type": "stop", "answer": answer}],
                                   config_file=self.config_file, page=page, client=None) if answer else 0.0
            return float(score), True, "", {"answer": answer}
        if chat_messages and chat_messages[-1]["role"] == "infeasible":
            return 0.0, True, "", {}
        return 0.0, False, "", {}

    def cheat(self, page, chat_messages):
        raise NotImplementedError


@dataclass
class TWEpisode:
    task_id: int
    version: int
    headless: bool = True
    env: object = field(init=False, default=None)
    obs: dict = field(init=False, default=None)
    reward: float | None = field(init=False, default=None)
    answer: str = field(init=False, default="")
    # used by the explorer: larger pages than MiniWoB, and question-answering actions
    axtree_limit: int = 12000
    qa: bool = True

    def __post_init__(self):
        self.env = BrowserEnv(task_entrypoint=ShopTask, task_kwargs={"task_id": self.task_id, "version": self.version},
                              headless=self.headless, pre_observation_delay=0.2)
        self.obs, _ = self.env.reset(seed=0)

    @property
    def seed(self) -> int:  # identifies the run in result rows
        return 1000 * self.version + self.task_id

    @property
    def goal(self) -> str:
        return self.obs["goal"]

    @property
    def page(self):
        return self.env.page

    def axtree_text(self) -> str:
        from browsergym.utils.obs import flatten_axtree_to_str

        return flatten_axtree_to_str(self.obs["axtree_object"], ignored_roles=["LineBreak", "InlineTextBox"],
                                     extra_properties=self.obs.get("extra_element_properties"),
                                     filter_visible_only=True)

    def step(self, action: str):
        self.obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            self.reward = float(reward)
            self.answer = (info or {}).get("task_info", {}).get("answer", self.answer) if isinstance(info, dict) else self.answer
        return self.obs, float(reward), bool(terminated or truncated)

    def refresh_obs(self):
        return self.step("noop(0)")

    def send_answer(self, text: str):
        self.answer = text
        return self.step(f"send_msg_to_user({json.dumps(text)})")

    def finish(self, wait_ms: int = 0) -> float:
        if self.reward is None:
            self.reward = 0.0  # never answered
        return self.reward

    def close(self):
        try:
            self.env.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
