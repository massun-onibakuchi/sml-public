#!/usr/bin/env python3
"""Run a Colab campaign plan (`scripts/colab/campaign.py plan`) on one Runpod GPU Pod.

The Pod executes exactly what a Colab VM would: every pending unit's manifest (signed GET URLs
for the plan's inputs, a create-only signed PUT URL for the unit's `outputs.tar.gz`, its
commands) goes to `scripts/colab/job.py worker`, which fetches the inputs into
`/content/campaign`, runs the commands (host bootstrap, then `unit.py`) and publishes the unit's
snapshot to the same GCS key the Colab runner would. Units run in plan order on the Pod; a
failed unit stops the rest. Bearer URLs travel over SSH stdin, never on argv or in logs.

The controller polls the published keys and the Pod's driver status, and deletes the Pod when
the driver ends, the plan's deadline passes, or the controller is interrupted (unless `--keep`).
Rerunning the same plan skips published units.

    uv run --group colab python scripts/runpod/runner.py run PLAN.json \\
        [--gpu-id "NVIDIA RTX A5000" --gpu-id ...] [--disk 120] [--wait-hours 6] [--keep]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/colab"))
import transport  # noqa: E402

IMAGE = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
WORK_ROOT = "/content/campaign"
DRIVER = """set -u
cd /root/sml-pod
echo $$ > driver.pid
export PIP_BREAK_SYSTEM_PACKAGES=1 NVIDIA_TF32_OVERRIDE=0
for manifest in $(ls manifests/*.json | sort); do
  echo "$(date -u) start $manifest"
  if ! python3 job.py worker "$manifest"; then echo failed > status; exit 1; fi
  echo "$(date -u) done $manifest"
done
echo done > status
"""


def runpodctl(*args: str) -> object:
    out = subprocess.run(["runpodctl", *args], check=True, capture_output=True, text=True).stdout
    return json.loads(out) if out.strip() else None


class Pod:
    def __init__(self, pod_id: str, wait_seconds: float = 1800):
        """Waits until the Pod reports a public SSH endpoint (image pull and boot). `pod get` is
        authoritative; `ssh info` can lag behind a running container."""
        self.pod_id = pod_id
        give_up = time.monotonic() + wait_seconds
        while True:
            info = runpodctl("pod", "get", pod_id)
            endpoint = info.get("ssh") if isinstance(info, dict) else None
            if isinstance(endpoint, dict) and endpoint.get("ip") and endpoint.get("port"):
                self.host, self.port = str(endpoint["ip"]), str(endpoint["port"])
                return
            if time.monotonic() > give_up:
                raise RuntimeError(f"Pod {pod_id} never reported an SSH endpoint: {info}")
            time.sleep(20)

    def ssh(self, command: str, stdin: str | None = None, check=True, timeout=600):
        argv = ["ssh", "-i", str(Path.home() / ".ssh/runpod"), "-o", "IdentitiesOnly=yes",
                "-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=30",
                "-o", "ConnectTimeout=30", "-p", self.port, f"root@{self.host}", command]
        return subprocess.run(argv, input=stdin, text=True, capture_output=True, check=check,
                              timeout=timeout)


def create(name: str, gpu_ids: list[str], disk: int, wait_hours: float) -> str | None:
    """A Secure Cloud Pod of the first GPU in `gpu_ids` with capacity, trying them all every
    ten minutes for up to `wait_hours`; None when none came up."""
    give_up = time.monotonic() + wait_hours * 3600
    while True:
        for gpu in gpu_ids:
            result = subprocess.run(
                ["runpodctl", "pod", "create", "--name", name, "--gpu-id", gpu, "--cloud-type", "SECURE",
                 "--image", IMAGE, "--container-disk-in-gb", str(disk), "--ports", "22/tcp", "--wait",
                 "--wait-timeout", "15m"], capture_output=True, text=True)
            if result.returncode == 0:
                created = json.loads(result.stdout)
                print(json.dumps({"event": "created", "gpu": gpu, "pod_id": created["id"]}), flush=True)
                return created["id"]
            existing = [p for p in (runpodctl("pod", "list", "--all", "--name", name) or [])]
            if existing:
                return existing[0]["id"]
            print(json.dumps({"event": "create_refused", "gpu": gpu,
                              "error": (result.stdout + result.stderr)[-200:]}), flush=True)
        if time.monotonic() > give_up:
            return None
        time.sleep(600)


def manifests(plan: dict, pending: list[dict], duration: str) -> list[dict]:
    inputs = {item["path"]: transport.grant_get(item["key"], duration=duration).url for item in plan["inputs"]}
    out = []
    for unit in pending:
        key = f"runs/{plan['campaign_id']}/{unit['unit_id']}/outputs.tar.gz"
        failure = f"runs/{plan['campaign_id']}/{unit['unit_id']}/failures/{int(time.time())}.tar.gz"
        out.append({"campaign_id": plan["campaign_id"], "execution_sha256": f"runpod-{int(time.time())}",
                    "work_root": WORK_ROOT, "unit_id": unit["unit_id"], "inputs": inputs,
                    "commands": unit["commands"], "output_dir": unit["outputs"],
                    "publish_url": transport.grant_put(key, duration=duration).url,
                    "failure_key": failure,
                    "failure_url": transport.grant_put(failure, duration=duration).url})
    return out


def run(args) -> int:
    plan = json.loads(args.plan.read_text())
    campaign = plan["campaign_id"]
    pending = [u for u in plan["units"]
               if not transport.exists(f"runs/{campaign}/{u['unit_id']}/outputs.tar.gz")]
    if not pending:
        print(json.dumps({"campaign_id": campaign, "event": "complete"}), flush=True)
        return 0
    deadline = time.monotonic() + plan["deadline_seconds"]
    pod_id = args.pod_id or create(campaign, args.gpu_id, args.disk, args.wait_hours)
    if pod_id is None:
        print(json.dumps({"campaign_id": campaign, "event": "no_capacity"}), flush=True)
        return 1
    print(json.dumps({"campaign_id": campaign, "event": "pod", "pod_id": pod_id}), flush=True)
    status = "failed"
    try:
        pod = Pod(pod_id)
        for attempt in range(30):
            if pod.ssh("true", check=False, timeout=60).returncode == 0:
                break
            time.sleep(20)
        running = pod.ssh("test -f /root/sml-pod/driver.pid && kill -0 $(cat /root/sml-pod/driver.pid) "
                          "2>/dev/null && echo running", check=False, timeout=60)
        if running.stdout.strip() == "running":
            print(json.dumps({"campaign_id": campaign, "event": "attached"}), flush=True)
        else:
            hours = max(1, int(plan["deadline_seconds"] // 3600) + 1)
            jobs = manifests(plan, pending, f"{hours}h")
            pod.ssh("mkdir -p /root/sml-pod/manifests /content && rm -f /root/sml-pod/status "
                    "/root/sml-pod/manifests/*.json")
            pod.ssh("cat > /root/sml-pod/job.py", stdin=(REPO / "scripts/colab/job.py").read_text())
            pod.ssh("cat > /root/sml-pod/driver.sh", stdin=DRIVER)
            for index, job in enumerate(jobs):
                pod.ssh(f"umask 077; cat > /root/sml-pod/manifests/{index:03d}.json", stdin=json.dumps(job))
            # A fully detached session: sshd would otherwise hold the channel for the child.
            pod.ssh("cd /root/sml-pod && setsid -f bash driver.sh > driver.log 2>&1 < /dev/null", timeout=120)
            print(json.dumps({"campaign_id": campaign, "event": "started",
                              "units": [u["unit_id"] for u in pending]}), flush=True)
        published: set[str] = set()
        while time.monotonic() < deadline:
            time.sleep(args.poll)
            for unit in pending:
                key = f"runs/{campaign}/{unit['unit_id']}/outputs.tar.gz"
                if unit["unit_id"] not in published and transport.exists(key):
                    published.add(unit["unit_id"])
                    print(json.dumps({"campaign_id": campaign, "event": "unit_published",
                                      "unit_id": unit["unit_id"], "time": time.strftime("%H:%M:%S")}),
                          flush=True)
            state = pod.ssh("cat /root/sml-pod/status 2>/dev/null", check=False, timeout=60)
            if state.returncode == 0 and state.stdout.strip() in ("done", "failed"):
                status = state.stdout.strip()
                break
        else:
            status = "deadline"
        tail = pod.ssh("tail -c 3000 /root/sml-pod/driver.log", check=False, timeout=60).stdout
        print(json.dumps({"campaign_id": campaign, "event": "finished", "status": status,
                          "published": sorted(published), "driver_tail": tail}), flush=True)
    finally:
        if not args.keep:
            runpodctl("pod", "delete", pod_id)
            remaining = runpodctl("pod", "list", "--all") or []
            gone = all(p.get("id") != pod_id for p in remaining)
            print(json.dumps({"campaign_id": campaign, "event": "pod_deleted", "pod_id": pod_id,
                              "verified": gone}), flush=True)
    return 0 if status == "done" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    running = sub.add_parser("run")
    running.add_argument("plan", type=Path)
    running.add_argument("--gpu-id", action="append", help="approved GPU ids in preference order")
    running.add_argument("--wait-hours", type=float, default=6.0, help="keep retrying capacity this long")
    running.add_argument("--disk", type=int, default=120)
    running.add_argument("--pod-id", help="use an existing Pod instead of creating one")
    running.add_argument("--keep", action="store_true", help="do not delete the Pod at the end")
    running.add_argument("--poll", type=float, default=60.0)
    args = parser.parse_args()
    args.gpu_id = args.gpu_id or ["NVIDIA RTX A5000", "NVIDIA RTX 4000 Ada Generation", "NVIDIA RTX A4500",
                                  "NVIDIA RTX A4000", "NVIDIA RTX 2000 Ada Generation"]
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
