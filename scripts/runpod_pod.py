"""Manage RunPod pods and network volumes from the command line (RunPod REST API v2).

The API key is read from RUNPOD_API_KEY.

  volumes                                  list network volumes
  volume-create NAME SIZE_GB DATA_CENTER   create a network volume [--type HIGH_PERFORMANCE]
  volume-delete VOLUME_ID --name NAME      delete a network volume and all data on it
  gpus DATA_CENTER                         GPU availability in a data center
  create NAME --image IMG --gpu ID ...     create a pod; arguments after -- go to the image entrypoint
  status POD_ID                            pod state as JSON
  wait POD_ID                              wait until http://<pod>-8000.proxy.runpod.net/health answers
  logs POD_ID [--tail N] [--seconds S]     print recent container logs
  exec POD_ID "SHELL COMMAND"              run a short command in the container (25 s at most)
  delete POD_ID                            terminate the pod

Example, DeepSeek V4.1 Flash on 4x B200 with weights and caches on a network volume:

  python scripts/runpod_pod.py create ds-vllm --image vllm/vllm-openai:v0.35.0 \\
      --gpu "NVIDIA B200" --count 4 --dc US-CA-2 --volume VOLUME_ID \\
      --env HF_HOME=/workspace/hf --env XDG_CACHE_HOME=/workspace/cache \\
      -- --model deepseek-ai/DeepSeek-V4.1-Flash-1214 --tensor-parallel-size 4 ...
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

API = "https://api.runpod.io/v2"


def request(method, path, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"{API}{path}", data=data, method=method, headers={
        "Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}",
        "Content-Type": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as error:
        sys.exit(f"{method} {path} -> HTTP {error.code}: {error.read().decode(errors='replace')}")


def cmd_volumes(args):
    print(json.dumps(request("GET", "/network-volumes"), indent=2))


def cmd_volume_create(args):
    body = {"name": args.name, "size": args.size_gb, "dataCenter": args.data_center}
    if args.type:
        body["type"] = args.type
    print(json.dumps(request("POST", "/network-volumes", body), indent=2))


def cmd_volume_delete(args):
    # The name must match too, so a mistyped id cannot delete another volume.
    volume = request("GET", f"/network-volumes/{args.volume_id}")
    if volume.get("name") != args.name:
        sys.exit(f"volume {args.volume_id} is named {volume.get('name')!r}, not {args.name!r}; nothing deleted")
    request("DELETE", f"/network-volumes/{args.volume_id}")
    print(f"deleted volume {args.volume_id} ({args.name}, {volume.get('size')} GB, {volume.get('dataCenter')})")


def cmd_gpus(args):
    centers = request("GET", "/catalog/datacenters?include=GPU_AVAILABILITY")["dataCenters"]
    for center in centers:
        if center["id"] == args.data_center:
            print("network volumes:", center.get("networkVolumeTypes"))
            for gpu in center.get("gpuAvailability", []):
                print(f"  {gpu['availability']:<6} {gpu['id']}")


def cmd_create(args):
    env = dict(item.split("=", 1) for item in args.env)
    for name in args.env_from:
        env[name] = os.environ[name]
    body = {
        "name": args.name,
        "image": args.image,
        "gpu": {"id": args.gpu, "count": args.count},
        "disk": args.disk,
        "env": env,
        "ports": [f"{args.port}/http"],
        "cmd": args.args,
    }
    # Git Bash rewrites /unix/paths in arguments into C:/Program Files/Git/unix/paths.
    mangled = [v for v in [*env.values(), *args.args, args.mount] if ":/" in v and "/Git/" in v]
    if mangled:
        sys.exit(f"Windows-mangled paths {mangled}: run with MSYS_NO_PATHCONV=1 under Git Bash")
    if args.min_cuda:
        body["gpu"]["minCudaVersion"] = args.min_cuda
    if args.dc:
        body["dataCenterIds"] = [args.dc]
    if args.volume:
        body["mounts"] = {"network": [{"volumeId": args.volume, "path": args.mount}]}
    pod = request("POST", "/pods", body)
    print(json.dumps({k: pod.get(k) for k in ("id", "status", "dataCenterId", "costPerHr") if k in pod}, indent=2))
    print(f"API: https://{pod['id']}-{args.port}.proxy.runpod.net/v1")


def cmd_status(args):
    print(json.dumps(request("GET", f"/pods/{args.pod_id}"), indent=2))


def cmd_wait(args):
    url = f"https://{args.pod_id}-{args.port}.proxy.runpod.net/health"
    deadline = time.time() + args.timeout_min * 60
    started = time.time()
    while time.time() < deadline:
        # The RunPod proxy answers 403 to the default Python-urllib user agent.
        health = urllib.request.Request(url, headers={"User-Agent": "llm-benchmark"})
        try:
            with urllib.request.urlopen(health, timeout=20) as resp:
                if resp.status == 200:
                    print(f"ready after {(time.time() - started) / 60:.1f} min: {url}")
                    return
                answer = f"HTTP {resp.status}"
        except urllib.error.HTTPError as err:
            answer = f"HTTP {err.code}"
        except Exception as err:  # noqa: BLE001 - not up yet
            answer = type(err).__name__
        pod = request("GET", f"/pods/{args.pod_id}")
        status = pod.get("status") or pod.get("desiredStatus")
        print(f"{(time.time() - started) / 60:5.1f} min  pod {status}, health {answer}", flush=True)
        if status in ("EXITED", "ERROR", "TERMINATED"):
            sys.exit(f"pod is {status}")
        time.sleep(args.interval)
    sys.exit(f"not ready after {args.timeout_min} min")


def cmd_logs(args):
    req = urllib.request.Request(f"{API}/pods/{args.pod_id}/logs?tail={args.tail}", headers={
        "Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}", "Accept": "text/event-stream"})
    deadline = time.time() + args.seconds
    try:
        with urllib.request.urlopen(req, timeout=args.seconds) as resp:
            for raw in resp:
                line = raw.decode(errors="replace").strip()
                if line.startswith("data:"):
                    try:
                        event = json.loads(line[5:])
                        print(f"[{event.get('source', '')}] {event.get('line', '')}")
                    except json.JSONDecodeError:
                        print(line[5:])
                if time.time() > deadline:
                    break
    except TimeoutError:
        pass


def cmd_exec(args):
    body = {"command": ["sh", "-c", args.shell_command], "timeoutSeconds": args.timeout}
    result = request("POST", f"/pods/{args.pod_id}/exec", body, timeout=args.timeout + 30)
    sys.stdout.write(result.get("stdout") or "")
    sys.stderr.write(result.get("stderr") or "")
    if result.get("timedOut"):
        print(f"[timed out after {args.timeout}s; start long work with nohup]", file=sys.stderr)
    sys.exit(result.get("exitCode") or 0)


def cmd_delete(args):
    request("DELETE", f"/pods/{args.pod_id}")
    print(f"deleted {args.pod_id}")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("volumes").set_defaults(func=cmd_volumes)

    p = sub.add_parser("volume-create")
    p.add_argument("name")
    p.add_argument("size_gb", type=int)
    p.add_argument("data_center")
    p.add_argument("--type", choices=["STANDARD", "HIGH_PERFORMANCE"])
    p.set_defaults(func=cmd_volume_create)

    p = sub.add_parser("volume-delete")
    p.add_argument("volume_id")
    p.add_argument("--name", required=True, help="The volume's name, as a check against a wrong id")
    p.set_defaults(func=cmd_volume_delete)

    p = sub.add_parser("gpus")
    p.add_argument("data_center")
    p.set_defaults(func=cmd_gpus)

    p = sub.add_parser("create")
    p.add_argument("name")
    p.add_argument("--image", required=True)
    p.add_argument("--gpu", required=True, help='GPU type id, e.g. "NVIDIA B200"')
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--dc", help="Data center id; required with --volume")
    p.add_argument("--volume", help="Network volume id")
    p.add_argument("--mount", default="/workspace")
    p.add_argument("--disk", type=int, default=50, help="Container disk, GB")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--min-cuda", help="Lowest host CUDA version, e.g. 13.2")
    p.add_argument("--env", action="append", default=[], help="NAME=VALUE, repeatable")
    p.add_argument("--env-from", action="append", default=[], help="Copy this local environment variable, repeatable")
    p.set_defaults(func=cmd_create)

    for name, func in (("status", cmd_status), ("delete", cmd_delete)):
        p = sub.add_parser(name)
        p.add_argument("pod_id")
        p.set_defaults(func=func)

    p = sub.add_parser("wait")
    p.add_argument("pod_id")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--timeout-min", type=int, default=120)
    p.add_argument("--interval", type=int, default=60)
    p.set_defaults(func=cmd_wait)

    p = sub.add_parser("exec")
    p.add_argument("pod_id")
    p.add_argument("shell_command", help="Run with sh -c inside the container")
    p.add_argument("--timeout", type=int, default=25, help="Seconds to wait, at most 25")
    p.set_defaults(func=cmd_exec)

    p = sub.add_parser("logs")
    p.add_argument("pod_id")
    p.add_argument("--tail", type=int, default=200)
    p.add_argument("--seconds", type=int, default=10)
    p.set_defaults(func=cmd_logs)

    argv = sys.argv[1:]
    passthrough = []
    if "--" in argv:  # everything after -- goes to the image entrypoint
        passthrough = argv[argv.index("--") + 1:]
        argv = argv[:argv.index("--")]
    args = parser.parse_args(argv)
    args.args = passthrough
    args.func(args)


if __name__ == "__main__":
    main()
