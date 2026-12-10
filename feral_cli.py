"""
Feral Global Terminal CLI (`feral_cli.py`)
==========================================
Entry point for the `feral` terminal command (`pyproject.toml` -> `feral = "feral_cli:main"`).

Usage from any directory in PowerShell, Command Prompt, or Windows Terminal:
  - `feral`                   : Launch Feral Studio on http://127.0.0.1:8765 and open browser
  - `feral --here` (`-H`)     : Launch (or switch) Feral Studio rooted in your current terminal folder
  - `feral -w <dir>`          : Launch (or switch) Feral Studio rooted in `<dir>`
  - `feral status`            : Print live server, GPU/VRAM, checkpoint, workspace & session health
  - `feral chat`              : Start an interactive multi-turn terminal REPL (supports `/` and `@file`)
  - `feral "your prompt"`     : Run a one-shot prompt or `/slash` command directly in the terminal
  - `feral --no-llm`          : Boot UI/API server instantly without loading 9B GPU weights
"""
import argparse
import os
import socket
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Optional

CALLER_CWD = Path.cwd().resolve()
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _is_port_listening(host: str, port: int) -> bool:
    check_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((check_host, port)) == 0


def _resolve_workspace_arg(here: bool, workspace_arg: str) -> Optional[Path]:
    if here:
        return CALLER_CWD
    if workspace_arg:
        cand = Path(workspace_arg).expanduser()
        if not cand.is_absolute():
            cand = (CALLER_CWD / cand).resolve()
        else:
            cand = cand.resolve()
        return cand
    return None


def _print_status(host: str, port: int) -> None:
    url = f"http://{host}:{port}"
    online = _is_port_listening(host, port)
    print("=" * 68)
    print(f"Feral Studio CLI v1.2.0  |  Engine Root: {REPO_ROOT}")
    print("=" * 68)

    if online:
        import httpx

        snap = httpx.get(f"{url}/api/snapshot", timeout=5.0).json()
        hw = snap.get("integrations_panel", {}).get("hardware_cookbook", {})
        chat_hub = snap.get("chat_hub", {})
        ctx = chat_hub.get("context_panel", {})
        sessions = chat_hub.get("sessions", [])
        print(f"  Server Status     : ONLINE ({url})")
        print(f"  OpenAI API Base   : {url}/v1  (models & SSE /v1/chat/completions)")
        print(f"  Active Workspace  : {snap.get('workspace_root')}")
        print(f"  Active Checkpoint : {ctx.get('model_id')} (SVD steer={ctx.get('steering_scale', 1.25)})")
        print(
            f"  GPU Telemetry     : {hw.get('device_name')} — {hw.get('vram_allocated_mib')} / {hw.get('total_vram_mib')} MiB VRAM"
        )
        print(f"  Saved Threads     : {len(sessions)} persistent SQLite session(s)")
    else:
        import torch
        from feral_llm_client import list_available_local_models

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (CUDA unavailable)"
        ready_models = [m["id"] for m in list_available_local_models() if m["available"]]
        print(f"  Server Status     : OFFLINE ({url} not listening — run `feral` to launch)")
        print(f"  Detected GPU      : {gpu_name}")
        print(f"  Ready Checkpoints : {', '.join(ready_models)}")
    print("=" * 68)


def _run_one_shot(host: str, port: int, prompt_text: str, ws_override: Optional[Path], no_llm: bool) -> None:
    import httpx

    url = f"http://{host}:{port}"
    if _is_port_listening(host, port):
        if ws_override is not None:
            httpx.post(f"{url}/api/workspace/switch", json={"path": str(ws_override)}, timeout=10.0)
        if prompt_text.startswith("/"):
            resp = httpx.post(f"{url}/api/slash/execute", json={"command": prompt_text}, timeout=240.0)
            data = resp.json()
            entry = data.get("entry") or {}
            print(entry.get("content") or data.get("final_answer") or data.get("export_markdown") or data)
            return
        resp = httpx.post(f"{url}/api/chat", json={"message": prompt_text, "max_steps": 5}, timeout=240.0)
        data = resp.json()
        print(data.get("final_answer") or data)
        return

    from server_command_center import SANDBOX_WORKSPACE, FeralCommandCenter

    target_ws = ws_override or SANDBOX_WORKSPACE
    center = FeralCommandCenter(workspace_root=target_ws, load_llm=not no_llm)
    try:
        if prompt_text.startswith("/"):
            res = center.execute_slash_command(prompt_text)
            entry = res.get("entry") or {}
            print(entry.get("content") or res.get("final_answer") or res.get("export_markdown") or res)
        else:
            res = center.execute_chat_mission(user_message=prompt_text, max_steps=5)
            print(res.get("final_answer") or "")
    finally:
        center.close()


def _run_interactive_repl(host: str, port: int, ws_override: Optional[Path], no_llm: bool) -> None:
    import httpx

    url = f"http://{host}:{port}"
    use_remote = _is_port_listening(host, port)
    center = None

    if use_remote:
        if ws_override is not None:
            httpx.post(f"{url}/api/workspace/switch", json={"path": str(ws_override)}, timeout=10.0)
        print(f"Connected to live Feral Studio server at {url}")
    else:
        from server_command_center import SANDBOX_WORKSPACE, FeralCommandCenter

        target_ws = ws_override or CALLER_CWD
        print(f"Booting local Feral REPL in workspace `{target_ws}`...")
        center = FeralCommandCenter(workspace_root=target_ws, load_llm=not no_llm)

    print("Type `/help` or any `/command`, `@path/to/file`, or `exit` to quit.\n")
    try:
        while True:
            try:
                line = input("feral> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            if line.lower() in ("exit", "quit", "/quit", "/exit"):
                break
            if line.lower() == "/help":
                print(
                    "Commands: /research, /think, /fast, /fix, /map, /run, /kb, /agent, "
                    "/new, /export, /workspace, /compact, /steer, /model, /rollback, /clear"
                )
                continue

            if use_remote:
                if line.startswith("/"):
                    r = httpx.post(f"{url}/api/slash/execute", json={"command": line}, timeout=240.0).json()
                    ans = (r.get("entry") or {}).get("content") or r.get("final_answer") or r.get("export_markdown") or f"[{r.get('status')}]"
                else:
                    r = httpx.post(f"{url}/api/chat", json={"message": line, "max_steps": 5}, timeout=240.0).json()
                    ans = r.get("final_answer") or r.get("detail") or ""
            else:
                assert center is not None
                if line.startswith("/"):
                    r = center.execute_slash_command(line)
                    ans = (r.get("entry") or {}).get("content") or r.get("final_answer") or r.get("export_markdown") or f"[{r.get('status')}]"
                else:
                    r = center.execute_chat_mission(user_message=line, max_steps=5)
                    ans = r.get("final_answer") or ""
            print(f"\n{ans}\n")
    finally:
        if center is not None:
            center.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="feral",
        description="Feral — Local Autonomous AI Studio (Qwen3.5-9B + GRPO DoRA on RTX 5070 Ti)",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Subcommand (`status`, `chat`) or one-shot prompt / `/command`; omit to launch Feral Studio UI.",
    )
    parser.add_argument("--here", "-H", action="store_true", help="Target your current terminal working directory as the workspace")
    parser.add_argument("--workspace", "-w", default="", help="Target a specific repository/folder path as the workspace")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--no-llm", action="store_true", help="Boot UI server instantly without loading GPU weights")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser tab on launch")
    parser.add_argument("--version", action="store_true", help="Print Feral version and exit")
    args = parser.parse_args()

    if args.version:
        print(f"Feral Studio v1.2.0 ({REPO_ROOT})")
        return

    ws_override = _resolve_workspace_arg(args.here, args.workspace)
    os.chdir(str(REPO_ROOT))

    joined = " ".join(args.prompt).strip()
    if joined.lower() == "status":
        _print_status(args.host, args.port)
        return

    if joined.lower() == "chat":
        _run_interactive_repl(args.host, args.port, ws_override, args.no_llm)
        return

    if joined:
        _run_one_shot(args.host, args.port, joined, ws_override, args.no_llm)
        return

    # Default mode (`feral`): Launch Feral Studio Web UI
    target_url = f"http://{args.host}:{args.port}"
    if _is_port_listening(args.host, args.port):
        if ws_override is not None:
            import httpx

            r = httpx.post(f"{target_url}/api/workspace/switch", json={"path": str(ws_override)}, timeout=10.0)
            if r.status_code == 200:
                print(f"Switched running Feral Studio workspace -> {ws_override}")
        else:
            print(f"Feral Studio is already running at {target_url}")
        if not args.no_open:
            webbrowser.open(target_url)
        return

    import uvicorn
    from server_command_center import SANDBOX_WORKSPACE, FeralCommandCenter, create_command_center_app

    target_ws = ws_override or SANDBOX_WORKSPACE
    mode_str = "UI preview (--no-llm)" if args.no_llm else "Qwen3.5-9B-GRPO-DoRA + SVD Steering on RTX 5070 Ti"
    print(f"Starting Feral Studio [{mode_str}] -> {target_url} (workspace={target_ws})", flush=True)

    center = FeralCommandCenter(workspace_root=target_ws, load_llm=not args.no_llm)
    app = create_command_center_app(center)

    if not args.no_open:
        threading.Timer(1.0, lambda: webbrowser.open(target_url)).start()

    print(f"Feral Studio online at {target_url} | OpenAI API: {target_url}/v1 (press Ctrl+C to stop)", flush=True)
    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        center.close()


if __name__ == "__main__":
    main()
