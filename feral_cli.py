"""
Feral Global Terminal CLI (`feral_cli.py`)
==========================================
Entry point for the `feral` terminal command (`pyproject.toml` -> `feral = "feral_cli:main"`).

Usage from any directory in PowerShell, Command Prompt, or Windows Terminal:
  - `feral`                  : Launches Feral Studio on http://127.0.0.1:8765 and opens your browser
                               (if already running on that port, opens the existing session cleanly).
  - `feral --no-llm`         : Launches the UI instantly without loading 9B GPU weights.
  - `feral --no-open`        : Starts the server without opening a browser tab.
  - `feral --port 8765`      : Custom port.
  - `feral "your prompt"`    : Runs a quick one-shot prompt directly in the terminal.
"""
import argparse
import os
import socket
import sys
import threading
import webbrowser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _is_port_listening(host: str, port: int) -> bool:
    check_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((check_host, port)) == 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="feral",
        description="Feral — Local Autonomous AI Studio (Qwen3.5-9B + GRPO DoRA on RTX 5070 Ti)",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Optional one-shot prompt to run directly in the terminal; omit to launch Feral Studio UI.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--no-llm", action="store_true", help="Boot UI server instantly without loading GPU weights")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser tab on launch")
    parser.add_argument("--version", action="store_true", help="Print Feral version and exit")
    args = parser.parse_args()

    if args.version:
        print(f"Feral Studio v1.1.0 ({REPO_ROOT})")
        return

    os.chdir(str(REPO_ROOT))

    # One-shot CLI prompt mode: `feral "explain how checkout_total works"`
    joined_prompt = " ".join(args.prompt).strip()
    if joined_prompt:
        import httpx

        url = f"http://{args.host}:{args.port}"
        if _is_port_listening(args.host, args.port):
            resp = httpx.post(f"{url}/api/chat", json={"message": joined_prompt, "max_steps": 5}, timeout=180.0)
            data = resp.json()
            print(data.get("final_answer") or data)
            return

        from feral_llm_client import FeralLLMClient

        client = FeralLLMClient()
        turn = client.generate_turn([{"role": "user", "content": joined_prompt}])
        print(turn.final_answer or turn.raw_text)
        return

    # Default mode (`feral`): Launch Feral Studio Web UI
    target_url = f"http://{args.host}:{args.port}"
    if _is_port_listening(args.host, args.port):
        print(f"Feral Studio is already running at {target_url}")
        if not args.no_open:
            webbrowser.open(target_url)
        return

    import uvicorn
    from server_command_center import SANDBOX_WORKSPACE, FeralCommandCenter, create_command_center_app

    mode_str = "UI preview (--no-llm)" if args.no_llm else "Qwen3.5-9B-GRPO-DoRA + SVD Steering on RTX 5070 Ti"
    print(f"Starting Feral Studio [{mode_str}] -> {target_url}", flush=True)

    center = FeralCommandCenter(workspace_root=SANDBOX_WORKSPACE, load_llm=not args.no_llm)
    app = create_command_center_app(center)

    if not args.no_open:
        threading.Timer(1.0, lambda: webbrowser.open(target_url)).start()

    print(f"Feral Studio online at {target_url} (press Ctrl+C to stop)", flush=True)
    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        center.close()


if __name__ == "__main__":
    main()
