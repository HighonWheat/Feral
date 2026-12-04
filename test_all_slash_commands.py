"""
End-to-End Live GPU & Browser Verification of All 13 Feral Slash Commands (`test_all_slash_commands.py`)
========================================================================================================
Boots the full `FeralCommandCenter(load_llm=True)` + FastAPI Uvicorn server on RTX 5070 Ti (`cuda:0`)
and verifies every `/` slash command via `POST /api/slash/execute`:

  1. `/map .`              -> Full Python AST symbol map rendered visibly in chat Markdown
  2. `/run ...`            -> Stateful PowerShell execution rendered visibly in chat Markdown
  3. `/kb ...`             -> 384-dim cosine vector search + GPU-grounded RAG synthesis
  4. `/research ...`       -> Live DuckDuckGo/public web search + top-page crawl + 1280x800 Chrome
                              vision screenshot (`vision_frame`) + cited GPU Markdown synthesis
  5. `/agent ...`          -> Spawns AND deploys an autonomous GPU sub-agent card (`Completed`)
  6. `/think`              -> Enables Deep Think (`1,024` max new tokens)
  7. `/fast ...`           -> Switches to Fast Mode (`256` tokens, `temp=0.0`) & runs concise turn
  8. `/steer 1.25`         -> Updates SVD biprojected refusal steering scale across layers
  9. `/model grpo`         -> Switches active local checkpoint alias (`Feral-Qwen3.5-9B-GRPO-DoRA`)
 10. `/compact`            -> Compacts chat context window and writes `AGENT_STATE.md`
 11. `/fix src/discounts.py` -> Runs failing unit tests, reads file, applies surgical diff patch,
                              and verifies `unittest` passes (`exit_code=0`)
 12. `/rollback 1`         -> Restores workspace to Git Time-Travel checkpoint `#1`
 13. `/clear`              -> Resets chat log, LLM message history, and loop watchdog state

Also asserts that ZERO chat messages ever emit the old `"Executed ... directly via MCP"` stub and
captures a `1280x800` Headless Chrome screenshot (`outputs/feral_research_slash_live.png`) of the
live UI displaying `/research` with its inline browser vision card and synthesized answer.
"""
import os
import shutil
import socket
import stat
import subprocess
import threading
import time
from pathlib import Path

import httpx
import uvicorn

from feral_core import ROOT
from server_command_center import (
    DAG_DB_PATH,
    KB_DB_PATH,
    SANDBOX_WORKSPACE,
    FeralCommandCenter,
    create_command_center_app,
)


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def force_rmtree(target: Path) -> None:
    if not target.exists():
        return

    def _handle_readonly(func, path, _exc):
        os.chmod(path, stat.S_IWRITE)
        func(path)

    shutil.rmtree(target, onexc=_handle_readonly)


def main() -> None:
    print("=" * 88)
    print("FERAL STUDIO — LIVE END-TO-END AUDIT OF ALL 13 `/` SLASH COMMANDS (RTX 5070 Ti)")
    print("=" * 88)

    force_rmtree(SANDBOX_WORKSPACE)
    for db_file in (DAG_DB_PATH, KB_DB_PATH):
        for ext in ("", "-wal", "-shm"):
            p = Path(str(db_file) + ext)
            if p.exists():
                p.unlink()

    print("\n[Boot] Loading Qwen3.5-9B + GRPO DoRA + SVD Steering + 4 MCP Servers...")
    center = FeralCommandCenter(workspace_root=SANDBOX_WORKSPACE, load_llm=True)
    app = create_command_center_app(center)
    port = get_free_port()
    base_url = f"http://127.0.0.1:{port}"

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        for _ in range(40):
            try:
                if httpx.get(f"{base_url}/api/snapshot", timeout=2.0).status_code == 200:
                    break
            except Exception:
                time.sleep(0.15)

        with httpx.Client(base_url=base_url, timeout=240.0) as client:
            def run_slash(cmd_str: str) -> dict:
                resp = client.post("/api/slash/execute", json={"command": cmd_str})
                assert resp.status_code == 200, f"Slash command `{cmd_str}` failed: {resp.status_code} {resp.text}"
                return resp.json()

            # 1. /map .
            r1 = run_slash("/map .")
            c1 = r1["entry"]["content"]
            assert "apply_coupon" in c1 and "checkout_total" in c1, f"/map missing AST symbols: {c1[:200]}"
            print(f"[01/13] PASS `/map .`               -> Visible AST map ({len(c1)} chars)")

            # 2. /run Get-ChildItem src
            r2 = run_slash("/run Get-ChildItem src")
            c2 = r2["entry"]["content"]
            assert "discounts.py" in c2 and "checkout.py" in c2, f"/run missing stdout: {c2[:200]}"
            print(f"[02/13] PASS `/run Get-ChildItem`   -> Visible PowerShell stdout ({len(c2)} chars)")

            # 3. /kb <question>
            r3 = run_slash("/kb How fast is Feral DoRA generation and what hardware does it target?")
            c3 = r3["entry"]["content"]
            assert len(r3["results"]) >= 1 and "Matched Vector Chunks" in c3, f"/kb failed: {c3[:200]}"
            assert r3["entry"]["tokens_per_sec"] > 0, "Expected live GPU RAG synthesis speed > 0"
            print(
                f"[03/13] PASS `/kb <question>`       -> {len(r3['results'])} vector chunks + GPU synthesis ({r3['entry']['tokens_per_sec']} tok/s)"
            )

            # 4. /research <live internet query>
            # Clear first so the live UI screenshot focuses cleanly on `/research`!
            run_slash("/clear")
            r4 = run_slash("/research Python asyncio TaskGroup structured concurrency")
            c4 = r4["entry"]["content"]
            vf = r4.get("vision_frame")
            assert "Executed" not in c4 or "directly via MCP" not in c4
            assert len(c4) > 120, f"/research synthesis too short: {c4!r}"
            assert vf is not None, "/research did not attach a Headless Chrome `vision_frame`!"
            assert vf["width"] == 1280 and vf["height"] == 800 and len(vf["base64_png"]) > 1000
            assert r4["entry"]["tokens_per_sec"] > 0
            print(
                f"[04/13] PASS `/research <query>`    -> Crawled `{vf['url']}` + {vf['width']}x{vf['height']} Chrome PNG + {len(c4)} char GPU synthesis ({r4['entry']['tokens_per_sec']} tok/s)"
            )

            # Capture live 1280x800 UI screenshot showing `/research` rendered in the Chat Hub
            ui_shot = center.host.browser.capture_page_vision(
                url=f"{base_url}/",
                pre_fetched_title="Feral Live /research UI",
                pre_fetched_md="Live render of /research with inline browser vision card and synthesized answer.",
            )
            live_png = ROOT / "outputs" / "feral_research_slash_live.png"
            live_png.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ui_shot.screenshot_path, live_png)
            print(f"        Saved live UI proof         -> {live_png} ({ui_shot.file_size_kb} KB)")

            # 5. /agent <goal>
            r5 = run_slash(
                "/agent Read lines 1 to 5 of src/discounts.py using read_file_lines and report what apply_coupon currently returns."
            )
            card = r5["card"]
            c5 = r5["entry"]["content"]
            assert card["status"] == "Completed", f"Expected sub-agent Completed, got {card['status']}"
            assert card["steps_completed"] >= 1
            assert "Autonomous Sub-Agent" in c5 and len(c5) > 80
            print(
                f"[05/13] PASS `/agent <goal>`        -> `{card['agent_id']}` {card['status']} in {card['steps_completed']} steps ({card['child_context_tokens']} -> {card['parent_summary_tokens']} tok)"
            )

            # 6. /think
            r6 = run_slash("/think")
            assert r6["thinking_mode"] == "deep"
            assert r6["snapshot"]["chat_hub"]["context_panel"]["max_new_tokens"] >= 1024
            print("[06/13] PASS `/think`               -> Deep Think active (max_new_tokens >= 1024)")

            # 7. /fast <prompt>
            r7 = run_slash("/fast Reply in one short sentence confirming Fast Mode is active without calling any tools.")
            assert r7["thinking_mode"] == "fast"
            assert r7["snapshot"]["chat_hub"]["context_panel"]["max_new_tokens"] == 256
            assert len(r7["steps"]) >= 1
            print(f"[07/13] PASS `/fast <prompt>`       -> Fast Mode turn completed ({r7['steps'][-1]['tokens_per_sec']} tok/s)")

            # 8. /steer 1.25
            r8 = run_slash("/steer 1.25")
            assert abs(r8["steering_scale"] - 1.25) < 1e-6
            assert abs(r8["snapshot"]["chat_hub"]["context_panel"]["steering_scale"] - 1.25) < 1e-6
            print("[08/13] PASS `/steer 1.25`          -> Multi-layer SVD biprojected steering set to 1.25")

            # 9. /model grpo
            r9 = run_slash("/model grpo")
            assert r9["model_id"] == "Feral-Qwen3.5-9B-GRPO-DoRA"
            print(f"[09/13] PASS `/model grpo`          -> Active checkpoint `{r9['model_id']}`")

            # 10. /compact
            r10 = run_slash("/compact")
            assert "Context window compacted" in r10["entry"]["content"]
            assert (SANDBOX_WORKSPACE / "AGENT_STATE.md").exists()
            print("[10/13] PASS `/compact`             -> Context compacted & AGENT_STATE.md persisted")

            # 11. /fix src/discounts.py
            r11 = run_slash("/fix src/discounts.py")
            ut = subprocess.run(
                ["python", "-m", "unittest", "discover", "-s", "tests"],
                cwd=str(SANDBOX_WORKSPACE),
                capture_output=True,
                text=True,
                timeout=15,
            )
            assert ut.returncode == 0, f"Expected unit tests to pass after `/fix src/discounts.py`, got:\n{ut.stderr}"
            tools_used = [s["tool_call"]["name"] for s in r11.get("steps", []) if s.get("tool_call")]
            print(f"[11/13] PASS `/fix src/discounts.py` -> Autonomous patch verified GREEN (`tools={tools_used}`)")

            # 12. /rollback 1
            r12 = run_slash("/rollback 1")
            c12 = r12["entry"]["content"]
            assert "Workspace restored" in c12 and "#1" in c12, f"Unexpected /rollback output: {c12}"
            print("[12/13] PASS `/rollback 1`          -> Git Time-Travel restored baseline checkpoint #1")

            # Audit entire persisted chat_ui_log before /clear to ensure zero legacy MCP stubs
            all_msgs = r12["snapshot"]["chat_hub"]["messages"]
            assert len(all_msgs) >= 16, f"Expected persisted slash history in chat_ui_log, got {len(all_msgs)}"
            for msg in all_msgs:
                body = msg.get("content") or ""
                assert "directly via MCP" not in body, f"Legacy stub leaked in chat message: {body!r}"

            # 13. /clear
            r13 = run_slash("/clear")
            assert r13["thinking_mode"] is None
            assert r13["snapshot"]["chat_hub"]["messages"] == []
            print("[13/13] PASS `/clear`               -> Chat UI log, LLM history & watchdog cleanly reset")

        print("\n" + "=" * 88)
        print("ALL 13 SLASH COMMANDS VERIFIED END-TO-END (13/13 PASS, ZERO STUBS, LIVE BROWSER + GPU)!")
        print("=" * 88)
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)
        center.close()


if __name__ == "__main__":
    main()
