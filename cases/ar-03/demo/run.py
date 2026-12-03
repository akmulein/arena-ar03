"""Run two natural-language tasks in native Hermes, or verify the saved demonstration."""

import argparse
import contextlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CASE = Path(__file__).resolve().parents[1]
ROOT = CASE.parents[1]
DEMO = Path(__file__).resolve().parent
SKILL = CASE / "skills/ar03-tables"
HELPER = SKILL / "scripts/recognize.py"
PYTHON = ROOT / ".venv/bin/python"
sys.path.insert(0, str(ROOT))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def helper(arguments):
    environment = {key: os.environ[key] for key in (
        "PATH", "HOME", "LANG", "LC_ALL", "TMPDIR",
    ) if key in os.environ}
    result = subprocess.run(
        [str(PYTHON), "-B", str(HELPER), *map(str, arguments)],
        capture_output=True, text=True, timeout=660, env=environment,
    )
    if result.returncode:
        # Library diagnostics are not an agent tool response.
        raise RuntimeError("S08/verification helper failed; no successful result was recorded")
    return json.loads(result.stdout)


def verification(task, output):
    args = ["--verify", output / "answers" / f"{task['image_id']}.json",
            "--source-image", DEMO / task["image"], "--require-tables"]
    if task.get("reference"):
        args.extend(["--reference", DEMO / task["reference"]])
    return helper(args)


def calls(messages):
    for message in messages:
        items = message.get("tool_calls") or []
        if isinstance(items, str):
            items = json.loads(items)
        yield from items


def check_saved(output):
    tasks = json.loads((DEMO / "tasks.json").read_text())["tasks"]
    summary = json.loads((output / "summary.json").read_text())
    sessions = json.loads((output / "sessions.json").read_text())
    if summary["status"] != "complete" or len(tasks) != 2 or len(sessions) != 2:
        raise ValueError("the two-task demonstration is incomplete")
    verified = []
    for task, session in zip(tasks, sessions, strict=True):
        image_id = task["image_id"]
        measured = verification(task, output)
        saved = json.loads((output / "checks" / f"{image_id}.json").read_text())
        if measured != saved or not measured["valid"] or not measured["nonempty_cells"]:
            raise ValueError("saved verification does not match the actual recognition artifact")
        messages = session["messages"]
        if not any(m["role"] == "user" and m["content"] == task["request"] for m in messages):
            raise ValueError("the natural-language task is missing from the native trace")
        observed = list(calls(messages))
        call_positions = []
        for name, arguments in (
            ("skill_view", {"name": "ar03-tables"}),
            ("ar03_recognize", {"image_id": image_id}),
            ("ar03_verify", {"image_id": image_id}),
        ):
            matching = [c for c in observed if c["function"]["name"] == name and all(
                json.loads(c["function"]["arguments"]).get(k) == v for k, v in arguments.items()
            )]
            if not matching:
                raise ValueError(f"missing actual tool call: {name}")
            call_positions.append(min(observed.index(call) for call in matching))
            returned = [m for m in messages if m["role"] == "tool" and
                        m.get("tool_call_id") in {c["id"] for c in matching}]
            if not returned:
                raise ValueError(f"missing native tool result: {name}")
            if name == "ar03_verify" and not any(
                json.loads(m["content"]) == measured for m in returned
            ):
                raise ValueError("the agent did not receive the measured verification")
        if call_positions != sorted(call_positions):
            raise ValueError("the skill must be read before recognition and verification")
        verified.append({"image_id": image_id, **measured})
    return {"status": "verified", "tasks": verified, "native_harness": "Hermes",
            "skill_loaded": True, "recognition_and_verification_tools_called": True}


def run(resources, output):
    source = resources / "researcher-runtime/hermes"
    sys.path[:0] = [str(source), str(CASE / "deploy")]
    profile = importlib.import_module("researcher")
    operator = importlib.import_module("operatorctl")
    key = operator.research_key()
    dotenv = importlib.import_module("dotenv").dotenv_values(ROOT / ".env", interpolate=False)
    interface = os.environ.get("AR03_LLM_INTERFACE", dotenv.get("AR03_LLM_INTERFACE") or "")
    for name in ("AR03_LLM_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        os.environ.pop(name, None)
    tasks = json.loads((DEMO / "tasks.json").read_text())["tasks"]
    output.mkdir(parents=True, exist_ok=False)
    transcripts, outcomes, recognized, attempted = [], [], {}, set()

    def scrub(value):
        if isinstance(value, dict):
            return {k: ("[BINARY DISPLAY ID OMITTED]" if k == "display_identity" else scrub(v))
                    for k, v in value.items()}
        if isinstance(value, list):
            return [scrub(v) for v in value]
        if isinstance(value, str):
            return value.replace(key, "[SECRET OMITTED]").replace(str(Path.home()), "[HOST]")
        return value

    with tempfile.TemporaryDirectory(prefix="ar03-hermes-demo-") as temporary:
        home = Path(temporary)
        shutil.copytree(SKILL, home / "skills/ar03-tables")
        os.environ["HERMES_HOME"] = str(home)
        # Reuse Arena's fixed OpenAI-compatible transport and accounting, not its search loop.
        runtime = importlib.import_module("integrations.hermes.runtime")
        runtime.prepare_home(home, model=profile.MODEL, parameters={})
        with (
            profile.llm_network(interface),
            profile.research_usage(output / "llm-usage.json") as usage,
        ):
            state = runtime.install(profile.BASE_URL, 600, api_key=key, model=profile.MODEL)
            skills = importlib.import_module("tools.skills_tool")
            registry = importlib.import_module("tools.registry").registry
            toolsets = importlib.import_module("toolsets")
            toolsets.create_custom_toolset(
                "ar03_skill_read", "Read the table recognition skill",
                tools=["skills_list", "skill_view"],
            )
            original_view = registry.get_entry("skill_view").handler

            def read_skill(args, **kwargs):
                if args.get("name") != "ar03-tables":
                    return json.dumps({"error": "Only ar03-tables is installed for this demo"})
                return original_view(args, **kwargs)

            registry.get_entry("skill_view").handler = read_skill
            del skills  # Import registers the native discovery tools.
            active = None

            def recognize(args, **kwargs):
                image_id = args.get("image_id")
                if active is None or image_id != active["image_id"]:
                    return json.dumps({"error": "Use the image named in the current task"})
                if image_id not in recognized:
                    if image_id in attempted:
                        return json.dumps({"error": "Recognition already failed; do not retry"})
                    attempted.add(image_id)
                    result = helper([
                        "--image", DEMO / active["image"], "--output",
                        output / "answers" / f"{image_id}.json", "--resources", resources,
                    ])
                    result["output"] = f"answers/{image_id}.json"
                    recognized[image_id] = result
                    print(f"S08 {image_id}: {result['tables']} tables", file=sys.stderr, flush=True)
                return json.dumps(recognized[image_id])

            def verify(args, **kwargs):
                image_id = args.get("image_id")
                if active is None or image_id != active["image_id"] or image_id not in recognized:
                    return json.dumps({"error": "Recognize the current image before verification"})
                result = verification(active, output)
                save(output / "checks" / f"{image_id}.json", result)
                return json.dumps(result)

            for name, handler, description in (
                ("ar03_recognize", recognize, "Run frozen S08 and save full JSON for this page."),
                ("ar03_verify", verify, "Verify the saved recognition result for this page."),
            ):
                registry.register(name=name, toolset="ar03_demo", schema={
                    "name": name, "description": description, "parameters": {
                        "type": "object", "properties": {"image_id": {
                            "type": "string", "enum": [task["image_id"] for task in tasks],
                        }}, "required": ["image_id"], "additionalProperties": False,
                    },
                }, handler=handler)
            database = importlib.import_module("hermes_state").SessionDB(db_path=home / "state.db")
            try:
                for active in tasks:
                    print(f"Hermes task: {active['image_id']}", file=sys.stderr, flush=True)
                    agent = importlib.import_module("run_agent").AIAgent(
                        model=profile.MODEL, base_url=runtime.CONFIG_BASE_URL, api_key="arena",
                        provider="custom", api_mode="chat_completions", session_db=database,
                        enabled_toolsets=["ar03_skill_read", "ar03_demo"], max_iterations=8,
                        max_tokens=1600, cwd=str(home),
                        skip_memory=True, skip_background_review=True,
                        skip_context_files=True, load_soul_identity=False, save_trajectories=False,
                        quiet_mode=True, verbose_logging=False,
                    )
                    try:
                        result = agent.run_conversation(active["request"], system_message=(
                            "You are an assistant demonstrating a table recognition skill. "
                            "Available skill: ar03-tables. Read it with skill_view first, "
                            "then wait for its result before calling recognition in a later turn. "
                            "Use tools to fulfill the request and report only observed results. "
                            "Reply in Russian. Do not change code or start an evolution campaign."
                        ))
                        state.check()
                        if not result.get("completed") or result.get("failed"):
                            raise RuntimeError("Hermes did not complete the task")
                    finally:
                        agent.close()
                        exported = database.export_session(
                            agent.session_id, include_compacted=True, include_inactive=True,
                        )
                        transcripts.append(scrub(exported))
                        save(output / "sessions.json", transcripts)
                    outcomes.append({"image_id": active["image_id"],
                                     "response": scrub(result["final_response"]),
                                     "recognition": recognized.get(active["image_id"])})
                    save(output / "sessions.json", transcripts)
            finally:
                importlib.import_module("agent.title_generator").wait_for_title_upgrades(timeout=30)
                database.close()
            usage["status"] = "finished"
        summary = {"status": "complete", "model": profile.MODEL, "harness": "Hermes",
                   "hermes_revision": runtime.REVISION, "solver": "S08", "tasks": outcomes,
                   "note": "Independent skill demo; not a campaign evaluation or a new solution."}
        save(output / "summary.json", summary)
    return check_saved(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources", type=Path)
    parser.add_argument("--output", type=Path, default=DEMO / "recorded")
    parser.add_argument("--check-saved", action="store_true")
    args = parser.parse_args()
    if not args.check_saved and args.resources is None:
        parser.error("--resources is required for the live demo")
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = check_saved(args.output) if args.check_saved else run(
                args.resources.resolve(), args.output.resolve(),
            )
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except Exception as error:
        failure = {"status": "failed", "error_type": type(error).__name__}
        if args.output.is_dir() and not args.check_saved:
            save(args.output / "failure.json", failure)
        print(json.dumps(failure), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
