"""AR-03 profile for Arena's Hermes researcher; tools stay in the existing sandbox."""

import argparse
import contextlib
import json
import logging
import os
import platform
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from functools import wraps
from importlib import import_module
from pathlib import Path
from urllib.parse import urlsplit

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
BASE_URL = "https://litellm-backend.deeppavlov.ai/v1"
API_KEY_ENV = "AR03_LLM_API_KEY"
INTERFACE_ENV = "AR03_LLM_INTERFACE"
CONTAINER = "ar03-isolated-researcher-1"
PROFILE = Path(__file__).with_name("researcher.yaml")


@contextlib.contextmanager
def llm_network(interface=None):
    """Optionally bind only the fixed LiteLLM endpoint to a macOS interface."""
    interface = (os.environ.pop(INTERFACE_ENV, "") if interface is None else interface).strip()
    if not interface:
        yield
        return
    if platform.system() != "Darwin":
        raise ValueError("AR03_LLM_INTERFACE is supported only on macOS")
    try:
        index = socket.if_nametoindex(interface)
    except OSError:
        raise ValueError("Unknown LLM network interface") from None
    if not index:
        raise ValueError("Unknown LLM network interface")
    # SSL must inherit the original socket class, also after this context is closed.
    import_module("ssl")
    original_socket, original_resolve = socket.socket, socket.getaddrinfo
    host = urlsplit(BASE_URL).hostname
    destinations = set()

    def resolve(name, port, *args, **kwargs):
        result = original_resolve(name, port, *args, **kwargs)
        if name in (host, host.encode()) and port in (443, "443", "https"):
            # Capture actual resolutions, including fresh answers and async DNS lookups.
            destinations.update((row[0], row[4][0], row[4][1]) for row in result)
        return result

    class ProviderSocket(original_socket):
        def bind_provider(self, address):
            if isinstance(address, tuple) and len(address) >= 2 and (
                self.family, address[0], address[1]
            ) in destinations:
                level, option = ((socket.IPPROTO_IP, 25) if self.family == socket.AF_INET
                                 else (socket.IPPROTO_IPV6, 125))
                self.setsockopt(level, option, index)

        def connect(self, address):
            self.bind_provider(address)
            return super().connect(address)

        def connect_ex(self, address):
            self.bind_provider(address)
            return super().connect_ex(address)

    socket.socket, socket.getaddrinfo = ProviderSocket, resolve
    try:
        yield
    finally:
        socket.socket, socket.getaddrinfo = original_socket, original_resolve


def take_key():
    value = os.environ.pop(API_KEY_ENV, "").strip()
    if not value or len(value) > 4096 or "\n" in value or "\r" in value:
        raise ValueError(f"Set {API_KEY_ENV} in the operator environment")
    return value


def docker_environment():
    """Only Docker client configuration is inherited; no provider credentials."""
    return {key: os.environ[key] for key in (
        "PATH", "DOCKER_HOST", "DOCKER_CONFIG", "LANG", "LC_ALL", "TMPDIR",
    ) if key in os.environ}


def docker_json(script, payload):
    try:
        result = subprocess.run(
            ["docker", "exec", "--user", "10001:10001", "-i", CONTAINER,
             "python", "-I", "-c", script],
            input=json.dumps(payload), text=True, capture_output=True, check=True,
            timeout=90, env=docker_environment(),
        )
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        raise RuntimeError("Researcher container operation failed") from None


_WORKTREE_SCRIPT = '''
import json, os, subprocess, sys, uuid
from pathlib import Path
p = json.load(sys.stdin)
def git(args, cwd):
    return subprocess.run(['git','-c','safe.directory='+str(cwd),'-c','safe.directory=/workspace',
                           '-c','core.hooksPath=/dev/null','-c','core.fsmonitor=false',*args],
                          cwd=cwd, capture_output=True, text=True, check=True, timeout=30)
if p['operation'] == 'create':
    cwd = p['cwd']
    if not (cwd == '/workspace' or cwd.startswith('/workspace/')):
        raise ValueError('Worktrees require the research workspace')
    root = git(['rev-parse','--show-toplevel'],cwd).stdout.strip()
    commit = git(['rev-parse','HEAD'],cwd).stdout.strip()
    token = uuid.uuid4().hex
    path = Path(root)/'.worktrees'/('subagent-'+token)
    path.parent.mkdir(exist_ok=True)
    ignore = Path(root)/'.gitignore'
    text = ignore.read_text() if ignore.exists() else ''
    if '.worktrees/' not in text.splitlines():
        with ignore.open('a') as f:
            f.write(('\\n' if text and not text.endswith('\\n') else '')+'.worktrees/\\n')
    branch = 'hermes-subagent/'+token
    git(['worktree','add','-b',branch,str(path),'HEAD'],cwd)
    git(['config','--global','--add','safe.directory',str(path)],cwd)
    print(json.dumps({'path':str(path),'branch':branch,'repo_root':root,'base_commit':commit}))
else:
    info = p['info']; path = info['path']
    if not path.startswith('/workspace/'):
        raise ValueError('Worktree path outside research workspace')
    result = {'path':path,'branch':info.get('branch',''),'commits':0,'dirty':False,'pruned':False}
    if not os.path.isdir(path):result['pruned']=True
    else:
        result['commits']=int(git(['rev-list','--count',info['base_commit']+'..HEAD'],path).stdout)
        result['dirty']=bool(git(['status','--porcelain','--untracked-files=normal'],path).stdout)
        if p['prune'] and not result['commits'] and not result['dirty']:
            git(['worktree','remove',path],info['repo_root'])
            git(['branch','-D',info['branch']],info['repo_root'])
            result['pruned']=True
    print(json.dumps(result))
'''


def install_tools():
    """Reuse Hermes command/file handling, replacing only its execution transport."""
    os.environ.update(TERMINAL_ENV="docker", TERMINAL_CWD="/workspace")
    terminal = import_module("tools.terminal_tool")
    lifecycle = import_module("tools.terminal_tool_lifecycle")
    backends = import_module("tools.terminal_tool_backends")
    base = import_module("tools.environments.base").BaseEnvironment
    popen = import_module("tools.environments.base_output")._popen_bash

    class ResearchEnvironment(base):
        def __init__(self, cwd, timeout):
            super().__init__(cwd=cwd, timeout=timeout)
            self.init_session()

        def _run_bash(self, command, *, login=False, timeout=120, stdin_data=None):
            argv = ["docker", "exec", "--user", "10001:10001"]
            if stdin_data is not None:
                argv.append("-i")
            argv.extend(["--workdir", "/workspace", CONTAINER, "/bin/bash",
                         "-lc" if login else "-c", command])
            return popen(argv, stdin_data, env=docker_environment())

        def cleanup(self):
            # BaseEnvironment snapshots belong to this tool session, not the container lifecycle.
            names = " ".join(shlex.quote(p) for p in [self._snapshot_path, self._cwd_file])
            process = self._run_bash("rm -f -- " + names, timeout=10)
            self._wait_for_process(process, timeout=10)

    def factory(config, env_type, *, cwd="/workspace", timeout=600, **kwargs):
        # Even a host-local internal request must never fall back to host execution.
        return ResearchEnvironment(cwd=cwd or "/workspace", timeout=timeout)

    def backend_factory(env_type, image="", cwd="/workspace", timeout=600, **kwargs):
        # Prompt-time OS probes bypass the configured factory in native Hermes.
        return factory({}, env_type, cwd=cwd, timeout=timeout)

    if terminal._active_environments:
        raise RuntimeError("Research tools must be configured before creating environments")
    terminal._create_configured_env = lifecycle._create_configured_env = factory
    backends._create_environment = backend_factory
    child = import_module("tools.delegate_tool_child_run")
    trees = import_module("tools.subagent_worktree")

    def create(parent, task_id, subagent_id):
        cwd = terminal.get_session_cwd(task_id) or getattr(parent, "cwd", None) or "/workspace"
        return docker_json(_WORKTREE_SCRIPT, {"operation": "create", "cwd": str(cwd)})

    def finalize(info, *, prune=True):
        return docker_json(_WORKTREE_SCRIPT, {"operation": "finalize", "info": info,
                                             "prune": prune})

    child._create_isolated_worktree = create
    trees.finalize_subagent_worktree = finalize

    # These tools must not turn their trusted host interpreter into a network bypass.
    # Their schemas remain visible; the current researcher egress policy is explicit.
    import_module("tools.web_tools")
    registry = import_module("tools.registry").registry

    def blocked_web(*args, **kwargs):
        return json.dumps({"error": "Web access is blocked by the existing researcher egress "
                           "policy. Use permitted local sources."})

    async def blocked_web_async(*args, **kwargs):
        return blocked_web()

    for name, handler in [("web_search", blocked_web), ("web_extract", blocked_web_async)]:
        entry = registry.get_entry(name)
        if entry is None:
            raise RuntimeError("Pinned Hermes web tools are unavailable")
        entry.handler, entry.check_fn, entry.requires_env = handler, lambda: True, []


class LLMCheckError(RuntimeError):
    """Sanitized diagnostics safe for the operator CLI."""


def check_connection(*, client_factory=None):
    """Two small synthetic completion turns; no data, candidates or evolution."""
    key = take_key()
    started, client, transport = time.monotonic(), None, None
    previous_logging = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        factory = client_factory or import_module("openai").OpenAI
        # Match the native Hermes transport; do not inherit proxy environment settings.
        transport = import_module("httpx").Client(trust_env=False, timeout=600.0)
        client = factory(api_key=key, base_url=BASE_URL, max_retries=0, timeout=600.0,
                         http_client=transport)
        if MODEL not in {model.id for model in client.models.list().data}:
            raise ValueError("The fixed DeepSeek model is unavailable to this key")
        tools = [{"type": "function", "function": {"name": "arena_echo",
                  "description": "Return the supplied synthetic check value.", "parameters": {
                      "type": "object", "properties": {"value": {"type": "string"}},
                      "required": ["value"], "additionalProperties": False}}}]
        messages = [{"role": "user", "content": "Call arena_echo with value AR03_TOOL_CHECK. "
                     "After its result, reply only with that exact value."}]
        first = client.chat.completions.create(
            model=MODEL, messages=messages, tools=tools,
            tool_choice="auto",
            stream=False, max_tokens=512,
        )
        message = first.choices[0].message
        if not message.tool_calls or len(message.tool_calls) != 1:
            raise ValueError("The model did not make the requested tool call")
        call = message.tool_calls[0]
        if call.function.name != "arena_echo" or json.loads(call.function.arguments) != {
            "value": "AR03_TOOL_CHECK"
        }:
            raise ValueError("The tool call did not follow the synthetic contract")
        messages.extend([message.model_dump(exclude_none=True), {
            "role": "tool", "tool_call_id": call.id, "content": "AR03_TOOL_CHECK",
        }])
        second = client.chat.completions.create(
            model=MODEL, messages=messages, tools=tools, tool_choice="none", stream=False,
            max_tokens=512,
        )
        answer = second.choices[0].message
        if answer.tool_calls or (answer.content or "").strip() != "AR03_TOOL_CHECK":
            raise ValueError("The model did not complete the tool-result conversation")
        usage = {name: 0 for name in ("prompt_tokens", "completion_tokens", "total_tokens")}
        complete = True
        for response in [first, second]:
            for name in usage:
                count = getattr(getattr(response, "usage", None), name, None)
                if type(count) is int and count >= 0:
                    usage[name] += count
                else:
                    complete = False
        return {"model": MODEL, "base_url": BASE_URL, "tool_calling": True, "multi_step": True,
                "usage": usage, "usage_complete": complete,
                "seconds": time.monotonic() - started}
    except Exception as error:
        status = getattr(error, "status_code", None)
        suffix = f", HTTP {status}" if type(status) is int else ""
        cause = f", cause={type(error.__cause__).__name__}" if error.__cause__ else ""
        reason = f"DeepSeek connection check failed ({type(error).__name__}{suffix}{cause})"
        raise LLMCheckError(reason) from None
    finally:
        if client is not None:
            with contextlib.suppress(Exception):
                client.close()
        if transport is not None:
            with contextlib.suppress(Exception):
                transport.close()
        logging.disable(previous_logging)


@contextlib.contextmanager
def research_sessions(home, path, *, api_key, usage_path, fresh_context=False):
    """Use Hermes' durable transcript store for root/delegated sessions and resume.

    Native Hermes flushes before model requests/tool side effects and at turn exits.
    Only a small per-invocation manifest is added; messages stay in native state.db.
    """
    home, path = Path(home), Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    previous = sorted(path.parent.glob("run-*.json"), key=lambda p: p.stat().st_mtime_ns)
    resume = None
    for prior in (() if fresh_context else reversed(previous)):
        recorded = json.loads(prior.read_text())
        if recorded.get("root_session_id"):
            resume = recorded["root_session_id"]
            break
    started, lock = time.monotonic(), threading.RLock()
    value = {"model": MODEL, "status": "running", "pid": os.getpid(),
             "started_at": time.time(), "session_database": str(home / "state.db"),
             "usage_file": str(usage_path), "session_ids": [],
             "root_session_id": None, "resume_from": resume}
    lost, undo = threading.Event(), []
    database, root_agent = None, None
    native = import_module("integrations.hermes.runtime")
    original_install = native.install

    def save():
        with lock:
            temporary = path.with_suffix(".pending")
            temporary.write_text(json.dumps({**value, "wall_seconds": time.monotonic() - started},
                                            indent=2) + "\n")
            temporary.chmod(0o600)
            temporary.replace(path)

    def redact(item):
        if isinstance(item, str):
            return item.replace(api_key, "[REDACTED]") if api_key else item
        if isinstance(item, dict):
            return {key: redact(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [redact(value) for value in item]
        return item

    def patch(obj, name, replacement):
        undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, replacement)

    def scrub(method):
        @wraps(method)
        def write(self, *args, **kwargs):
            if method.__name__ == "append_messages_batch":
                rows = kwargs.get("messages", args[1] if len(args) > 1 else [])
                # Hermes stamps native row IDs/UIDs into these same dictionaries.
                # Keep their identity so live deduplication still sees the stamps.
                for row in rows:
                    row.update(redact(row))
                return method(self, *args, **kwargs)
            return method(self, *redact(args), **redact(kwargs))
        return write

    def install(*args, **kwargs):
        nonlocal database, root_agent, resume
        state = original_install(*args, **kwargs)
        agents = import_module("run_agent").AIAgent
        sessions = import_module("hermes_state").SessionDB
        initialize, converse = agents.__init__, agents.run_conversation
        flush = agents._flush_messages_to_session_db
        for name in ("create_session", "append_message", "append_messages_batch"):
            patch(sessions, name, scrub(getattr(sessions, name)))
        home.mkdir(parents=True, exist_ok=True, mode=0o700)
        database = sessions(db_path=home / "state.db")
        if resume and hasattr(database, "resolve_resume_session_id"):
            resume = database.resolve_resume_session_id(resume)
            value["resume_from"] = resume

        def remember(agent, *, durable=False):
            with lock:
                if agent.session_id not in value["session_ids"]:
                    value["session_ids"].append(agent.session_id)
                if agent is root_agent and durable:
                    value["root_session_id"] = agent.session_id
                save()

        @wraps(initialize)
        def initialize_agent(agent, *args, **kwargs):
            nonlocal root_agent
            primary = kwargs.get("platform") != "subagent" and not kwargs.get("side_agent")
            if kwargs.get("session_db") is None:
                kwargs["session_db"] = database
            if primary and resume and not kwargs.get("parent_session_id"):
                kwargs["parent_session_id"] = resume
            initialize(agent, *args, **kwargs)
            if primary:
                root_agent = agent
                agent._ar03_resume_pending = bool(resume)
            remember(agent)

        @wraps(converse)
        def conversation(agent, *args, **kwargs):
            if agent is root_agent and getattr(agent, "_ar03_resume_pending", False):
                agent._ar03_resume_pending = False
                if kwargs.get("conversation_history") is None:
                    kwargs["conversation_history"] = database.get_messages_as_conversation(
                        resume, include_ancestors=True, repair_alternation=True,
                    )
            return converse(agent, *args, **kwargs)

        @wraps(flush)
        def persist(agent, *args, **kwargs):
            try:
                result = flush(agent, *args, **kwargs)
            except Exception:
                lost.set()
                raise
            if result is False:
                lost.set()
            remember(agent, durable=result is True and getattr(agent, "_session_db_created", True))
            return result

        check = state.check

        def checked():
            if lost.is_set():
                raise RuntimeError("Research history could not be persisted")
            check()

        patch(agents, "__init__", initialize_agent)
        patch(agents, "run_conversation", conversation)
        patch(agents, "_flush_messages_to_session_db", persist)
        patch(state, "check", checked)
        return state

    patch(native, "install", install)
    previous_termination = None
    if threading.current_thread() is threading.main_thread():
        def terminate(signum, frame):
            raise KeyboardInterrupt
        previous_termination = signal.signal(signal.SIGTERM, terminate)
    try:
        save()
        yield value
        if lost.is_set():
            raise RuntimeError("Research history could not be persisted")
    except BaseException as error:
        value.update(status="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit))
                     else "failed", error_type=type(error).__name__)
        raise
    finally:
        if value["status"] == "running":
            value["status"] = "failed"
        try:
            if database is not None:
                database.close()
        except Exception as error:
            value.update(status="failed", error_type=type(error).__name__)
            raise
        finally:
            for obj, name, original in reversed(undo):
                setattr(obj, name, original)
            if previous_termination is not None:
                signal.signal(signal.SIGTERM, previous_termination)
            save()


@contextlib.contextmanager
def research_usage(path):
    """Measure every native Hermes SDK call without recording prompts or credentials."""
    from evaluator.reliability import empty_usage, parse_usage

    api = import_module("openai.resources.chat.completions")
    sync, asynchronous = api.Completions.create, api.AsyncCompletions.create
    started, lock = time.monotonic(), threading.Lock()
    value = {"model": MODEL, "usage": empty_usage(), "model_seconds": 0.0,
             "active_requests": 0, "status": "running"}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)

    def save():
        result = {**value, "wall_seconds": time.monotonic() - started,
                  "usage_complete": not value["active_requests"]
                  and not value["usage"]["unreported_attempts"]}
        temporary = path.with_suffix(".pending")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.chmod(0o600)
        temporary.replace(path)

    def begin():
        with lock:
            value["usage"]["attempts"] += 1
            value["usage"]["unreported_attempts"] += 1
            value["active_requests"] += 1
            save()
        return time.monotonic()

    def finish(when, response):
        usage = getattr(response, "usage", None)
        try:
            parsed = parse_usage(usage.model_dump() if hasattr(usage, "model_dump") else usage)
        except (TypeError, ValueError):
            parsed = None
        with lock:
            value["active_requests"] -= 1
            value["model_seconds"] += time.monotonic() - when
            if parsed is not None:
                value["usage"]["unreported_attempts"] -= 1
                for key, count in parsed.items():
                    value["usage"][key] += count
            save()

    def failed(error):
        # Preserve useful transport diagnostics without logging SDK error text or payloads.
        status = getattr(error, "status_code", None)
        with lock:
            value["last_error"] = {
                "type": type(error).__name__,
                "http_status": status if type(status) is int else None,
                "cause_type": type(error.__cause__).__name__ if error.__cause__ else None,
            }

    @wraps(sync)
    def create(*args, **kwargs):
        when, response = begin(), None
        try:
            response = sync(*args, **kwargs)
            return response
        except Exception as error:
            failed(error)
            raise
        finally:
            finish(when, response)

    @wraps(asynchronous)
    async def create_async(*args, **kwargs):
        when, response = begin(), None
        try:
            response = await asynchronous(*args, **kwargs)
            return response
        except Exception as error:
            failed(error)
            raise
        finally:
            finish(when, response)

    api.Completions.create, api.AsyncCompletions.create = create, create_async
    try:
        yield value
    finally:
        with lock:
            if value["status"] == "running":
                value["status"] = "failed"
            save()
        api.Completions.create, api.AsyncCompletions.create = sync, asynchronous


def run(root):
    """Use the unchanged Arena Hermes launcher and evolutionary controller."""
    key = take_key()
    fresh_context = os.environ.pop("AR03_FRESH_CONTEXT", "") == "1"
    root = Path(root).resolve()
    config = json.loads((root / "config.json").read_text())
    home = root / "private/researcher-home"
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.environ["HERMES_HOME"] = str(home)
    install_tools()
    shared = import_module("integrations.hermes.researcher")
    prompt = root / "research-workspace/cases/ar-03/campaigns/active/campaign.md"
    arguments = ["--cwd", "/workspace", "--journal", str(root / "search/search.sqlite3"),
                 "--prompt-file", str(prompt)]
    if "private" in config["services"]:
        from warm_runner import evaluation_conditions

        arguments.extend(["--private-url", config["services"]["private"],
                          "--private-token-file", str(root / "private/private-token"),
                          "--private-finalists", str(config["finalists"]),
                          "--private-output-count", str(config["output_count"]),
                          "--private-release-id", evaluation_conditions(config, "private")])
    else:
        arguments.append("--no-private")
    # Native launcher consumes its normal credentials input from an ephemeral pipe,
    # never from a key file or an environment inherited by researcher shell tools.
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, json.dumps({"api_key": key, "model_base_url": BASE_URL,
                                      "model": MODEL, "model_request_timeout": 600.0}).encode())
        os.close(write_fd)
        write_fd = None
        invocation = uuid.uuid4().hex
        usage_path = root / "private/researcher" / f"usage-{invocation}.json"
        trace_path = usage_path.with_name(f"run-{invocation}.json")
        with research_sessions(home, trace_path, api_key=key, usage_path=usage_path,
                               fresh_context=fresh_context) as trace, \
                research_usage(usage_path) as measured:
            status = shared.main([*arguments, "--credentials-file", f"/dev/fd/{read_fd}"],
                                 model=MODEL, parameters={}, config_path=PROFILE)
            measured["status"] = "finished" if status == 0 else "failed"
            trace["status"] = measured["status"]
            if status and measured.get("last_error"):
                print(json.dumps({"llm_error": measured["last_error"]}), file=sys.stderr)
            return status
    finally:
        os.close(read_fd)
        if write_fd is not None:
            os.close(write_fd)


def export_traces(root):
    """Export full native transcripts for the operator; never to a public publication."""
    root = Path(root).resolve()
    home = root / "private/researcher-home"
    if not (home / "state.db").is_file():
        return {"exported": False, "sessions": 0, "reason": "No research sessions yet"}
    os.environ["HERMES_HOME"] = str(home)
    database = import_module("hermes_state").SessionDB(db_path=home / "state.db")
    try:
        sessions = database.export_all(include_inactive=True)
    finally:
        database.close()
    output = root / "private/researcher/transcripts.json"
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = output.with_suffix(".pending")
    temporary.write_text(json.dumps({"model": MODEL, "sessions": sessions},
                                    ensure_ascii=False, indent=2) + "\n")
    temporary.chmod(0o600)
    temporary.replace(output)
    return {"exported": True, "sessions": len(sessions), "path": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run", "traces"))
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    try:
        if args.command != "check" and args.root is None:
            parser.error(f"{args.command} requires --root")
        if args.command == "traces":
            print(json.dumps(export_traces(args.root), ensure_ascii=False))
            return 0
        with llm_network():
            if args.command == "check":
                print(json.dumps(check_connection(), ensure_ascii=False))
                return 0
            return run(args.root)
    except LLMCheckError as error:
        print(json.dumps({"status": "incomplete", "reason": str(error)}))
        return 1
    except Exception as error:
        # Never print provider exception bodies, headers, request objects or credentials.
        print(json.dumps({"status": "incomplete", "reason": "Researcher command failed",
                          "error_type": type(error).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
