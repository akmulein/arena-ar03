"""Case adapter tests use synthetic SDK replies and mocked Docker transports."""

import importlib.util
import json
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def researcher(monkeypatch):
    monkeypatch.syspath_prepend(str(CASE.parent / "arena"))
    spec = importlib.util.spec_from_file_location("ar03_researcher", CASE / "deploy/researcher.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_connection_check_preserves_tool_history_and_never_reports_key(
    researcher, monkeypatch, caplog
):
    secret = "synthetic-secret-must-not-appear"
    monkeypatch.setenv(researcher.API_KEY_ENV, secret)
    requests, clients = [], []

    class Message:
        content = None
        tool_calls = [SimpleNamespace(
            id="call-1", type="function", function=SimpleNamespace(
                name="arena_echo", arguments='{"value":"AR03_TOOL_CHECK"}'
            )
        )]

        def model_dump(self, **kwargs):
            return {"role": "assistant", "content": None, "reasoning_content": "tool required",
                    "tool_calls": [{"id": "call-1", "type": "function", "function": {
                        "name": "arena_echo", "arguments": '{"value":"AR03_TOOL_CHECK"}'
                    }}]}

    class Client:
        def __init__(self, **kwargs):
            logging.getLogger("openai").error(secret)
            clients.append(kwargs)
            self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[
                SimpleNamespace(id=researcher.MODEL)
            ]))
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            requests.append(kwargs)
            message = Message() if len(requests) == 1 else SimpleNamespace(
                content="AR03_TOOL_CHECK", tool_calls=[]
            )
            usage = SimpleNamespace(prompt_tokens=4, completion_tokens=2, total_tokens=6)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

        def close(self):
            pass

    result = researcher.check_connection(client_factory=Client)
    assert result["tool_calling"] and result["multi_step"]
    assert result["usage"] == {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
    assert secret not in json.dumps(result)
    assert secret not in caplog.text
    assert researcher.API_KEY_ENV not in os.environ
    assert clients[0]["api_key"] == secret
    assert clients[0]["base_url"] == "https://litellm-backend.deeppavlov.ai/v1"
    assert clients[0]["http_client"].trust_env is False
    assert clients[0]["http_client"].is_closed
    assert all(request["model"] == researcher.MODEL for request in requests)
    assert requests[1]["messages"][-2]["reasoning_content"] == "tool required"
    assert requests[1]["messages"][-1] == {
        "role": "tool", "tool_call_id": "call-1", "content": "AR03_TOOL_CHECK"
    }


def test_connection_check_fails_without_key_and_redacts_sdk_errors(researcher, monkeypatch):
    monkeypatch.delenv(researcher.API_KEY_ENV, raising=False)
    with pytest.raises(ValueError, match=researcher.API_KEY_ENV):
        researcher.check_connection()
    secret = "synthetic-redact-me"
    monkeypatch.setenv(researcher.API_KEY_ENV, secret)

    def fail(**kwargs):
        raise RuntimeError("request Authorization: Bearer " + secret)

    with pytest.raises(RuntimeError) as error:
        researcher.check_connection(client_factory=fail)
    assert secret not in str(error.value)


def test_docker_transport_uses_fixed_user_and_no_secret_environment(researcher, monkeypatch):
    monkeypatch.setenv(researcher.API_KEY_ENV, "synthetic-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-secret")
    monkeypatch.setenv("DOCKER_HOST", "unix:///synthetic/docker.sock")
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(stdout='{"ok":true}', returncode=0)

    monkeypatch.setattr(researcher.subprocess, "run", run)
    result = researcher.docker_json("print('example')", {"value": 1})
    assert result == {"ok": True}
    compile(researcher._WORKTREE_SCRIPT, "container-worktree", "exec")
    argv, kwargs = calls[0]
    assert argv[:6] == ["docker", "exec", "--user", "10001:10001", "-i",
                       "ar03-isolated-researcher-1"]
    assert researcher.API_KEY_ENV not in kwargs["env"]
    assert "OPENAI_API_KEY" not in kwargs["env"]
    assert kwargs["env"]["DOCKER_HOST"] == "unix:///synthetic/docker.sock"
    assert "synthetic-secret" not in repr(calls)


def test_tools_factory_blocks_host_fallback_and_keeps_native_file_tools(researcher, monkeypatch):
    calls = []

    class BaseEnvironment:
        def __init__(self, *, cwd, timeout):
            self.cwd, self.timeout = cwd, timeout
            self._snapshot_path, self._cwd_file = "/tmp/snapshot", "/tmp/cwd"

        def init_session(self):
            calls.append("init")

        def execute(self, command, **kwargs):
            calls.append(command)
            return {"returncode": 0, "output": ""}

    terminal = SimpleNamespace(_active_environments={}, get_session_cwd=lambda task: "/workspace")
    lifecycle = SimpleNamespace()
    backends = SimpleNamespace(
        _create_environment=lambda **kwargs: pytest.fail("must not create a second sandbox")
    )
    child_run = SimpleNamespace()
    worktree = SimpleNamespace()
    entries = {name: SimpleNamespace(handler=None, check_fn=None, requires_env=["secret"])
               for name in ["web_search", "web_extract"]}
    registry = SimpleNamespace(get_entry=entries.get)
    modules = {
        "tools.terminal_tool": terminal,
        "tools.terminal_tool_lifecycle": lifecycle,
        "tools.terminal_tool_backends": backends,
        "tools.environments.base": SimpleNamespace(BaseEnvironment=BaseEnvironment),
        "tools.environments.base_output": SimpleNamespace(_popen_bash=lambda *a, **kw: (a, kw)),
        "tools.delegate_tool_child_run": child_run,
        "tools.subagent_worktree": worktree,
        "tools.web_tools": SimpleNamespace(),
        "tools.registry": SimpleNamespace(registry=registry),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(
        researcher, "docker_json", lambda script, payload: calls.append(payload) or {}
    )
    researcher.install_tools()
    assert os.environ["TERMINAL_ENV"] == "docker"
    factory = terminal._create_configured_env
    env = factory({}, "local", image="irrelevant", cwd="/workspace/child", timeout=30)
    argv, kwargs = env._run_bash("printf example")
    assert argv[0][0:4] == ["docker", "exec", "--user", "10001:10001"]
    assert argv[0][-2:] == ["-c", "printf example"]
    assert "local" not in repr(argv)
    assert lifecycle._create_configured_env is factory
    # Native prompt-time probes call this lower factory directly, before the first LLM turn.
    probe = backends._create_environment(
        env_type="docker", image="must-not-pull", cwd="/workspace", timeout=4,
        task_id="prompt-backend-probe", probe_only=True,
    )
    argv, _ = probe._run_bash("uname -s")
    assert argv[0][:4] == ["docker", "exec", "--user", "10001:10001"]
    assert "must-not-pull" not in repr(argv)
    assert entries["web_search"].check_fn()
    assert "egress" in entries["web_search"].handler({})
    child_run._create_isolated_worktree(SimpleNamespace(cwd="/workspace"), "parent", "child")
    assert calls[-1]["operation"] == "create"
    worktree.finalize_subagent_worktree({"path": "/workspace/.worktrees/child"})
    assert calls[-1]["operation"] == "finalize"


def test_usage_counts_sync_async_and_missing_reports_without_recording_payloads(
    researcher, monkeypatch, tmp_path
):
    import asyncio

    secret = "synthetic-key-not-recorded"

    class Completions:
        def create(self, **kwargs):
            return SimpleNamespace(usage={"prompt_tokens": 3, "completion_tokens": 2,
                                          "total_tokens": 5})

    class AsyncCompletions:
        async def create(self, **kwargs):
            error = RuntimeError(secret)
            error.status_code = 503
            raise error from ConnectionError(secret)

    api = SimpleNamespace(Completions=Completions, AsyncCompletions=AsyncCompletions)
    monkeypatch.setitem(sys.modules, "openai.resources.chat.completions", api)
    output = tmp_path / "private/researcher/usage.json"
    with researcher.research_usage(output) as totals:
        Completions().create(messages=[{"content": secret}])
        with pytest.raises(RuntimeError):
            asyncio.run(AsyncCompletions().create(messages=[{"content": secret}]))
        totals["status"] = "finished"
    saved = json.loads(output.read_text())
    assert saved["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5,
                               "attempts": 2, "unreported_attempts": 1}
    assert not saved["usage_complete"] and saved["active_requests"] == 0
    assert saved["last_error"] == {
        "type": "RuntimeError", "http_status": 503, "cause_type": "ConnectionError",
    }
    assert saved["model_seconds"] >= 0 and saved["wall_seconds"] >= saved["model_seconds"]
    assert secret not in output.read_text()
    assert output.stat().st_mode & 0o777 == 0o600


def test_run_uses_native_launcher_with_ephemeral_credentials(researcher, monkeypatch, tmp_path):
    import contextlib

    secret = "synthetic-operator-key"
    monkeypatch.setenv(researcher.API_KEY_ENV, secret)
    (tmp_path / "config.json").write_text('{"services":{"train":"http://train"}}')
    configured = []
    monkeypatch.setattr(researcher, "install_tools", lambda: configured.append(True))

    def launch(args, **kwargs):
        assert configured and researcher.API_KEY_ENV not in os.environ
        assert "--no-private" in args
        path = args[args.index("--credentials-file") + 1]
        assert path.startswith("/dev/fd/")
        credentials = json.loads(Path(path).read_text())
        assert credentials == {"api_key": secret, "model_base_url": researcher.BASE_URL,
                               "model": researcher.MODEL, "model_request_timeout": 600.0}
        assert kwargs == {"model": researcher.MODEL, "parameters": {},
                          "config_path": researcher.PROFILE}
        return 0

    monkeypatch.setitem(sys.modules, "integrations.hermes.researcher", SimpleNamespace(main=launch))
    usage_paths = []

    def measured(path):
        usage_paths.append(path)
        return contextlib.nullcontext({})

    monkeypatch.setattr(researcher, "research_usage", measured)
    assert researcher.run(tmp_path) == 0
    monkeypatch.setenv(researcher.API_KEY_ENV, secret)
    assert researcher.run(tmp_path) == 0
    assert usage_paths[0] != usage_paths[1]
    assert secret not in "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    assert "backend: docker" in researcher.PROFILE.read_text()


def test_check_cli_reports_sanitized_failure(researcher, monkeypatch, capsys):
    def fail():
        raise researcher.LLMCheckError("DeepSeek connection check failed (APIConnectionError)")

    monkeypatch.delenv(researcher.INTERFACE_ENV, raising=False)
    monkeypatch.setattr(sys, "argv", ["researcher.py", "check"])
    monkeypatch.setattr(researcher, "check_connection", fail)
    assert researcher.main() == 1
    assert json.loads(capsys.readouterr().out)["reason"] == (
        "DeepSeek connection check failed (APIConnectionError)"
    )
