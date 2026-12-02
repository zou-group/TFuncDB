"""A model that ends its turn with text instead of calling `finish` is reminded, not stopped.

Observed 2026-12-01 (benchmark run of Carnevale 2022, gpt-5.5): the orchestrator built a database that
passed the provenance check, then wrote its summary as plain text without calling `finish`, so the run
exited 1 ("did not finish"). Both tool loops now send `nudge` (at most `max_nudges` times) while
`stop_when` is unsatisfied. Offline: the provider clients are scripted fakes.
"""
import json
import types

import pytest

from curator import llm as llm_mod


def _ns(**kw):
    return types.SimpleNamespace(**kw)


# ---------------------------------------------------------------------------------------- OpenAI
class _FakeResponses:
    def __init__(self, script):
        self.script, self.inputs = list(script), []

    def create(self, **kw):
        self.inputs.append(kw.get("input"))
        kind = self.script.pop(0)
        if kind == "text":
            out = [_ns(type="message", content=[_ns(type="output_text", text="All done, summary.")])]
        else:
            out = [_ns(type="function_call", name="finish", arguments=json.dumps({"summary": "s"}),
                       call_id=f"c{len(self.inputs)}")]
        return _ns(id=f"r{len(self.inputs)}", output=out, status="completed",
                   usage=_ns(input_tokens=10, output_tokens=5, input_tokens_details=None))


def _openai(monkeypatch, tmp_path, script):
    import openai
    from curator import llm_openai
    fake = _FakeResponses(script)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(openai, "OpenAI", lambda *a, **k: _ns(responses=fake))
    return llm_openai.LLMOpenAI(tmp_path / "logs"), fake


def _execute(state):
    def run(name, args):
        if name == "finish":
            state["finished"] = True
        return "ok", False
    return run


@pytest.mark.parametrize("nudge, expected", [("call finish", "finished"), (None, "end_turn")])
def test_openai_nudge_after_text_only_turn(monkeypatch, tmp_path, nudge, expected):
    model, fake = _openai(monkeypatch, tmp_path, ["text", "finish"])
    state = {"finished": False}
    run = model.run_tools(stage="brain", system="s", user="u", tools=[{"name": "finish"}],
                          execute=_execute(state), stop_when=lambda steps: state["finished"],
                          nudge=nudge)
    assert run.stop == expected
    if nudge:
        assert fake.inputs[1] == [{"role": "user", "content": "call finish"}]


def test_openai_nudges_are_bounded(monkeypatch, tmp_path):
    model, fake = _openai(monkeypatch, tmp_path, ["text", "text", "text", "finish"])
    state = {"finished": False}
    run = model.run_tools(stage="brain", system="s", user="u", tools=[{"name": "finish"}],
                          execute=_execute(state), stop_when=lambda steps: state["finished"],
                          nudge="call finish", max_nudges=2)
    assert run.stop == "end_turn" and len(fake.inputs) == 3 and not state["finished"]


# ------------------------------------------------------------------------------------- Anthropic
class _FakeStream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.msg


class _FakeMessages:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def stream(self, **kw):
        self.calls.append(kw["messages"])
        kind = self.script.pop(0)
        usage = _ns(input_tokens=10, output_tokens=5)
        if kind == "text":
            return _FakeStream(_ns(content=[_ns(type="text", text="All done, summary.")],
                                   stop_reason="end_turn", usage=usage))
        return _FakeStream(_ns(content=[_ns(type="tool_use", name="finish", input={"summary": "s"},
                                            id=f"t{len(self.calls)}")],
                               stop_reason="tool_use", usage=usage))


def test_anthropic_nudge_after_text_only_turn(monkeypatch, tmp_path):
    fake = _FakeMessages(["text", "finish"])
    monkeypatch.setattr(llm_mod.anthropic, "Anthropic", lambda *a, **k: _ns(messages=fake))
    model = llm_mod.LLM(tmp_path / "logs")
    state = {"finished": False}
    run = model.run_tools(stage="brain", system="s", user="u", tools=[{"name": "finish"}],
                          execute=_execute(state), stop_when=lambda steps: state["finished"],
                          nudge="call finish")
    assert run.stop == "finished" and state["finished"]
    last = fake.calls[1][-1]
    assert last["role"] == "user" and "call finish" in json.dumps(last["content"])
