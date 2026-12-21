import asyncio
import json
import time

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    FunctionCallFromLLM,
    FunctionCallsStartedFrame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    OutputAudioRawFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)

import bot


def test_serializer_resamples_mic_and_passes_reply_audio():
    s = bot.VoicePeSerializer()
    mic = asyncio.run(s.deserialize(b"\x00\x00" * 1600))  # 100 ms @ 16 kHz
    assert isinstance(mic, InputAudioRawFrame) and mic.sample_rate == 24000
    out = OutputAudioRawFrame(audio=b"\x01\x02" * 10, sample_rate=24000, num_channels=1)
    assert asyncio.run(s.serialize(out)) == out.audio


def test_serializer_control_messages():
    s = bot.VoicePeSerializer()
    msg = asyncio.run(s.deserialize('{"type":"start","turn":3}'))
    assert isinstance(msg, InputTransportMessageFrame) and msg.message == {"type": "start", "turn": 3}
    assert asyncio.run(s.deserialize("not json")) is None
    assert asyncio.run(s.deserialize("[1]")) is None


def test_bearer():
    assert bot.bearer("Bearer abc") == "abc"
    assert bot.bearer("Bearer ") is None
    assert bot.bearer("abc") is None
    assert bot.bearer(None) is None


CONFIG = {"noiseReduction": "off", "requestFollowUpMs": 4000, "voice": "marin"}


def fake_va(status=200, config=True, missing_prompt=None):
    """voice-assistant's /mcp (prompts/get + resources/read), as a local aiohttp server."""

    async def handle(request):
        if request.headers.get("Authorization") != "Bearer good":
            return web.json_response({"error": "Unauthorized"}, status=401)
        rpc = await request.json()
        if rpc["method"] == "resources/read":
            if not config:
                result = {"error": {"code": -32601, "message": "Method not found"}}
                return web.json_response({"jsonrpc": "2.0", "id": 1, **result})
            text = json.dumps(CONFIG)
            result = {"contents": [{"uri": rpc["params"]["uri"], "mimeType": "application/json", "text": text}]}
        elif rpc["params"]["name"] == missing_prompt:
            return web.json_response({"jsonrpc": "2.0", "id": 1, "error": {"code": -32602, "message": "unknown prompt"}})
        else:
            name = rpc["params"]["name"]
            result = {"messages": [{"role": "user", "content": {"type": "text", "text": f"prompt {name}"}}]}
        return web.json_response({"jsonrpc": "2.0", "id": 1, "result": result}, status=status)

    app = web.Application()
    app.router.add_post("/mcp", handle)
    return TestServer(app)


def run_va_setup(token, monkeypatch, **kwargs):
    async def go():
        async with fake_va(**kwargs) as server:
            monkeypatch.setattr(bot, "VA_MCP_URL", str(server.make_url("/mcp")))
            return await bot.va_setup(token)

    return asyncio.run(go())


def test_va_setup_reads_prompts_and_config(monkeypatch):
    prompts, cfg = run_va_setup("good", monkeypatch)
    assert prompts == {name: f"prompt {name}" for name in bot.VA_PROMPTS}
    assert cfg == CONFIG


def test_va_setup_without_the_config_resource_runs_on_defaults(monkeypatch):
    _, cfg = run_va_setup("good", monkeypatch, config=False)
    assert cfg == {}


def test_va_setup_unknown_token_is_unauthorized(monkeypatch):
    with pytest.raises(bot.Unauthorized):
        run_va_setup("bad", monkeypatch)


def test_va_setup_server_error_is_not_unauthorized(monkeypatch):
    with pytest.raises(aiohttp.ClientResponseError):
        run_va_setup("good", monkeypatch, status=500)


def test_va_setup_names_a_missing_prompt(monkeypatch):
    with pytest.raises(RuntimeError, match="tools/request-follow-up.*unknown prompt"):
        run_va_setup("good", monkeypatch, missing_prompt="tools/request-follow-up")


def test_audio_config_treats_null_as_unset():
    audio = bot.audio_config({"turnDetection": None, "noiseReduction": None, "voice": None})
    assert audio.input.turn_detection.threshold == 0.3
    assert audio.input.noise_reduction is None
    assert audio.output.voice == "marin"


def test_audio_config_defaults():
    audio = bot.audio_config({})
    assert audio.input.turn_detection.threshold == 0.3
    assert audio.input.turn_detection.silence_duration_ms == 900
    assert audio.input.noise_reduction is None
    assert audio.input.transcription is None
    assert audio.output.voice == "marin"


def test_audio_config_follows_the_panel():
    audio = bot.audio_config(
        {
            "turnDetection": "semantic_low",
            "noiseReduction": "far_field",
            "transcription": True,
            "transcriptionModel": "whisper-1",
            "language": "ru",
            "voice": "cedar",
        }
    )
    assert audio.input.turn_detection.type == "semantic_vad"
    assert audio.input.turn_detection.eagerness == "low"
    assert audio.input.noise_reduction.type == "far_field"
    assert (audio.input.transcription.model, audio.input.transcription.language) == ("whisper-1", "ru")
    assert audio.output.voice == "cedar"


class Recorder(bot.DeviceProtocol):
    """DeviceProtocol with the pipeline side stubbed: records what it would send."""

    def __init__(self):
        async def send_event(evt):
            self.events.append(evt.type)

        super().__init__(send_event)
        self.events: list[str] = []
        self.interruptions = 0
        self.sent: list[dict] = []

    async def _send(self, msg):
        self.sent.append(msg)

    async def broadcast_interruption(self):
        self.interruptions += 1

    def feed(self, *frames):
        """Runs frames through the logic; returns those that would be dropped."""

        async def go():
            return [f for f in frames if await self._handle(f)]

        return asyncio.run(go())

    def phases(self):
        return [(m["value"], m.get("turn")) for m in self.sent if m["type"] == "phase"]


def calls(*names):
    return FunctionCallsStartedFrame(
        function_calls=[FunctionCallFromLLM(function_name=n, tool_call_id=n, arguments={}, context=None) for n in names]
    )


def start(turn):
    return InputTransportMessageFrame(message={"type": "start", "turn": turn})


def test_normal_turn():
    d = Recorder()
    d.feed(start(1), UserStartedSpeakingFrame(), UserStoppedSpeakingFrame(), BotStartedSpeakingFrame(), BotStoppedSpeakingFrame())
    assert d.phases() == [("listening", 1), ("thinking", 1), ("replying", 1), ("idle", 1)]
    assert not d.in_turn


def test_no_phases_outside_a_turn():
    d = Recorder()
    d.feed(BotStartedSpeakingFrame(), BotStoppedSpeakingFrame(), UserStartedSpeakingFrame())
    assert d.sent == []


def test_barge_in_does_not_idle_the_new_turn():
    d = Recorder()
    d.feed(start(1), UserStartedSpeakingFrame(), UserStoppedSpeakingFrame(), BotStartedSpeakingFrame())
    d.feed(start(2))
    assert d.events == ["response.cancel", "response.cancel"] and d.interruptions == 2
    # The interrupted reply's BotStopped arrives after the new start.
    d.feed(BotStoppedSpeakingFrame(), UserStartedSpeakingFrame())
    assert d.phases()[-1] == ("listening", 2)
    assert ("idle", 2) not in d.phases()
    assert d.in_turn


def test_tool_preamble_keeps_the_turn_open():
    d = Recorder()
    d.feed(
        start(1),
        UserStartedSpeakingFrame(),
        UserStoppedSpeakingFrame(),
        BotStartedSpeakingFrame(),  # "сейчас включу…"
        calls("HassTurnOn"),
        BotStoppedSpeakingFrame(),
        BotStartedSpeakingFrame(),  # reply after the tool result
        BotStoppedSpeakingFrame(),
    )
    assert [p for p, _ in d.phases()] == ["listening", "thinking", "replying", "thinking", "replying", "idle"]


def test_interrupt_cancels_and_drops_the_late_reply():
    d = Recorder()
    d.feed(start(1), UserStartedSpeakingFrame(), InputTransportMessageFrame(message={"type": "interrupt"}))
    assert d.phases()[-1] == ("idle", 1)
    assert d.events == ["response.cancel", "response.cancel", "input_audio_buffer.clear"]
    # Tail of a reply that was already in flight: no phase, no audio.
    audio = OutputAudioRawFrame(audio=b"\0\0", sample_rate=24000, num_channels=1)
    assert d.feed(BotStartedSpeakingFrame(), audio) == [audio]
    assert d.phases()[-1] == ("idle", 1)


def test_flow_tool_after_a_question_does_not_hold_thinking():
    d = Recorder()
    d.feed(start(1), UserStartedSpeakingFrame(), UserStoppedSpeakingFrame(), BotStartedSpeakingFrame())
    d.feed(calls("request_follow_up"))
    asyncio.run(d.request_follow_up())
    d.feed(reply("Кому напомнить."), BotStoppedSpeakingFrame())
    assert len(follow_ups(d)) == 1 and d.phases()[-1] == ("idle", 1)


def test_request_follow_up_before_any_speech_asks_for_the_question():
    d = Recorder()
    d.feed(start(1), UserStartedSpeakingFrame(), UserStoppedSpeakingFrame(), calls("request_follow_up"))
    assert asyncio.run(d.request_follow_up()) is True
    d.feed(BotStartedSpeakingFrame(), reply("Как у тебя дела?"), BotStoppedSpeakingFrame())
    assert len(follow_ups(d)) == 1 and d.phases()[-1] == ("idle", 1)


def test_request_follow_up_after_speech_needs_no_new_response():
    d = Recorder()
    d.feed(start(1), UserStartedSpeakingFrame(), UserStoppedSpeakingFrame(), BotStartedSpeakingFrame(), reply("Как дела?"))
    assert asyncio.run(d.request_follow_up()) is False


def test_reply_audio_passes_inside_a_turn():
    d = Recorder()
    audio = OutputAudioRawFrame(audio=b"\0\0", sample_rate=24000, num_channels=1)
    assert d.feed(audio) == [audio]  # before any wake word
    dropped = d.feed(start(1), BotStartedSpeakingFrame(), audio)
    assert all(f is not audio for f in dropped)


def reply(text):
    return TTSTextFrame(text, aggregated_by="sentence")


def asked(d, *spoken):
    d.feed(start(1), UserStartedSpeakingFrame(), UserStoppedSpeakingFrame(), BotStartedSpeakingFrame())
    d.feed(*spoken, BotStoppedSpeakingFrame())


def follow_ups(d):
    return [m for m in d.sent if m["type"] == "follow_up"]


def test_plain_reply_opens_no_window():
    d = Recorder()
    asked(d, reply("Включила свет."))
    assert follow_ups(d) == [] and d.phases()[-1] == ("idle", 1)


def test_reply_ending_in_question_opens_a_window_before_idle():
    d = Recorder()
    asked(d, reply("В какой "), reply("комнате? "))
    assert d.sent[-2] == {"type": "follow_up", "ms": 4000, "chime": True, "turn": 1}
    assert d.sent[-1] == {"type": "phase", "value": "idle", "turn": 1}


def test_question_window_disabled_by_zero_ms():
    d = Recorder()
    d._follow_up_ms = 0
    asked(d, reply("В какой комнате?"))
    assert follow_ups(d) == [] and d.phases()[-1] == ("idle", 1)


def test_request_follow_up_tool_opens_a_window():
    d = Recorder()
    d.feed(start(1), UserStartedSpeakingFrame(), UserStoppedSpeakingFrame(), BotStartedSpeakingFrame())
    asyncio.run(d.request_follow_up())
    d.feed(reply("Скажите, когда будете готовы."), BotStoppedSpeakingFrame())
    assert len(follow_ups(d)) == 1


def test_speech_in_the_window_continues_the_turn_without_start():
    d = Recorder()
    asked(d, reply("В какой комнате?"))
    audio = OutputAudioRawFrame(audio=b"\0\0", sample_rate=24000, num_channels=1)
    dropped = d.feed(UserStartedSpeakingFrame(), UserStoppedSpeakingFrame(), BotStartedSpeakingFrame(), audio)
    assert dropped == []
    assert d.phases()[-3:] == [("listening", 1), ("thinking", 1), ("replying", 1)]


def test_speech_after_the_window_is_ignored():
    d = Recorder()
    asked(d, reply("В какой комнате?"))
    d._follow_up_until = 0.0  # window over
    d.feed(UserStartedSpeakingFrame())
    assert d.phases()[-1] == ("idle", 1)
    assert not d.busy


def test_wait_for_user_ends_the_turn_silently():
    d = Recorder()
    d.feed(start(1), UserStartedSpeakingFrame(), UserStoppedSpeakingFrame())
    asyncio.run(d.wait_for_user())
    assert d.phases()[-1] == ("idle", 1) and follow_ups(d) == []


def test_idle_for_counts_from_the_end_of_the_last_turn(monkeypatch):
    d = Recorder()
    assert d.idle_for() == 0.0  # no turn yet: nothing to reset
    d.feed(start(1), UserStartedSpeakingFrame())
    assert d.idle_for() == 0.0  # in a turn
    d.feed(UserStoppedSpeakingFrame(), BotStartedSpeakingFrame(), reply("Готово."), BotStoppedSpeakingFrame())
    ended = time.monotonic()
    monkeypatch.setattr(bot.time, "monotonic", lambda: ended + 100)
    assert 99 <= d.idle_for() <= 101


def test_idle_for_waits_out_the_follow_up_window():
    d = Recorder()
    asked(d, reply("В какой комнате?"))
    assert d.busy and d.idle_for() == 0.0


def test_ping_works_outside_a_turn():
    d = Recorder()
    d.feed(InputTransportMessageFrame(message={"type": "ping"}))
    assert d.sent == [{"type": "pong"}]


def test_thinking_watchdog_ends_a_turn_with_no_reply(monkeypatch):
    d = Recorder()
    d.feed(start(1), UserStartedSpeakingFrame(), UserStoppedSpeakingFrame())
    began = time.monotonic()
    monkeypatch.setattr(bot.time, "monotonic", lambda: began + bot.THINKING_TIMEOUT_S)
    assert d.thinking_for() >= bot.THINKING_TIMEOUT_S
    asyncio.run(d.give_up())
    assert d.events[-1] == "response.cancel"
    assert d.sent[-2:] == [{"type": "error", "turn": 1}, {"type": "phase", "value": "idle", "turn": 1}]
    assert not d.in_turn and d.thinking_for() == 0.0


def test_thinking_for_is_zero_outside_thinking():
    d = Recorder()
    assert d.thinking_for() == 0.0
    d.feed(start(1), UserStartedSpeakingFrame(), UserStoppedSpeakingFrame(), BotStartedSpeakingFrame())
    assert d.thinking_for() == 0.0  # replying


def test_response_done_is_logged(monkeypatch):
    from loguru import logger
    from pipecat.services.openai.realtime import events

    async def parent(self, evt):
        pass

    monkeypatch.setattr(bot.OpenAIRealtimeLLMService, "_handle_evt_response_done", parent)
    lines = []
    sink = logger.add(lambda m: lines.append(m.record["message"]), level="INFO")
    try:
        llm = object.__new__(bot.RealtimeLLM)  # the handler needs none of the service's state
        evt = events.parse_server_event(
            json.dumps(
                {
                    "type": "response.done",
                    "event_id": "e1",
                    "response": {
                        "id": "r1",
                        "object": "realtime.response",
                        "status": "cancelled",
                        "status_details": {"type": "cancelled", "reason": "client_cancelled"},
                        "output": [],
                        "usage": {"total_tokens": 30, "input_tokens": 25, "output_tokens": 5},
                    },
                }
            )
        )
        asyncio.run(llm._handle_evt_response_done(evt))
    finally:
        logger.remove(sink)
    assert lines == [
        "openai response cancelled: no output (in 25 / out 5 tokens)"
        " {'type': 'cancelled', 'reason': 'client_cancelled'}"
    ]


@pytest.mark.parametrize("how", ["abort", "close", "ours"])
def test_lost_openai_socket_is_reported_without_a_send(how):
    from pipecat.utils.errors import ErrorCategory
    from websockets.asyncio.server import serve

    async def openai(ws):
        if how == "abort":
            ws.transport.abort()
        elif how == "close":
            await ws.close()
        else:
            await ws.wait_closed()

    async def run():
        frames = []
        async with serve(openai, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            llm = bot.RealtimeLLM(api_key="x", base_url=f"ws://127.0.0.1:{port}")

            async def push_error_frame(error, **_):
                frames.append(error)

            async def cancel_task(task, timeout=None):
                await asyncio.wait_for(task, timeout)

            llm.push_error_frame = push_error_frame
            llm.create_task = asyncio.create_task
            llm.cancel_task = cancel_task
            await llm._connect()
            if how == "ours":
                await llm._disconnect()
            else:
                await asyncio.wait_for(llm._receive_task, 5)
        return frames

    frames = asyncio.run(run())
    assert len(frames) == (0 if how == "ours" else 1)
    # on_pipeline_error ignores APPLICATION errors, so this must not be one.
    assert all(f.category is not ErrorCategory.APPLICATION for f in frames)


def test_has_ha_tools_matches_bare_and_domain_prefixed_names():
    assert bot.has_ha_tools(["wait_for_user", "GetLiveContext"])
    assert bot.has_ha_tools(["homeassistant__GetLiveContext"])
    assert not bot.has_ha_tools(["wait_for_user", "get_weather"])
