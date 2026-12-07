import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
import time
from types import SimpleNamespace
import unittest

from brello import BudgetExceededError
from brello._budget import read_budget
from brello._transport import Reply
from test_sdk import Capture, sdk_with_request

MIDNIGHT = "2026-12-08T00:00:00.000Z"
BLOCKED = {
    "serverTime": "2026-12-07T23:59:55.000Z",
    "refreshAfterSeconds": 1,
    "budget": {
        "state": "blocked", "reason": "daily_budget_exceeded", "expiresAt": "2026-12-08T00:01:00.000Z",
    },
}


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_calls_and_lazy_stream_start_share_the_guard(self):
        capture = Capture()
        config_started = Event()
        release_config = Event()
        config_calls = 0
        provider_calls = []
        async_stream = False

        def request(*args):
            nonlocal config_calls
            if args[2] != "config":
                return capture(*args)
            config_calls += 1
            config_started.set()
            if not release_config.wait(3):
                raise TimeoutError("test did not release config")
            return Reply(200, data={"data": BLOCKED})

        async def create(*, model, stream=False):
            provider_calls.append(model)
            if stream:
                async def chunks():
                    yield {"model": model, "usage": {"prompt_tokens": 2, "completion_tokens": 1}}
                return chunks()
            return {"model": model}

        class StreamManager:
            async def __aenter__(self):
                nonlocal async_stream
                async_stream = True
                return await create(model="helper", stream=True)

            async def __aexit__(self, *_):
                return None

        with sdk_with_request(request) as sdk:
            client = sdk.wrap(SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
                create=create, stream=lambda **_: StreamManager(),
            ))))
            chat = client.chat.completions
            stream = await chat.create(model="open", stream=True)
            await asyncio.gather(chat.create(model="first"), chat.create(model="second"))
            self.assertTrue(await asyncio.to_thread(config_started.wait, 1))
            self.assertEqual(config_calls, 1)
            deferred = chat.create(model="deferred")
            manager = chat.stream(model="helper")

            release_config.set()
            await sdk.aflush()
            with self.assertRaises(BudgetExceededError) as caught:
                await deferred
            self.assertEqual(caught.exception.expires_at, MIDNIGHT)
            self.assertEqual(caught.exception.code, "BRELLO_BUDGET_EXCEEDED")
            with self.assertRaises(BudgetExceededError):
                async with manager:
                    self.fail("blocked stream must not open")
            with sdk.with_context(logical_request_id="turn", attempt_index=2, attempt_kind="fallback"):
                with self.assertRaises(BudgetExceededError):
                    await chat.create(model="backup", stream=True)
            self.assertFalse(async_stream)
            self.assertEqual([chunk["model"] async for chunk in stream], ["open"])
            await sdk.aflush()

        self.assertCountEqual(provider_calls, ["open", "first", "second"])
        self.assertCountEqual([event["model"] for event in capture.events], provider_calls)

    def test_sync_concurrency_refresh_failure_expiry_and_legacy_response(self):
        capture = Capture()
        release_config = Event()
        config_calls = 0
        failed_refresh = Event()
        current = Reply(200, data={"data": BLOCKED})

        def request(*args):
            nonlocal config_calls
            if args[2] != "config":
                return capture(*args)
            config_calls += 1
            if not release_config.wait(3):
                raise TimeoutError("test did not release config")
            if config_calls > 1:
                failed_refresh.set()
            return current

        with sdk_with_request(request) as sdk:
            client = sdk.wrap(SimpleNamespace(responses=SimpleNamespace(create=lambda **params: params)))
            with ThreadPoolExecutor(max_workers=8) as executor:
                self.assertEqual(list(executor.map(lambda _: client.responses.create(model="primary"), range(8))),
                                 [{"model": "primary"}] * 8)
            release_config.set()
            sdk.flush()
            self.assertEqual(config_calls, 1)
            transport = sdk._transport
            with transport._condition:
                original = transport._budget_block
            self.assertEqual(original.expires_at, MIDNIGHT)
            current = Reply(429, "60")
            self.assertTrue(failed_refresh.wait(3))
            transport._refresh_config()
            self.assertEqual(config_calls, 2)
            self.assertIs(transport._budget_block, original)
            with self.assertRaises(BudgetExceededError):
                client.responses.create(model="blocked")
            with transport._condition:
                transport._budget_block = replace(original, deadline=time.monotonic() - 1)
            self.assertEqual(client.responses.create(model="expired"), {"model": "expired"})

            current = Reply(200, data={"data": {"collection": {}}})
            with transport._condition:
                transport._budget_block = original
                transport._next_config_at = 0
            with self.assertRaises(BudgetExceededError):
                client.responses.create(model="refreshing")
            transport._refresh_config()
            self.assertEqual(client.responses.create(model="legacy"), {"model": "legacy"})
            sdk.flush()

        self.assertEqual(config_calls, 3)
        self.assertEqual([event["model"] for event in capture.events], ["primary"] * 8 + ["expired", "legacy"])

    def test_expiry_is_capped_at_utc_midnight_and_missing_budget_is_allowed(self):
        usable, block = read_budget(BLOCKED, 100)
        self.assertTrue(usable)
        self.assertEqual(block.expires_at, MIDNIGHT)
        self.assertEqual(block.deadline, 105)
        self.assertEqual(read_budget({"collection": {}}, 100), (True, None))
        self.assertEqual(read_budget({"budget": {"state": "unknown"}}, 100), (True, None))
        self.assertEqual(read_budget({"budget": {"state": "blocked"}}, 100), (False, None))
