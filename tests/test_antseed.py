"""Verify Antseed telemetry with the official provider clients."""

import json
import unittest

from brello._antseed import AntseedPricing

from test_providers import HAS_PROVIDERS
from test_sdk import Capture, sdk_with_request

if HAS_PROVIDERS:
    import anthropic
    import httpx
    import openai


class AntseedPricingTests(unittest.TestCase):
    def test_free_tier_and_invalid_headers(self):
        pricing = AntseedPricing.from_headers({
            "x-antseed-estimated-cost-usd": "-1", "x-antseed-free-tier": " COVERED ",
        })
        self.assertEqual(pricing.estimate(None, True), {
            "currency": "USD", "amount": "0", "source": "antseed_stream",
        })
        invalid = AntseedPricing.from_headers({
            "x-antseed-input-usd-per-million": "1e3", "x-antseed-output-usd-per-million": "3",
        })
        self.assertIsNone(invalid.estimate({"inputTokens": 1, "outputTokens": 1}, True))

    def test_reported_cost_takes_precedence_over_free_tier(self):
        pricing = AntseedPricing.from_headers({
            "x-antseed-estimated-cost-usd": "0.02", "x-antseed-free-tier": "covered",
        })
        self.assertEqual(pricing.estimate(None, True), {
            "currency": "USD", "amount": "0.02", "source": "antseed_response",
        })


@unittest.skipUnless(HAS_PROVIDERS, "Install the SDK test extra to test Antseed.")
class AntseedTests(unittest.IsolatedAsyncioTestCase):
    async def test_sync_chat_and_async_messages_preserve_parsed_responses(self):
        paths = []

        def respond(request):
            paths.append(request.url.path)
            headers = {
                "x-antseed-peer-id": "seller-1",
                "x-antseed-request-id": "antseed-1",
                "x-antseed-estimated-cost-usd": "0.00125",
            }
            if request.url.path.endswith("/chat/completions"):
                body = {"id": "chat", "object": "chat.completion", "created": 0,
                        "model": "fixture-v2", "choices": [],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}}
            else:
                body = {"id": "msg", "type": "message", "role": "assistant", "model": "fixture-v2",
                        "content": [], "usage": {"input_tokens": 10, "output_tokens": 4}}
            return httpx.Response(200, headers=headers, json=body)

        capture = Capture()
        transport = httpx.MockTransport(respond)
        with sdk_with_request(capture) as sdk:
            with sdk.wrap(openai.OpenAI(api_key="fixture", base_url="https://gateway.example/v1",
                          http_client=httpx.Client(transport=transport)), provider="antseed") as client:
                response = client.chat.completions.create(model="fixture", messages=[])
                self.assertIsInstance(response, openai.types.chat.ChatCompletion)
            async with sdk.wrap(anthropic.AsyncAnthropic(auth_token="fixture", base_url="https://gateway.example",
                                http_client=httpx.AsyncClient(transport=transport)), provider="antseed") as client:
                response = await client.messages.create(model="fixture", max_tokens=8, messages=[])
                self.assertIsInstance(response, anthropic.types.Message)
            await sdk.aflush()

        self.assertEqual(paths, ["/v1/chat/completions", "/v1/messages"])
        self.assertCountEqual([event["endpointKind"] for event in capture.events], ["chat", "messages"])
        for event in capture.events:
            self.assertEqual(event["provider"], "antseed")
            self.assertEqual(event["providerRequestId"], "antseed-1")
            self.assertEqual(event["routedProvider"], "seller-1")
            self.assertEqual(event["resolvedModel"], "fixture-v2")
            self.assertEqual(event["usage"], {"inputTokens": 10, "outputTokens": 4})
            self.assertEqual(event["costEstimate"], {
                "currency": "USD", "amount": "0.00125", "source": "antseed_response",
            })

    async def test_async_chat_stream_prices_cache_reads_without_consuming_stream(self):
        chunk = {"id": "chat", "object": "chat.completion.chunk", "created": 0, "model": "fixture",
                 "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14,
                                          "prompt_tokens_details": {"cached_tokens": 6}}}

        def respond(_request):
            return httpx.Response(200, headers={
                "content-type": "text/event-stream", "x-antseed-input-usd-per-million": "2",
                "x-antseed-cached-input-usd-per-million": "0.5", "x-antseed-output-usd-per-million": "3",
            }, content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

        capture = Capture()
        http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        with sdk_with_request(capture) as sdk:
            async with sdk.wrap(openai.AsyncOpenAI(api_key="fixture", http_client=http), provider="antseed") as client:
                stream = await client.chat.completions.create(
                    model="fixture", messages=[], stream=True, stream_options={"include_usage": True},
                )
                self.assertEqual([item.usage.total_tokens async for item in stream], [14])
            await sdk.aflush()

        event, = capture.events
        self.assertEqual(event["status"], "success")
        self.assertEqual(event["costEstimate"], {
            "currency": "USD", "amount": "0.000023", "source": "antseed_stream",
        })

    async def test_async_responses_records_cost_and_preserves_raw_mode(self):
        paths = []

        def respond(request):
            paths.append(request.url.path)
            return httpx.Response(200, headers={"x-antseed-estimated-cost-usd": "0.004"}, json={
                "id": "resp_fixture", "object": "response", "created_at": 0,
                "model": "fixture-v2", "status": "completed", "output": [],
                "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14,
                          "input_tokens_details": {"cached_tokens": 2},
                          "output_tokens_details": {"reasoning_tokens": 0}},
            })

        capture = Capture()
        http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        with sdk_with_request(capture) as sdk:
            async with sdk.wrap(openai.AsyncOpenAI(api_key="fixture", http_client=http), provider="antseed") as client:
                response = await client.responses.create(model="fixture", input="private prompt")
                self.assertEqual(response.id, "resp_fixture")
                raw = await client.responses.with_raw_response.create(model="fixture", input="private prompt")
                self.assertEqual(raw.headers["x-antseed-estimated-cost-usd"], "0.004")
                self.assertEqual(raw.parse().id, "resp_fixture")
            await sdk.aflush()

        self.assertEqual(paths, ["/v1/responses", "/v1/responses"])
        self.assertCountEqual([event["usage"] for event in capture.events], [
            {"inputTokens": 10, "outputTokens": 4, "cacheReadInputTokens": 2}, None,
        ])
        for event in capture.events:
            self.assertEqual(event["endpointKind"], "responses")
            self.assertEqual(event["costEstimate"], {
                "currency": "USD", "amount": "0.004", "source": "antseed_response",
            })
            self.assertNotIn("private prompt", json.dumps(event))

    def test_sync_anthropic_stream_prices_usage_at_message_stop(self):
        events = [
            {"type": "message_start", "message": {
                "id": "msg_fixture", "type": "message", "role": "assistant", "content": [],
                "model": "fixture", "usage": {"input_tokens": 8, "output_tokens": 1, "cache_read_input_tokens": 4},
            }},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "private output"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
             "usage": {"output_tokens": 3}},
            {"type": "message_stop"},
        ]
        data = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)

        def respond(_request):
            return httpx.Response(200, headers={
                "content-type": "text/event-stream", "x-antseed-input-usd-per-million": "2",
                "x-antseed-output-usd-per-million": "3", "x-antseed-peer-id": "seller-2",
            }, content=data)

        capture = Capture()
        http = httpx.Client(transport=httpx.MockTransport(respond))
        with sdk_with_request(capture) as sdk:
            with sdk.wrap(anthropic.Anthropic(auth_token="fixture", http_client=http), provider="antseed") as client:
                with client.messages.stream(model="fixture", max_tokens=16, messages=[]) as stream:
                    self.assertEqual(list(stream.text_stream), ["private output"])
                    self.assertEqual(stream.get_final_message().id, "msg_fixture")
            sdk.flush()

        event, = capture.events
        self.assertEqual(event["status"], "success")
        self.assertEqual(event["routedProvider"], "seller-2")
        self.assertEqual(event["costEstimate"], {
            "currency": "USD", "amount": "0.000033", "source": "antseed_stream",
        })
        self.assertNotIn("private output", json.dumps(event))
