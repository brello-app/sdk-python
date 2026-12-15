import base64
import hashlib
import hmac
from types import SimpleNamespace
import unittest

from brello import BudgetExceededError
from brello._transport import Reply
from test_sdk import Capture, sdk_with_request


class UserControlsTests(unittest.TestCase):
    def test_only_matching_end_user_restricted(self):
        capture = Capture()
        provider_calls = []

        def request(url, key, path, body, debug):
            if path != "config":
                return capture(url, key, path, body, debug)
            token = hmac.new(key.encode(), "\0".join(("brello:user-control:v1", "id", "1", "customer-a")).encode(), hashlib.sha256).hexdigest()
            return Reply(200, data={"data": {
                "serverTime": "2026-12-15T00:00:00Z",
                "refreshAfterSeconds": 30,
                "collection": {"endUserIdEnabled": True},
                "userRestrictions": [{"token": token, "expiresAt": "2026-12-15T00:01:30Z", "blockId": "00000000-0000-4000-8000-000000000001"}],
            }})

        def create(*, model):
            provider_calls.append(model)
            return {"model": model, "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

        with sdk_with_request(request) as sdk:
            client = sdk.wrap(SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
            client.chat.completions.create(model="initial")
            sdk.flush()
            with sdk.with_context(end_user={"id": "customer-a"}):
                with self.assertRaises(BudgetExceededError) as caught:
                    client.chat.completions.create(model="blocked")
                self.assertEqual(caught.exception.scope, "end_user")
            with sdk.with_context(end_user={"id": "customer-b"}):
                client.chat.completions.create(model="allowed")
            sdk.flush()
        self.assertEqual(provider_calls, ["initial", "allowed"])


class UserControlAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_hashed_context_stays_bound_to_a_deferred_call(self):
        capture = Capture()
        secret = b"g" * 32
        domain = "brello:end-user:v1"
        calls = []

        def request(url, key, path, body, debug):
            if path != "config":
                return capture(url, key, path, body, debug)
            identifier = hmac.new(secret, (domain + "\0customer-a").encode(), hashlib.sha256).hexdigest()
            token = hmac.new(key.encode(), "\0".join(("brello:user-control:v1", "hash", "1", identifier)).encode(), hashlib.sha256).hexdigest()
            return Reply(200, data={"data": {
                "serverTime": "2026-12-15T00:00:00Z",
                "refreshAfterSeconds": 30,
                "collection": {"endUserIdEnabled": True},
                "identity": {"endUser": {"secret": base64.urlsafe_b64encode(secret).decode().rstrip("="),
                    "domain": domain, "algorithm": "hmac-sha256", "keyVersion": "1", "secretEncoding": "base64url"}},
                "userRestrictions": [{"token": token, "expiresAt": "2026-12-15T00:01:30Z", "blockId": "00000000-0000-4000-8000-000000000001"}],
            }})

        async def create(*, model):
            calls.append(model)
            return {"model": model, "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

        with sdk_with_request(request, hash_end_user_id=True) as sdk:
            client = sdk.wrap(SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
            await client.chat.completions.create(model="initial")
            await sdk.aflush()
            with sdk.with_context(end_user={"id": "customer-a"}):
                pending = client.chat.completions.create(model="blocked")
            with self.assertRaises(BudgetExceededError):
                await pending
            with sdk.with_context(end_user={"id": "customer-b"}):
                await client.chat.completions.create(model="allowed")
            await sdk.aflush()
        self.assertEqual(calls, ["initial", "allowed"])
