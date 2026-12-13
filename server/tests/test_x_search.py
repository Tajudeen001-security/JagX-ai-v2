from app import x_search


def test_x_search_disabled_without_server_token(monkeypatch):
    monkeypatch.setattr(x_search.settings, "x_api_bearer_token", "")
    result = x_search.search_posts("JagX")
    assert "not connected" in result
    assert "No X request was made" in result


def test_x_search_formats_public_posts_and_sources(monkeypatch):
    class Response:
        status_code = 200
        headers = {}

        def json(self):
            return {
                "data": [{
                    "id": "123456789",
                    "text": "A public test post",
                    "author_id": "42",
                    "created_at": "2026-12-13T00:00:00Z",
                    "public_metrics": {"like_count": 3, "retweet_count": 2, "reply_count": 1},
                }],
                "includes": {"users": [{
                    "id": "42", "username": "jagx_test", "name": "JagX Test", "verified": False,
                }]},
            }

    class Client:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params, headers):
            assert url == x_search._ENDPOINT
            assert headers["Authorization"] == "Bearer test-token"
            assert params["max_results"] == 10
            return Response()

    monkeypatch.setattr(x_search.settings, "x_api_bearer_token", "test-token")
    monkeypatch.setattr(x_search.httpx, "Client", Client)
    result = x_search.search_posts("JagX", 10)
    assert "A public test post" in result
    assert "https://x.com/jagx_test/status/123456789" in result
    assert "2026-12-13T00:00:00Z" in result


def test_x_search_clamps_result_count_and_handles_rate_limit(monkeypatch):
    class Response:
        status_code = 429
        headers = {"x-rate-limit-reset": "1797120000"}

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params, headers):
            assert params["max_results"] == 20
            return Response()

    monkeypatch.setattr(x_search.settings, "x_api_bearer_token", "test-token")
    monkeypatch.setattr(x_search.httpx, "Client", Client)
    result = x_search.search_posts("JagX", 100)
    assert "rate limit reached" in result
    assert "1797120000" in result
