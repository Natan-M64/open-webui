import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import requests

from open_webui.retrieval.web.jina_search import search_jina
from open_webui.tools.builtin import search_web


class TestJinaSearch(unittest.TestCase):
    def test_empty_query_raises_value_error(self):
        with self.assertRaises(ValueError):
            search_jina('test-key', '   ', 5)

    def test_http_error_includes_response_body(self):
        mock_response = MagicMock()
        mock_response.status_code = 422
        mock_response.text = '{"detail": "Query is invalid"}'
        mock_response.json.return_value = {'detail': 'Query is invalid'}
        mock_response.raise_for_status.side_effect = requests.HTTPError(
            '422 Client Error: Unprocessable Entity for url: https://s.jina.ai/',
            response=mock_response,
        )

        with patch('open_webui.retrieval.web.jina_search.requests.post', return_value=mock_response) as mock_post:
            with self.assertRaises(requests.HTTPError) as ctx:
                search_jina('test-key', 'valid query', 25)

        mock_post.assert_called_once()
        sent_payload = mock_post.call_args.kwargs['json']
        self.assertEqual(sent_payload['q'], 'valid query')
        self.assertEqual(sent_payload['count'], 10)
        self.assertIn('Query is invalid', str(ctx.exception))

    def test_no_results_42206_returns_empty_list(self):
        mock_response = MagicMock()
        mock_response.status_code = 422
        mock_response.json.return_value = {
            'data': None,
            'code': 422,
            'name': 'AssertionFailureError',
            'status': 42206,
            'message': 'No search results available for query "foo"',
        }
        mock_response.raise_for_status.side_effect = requests.HTTPError(
            '422 Client Error: Unprocessable Entity for url: https://s.jina.ai/',
            response=mock_response,
        )

        with patch('open_webui.retrieval.web.jina_search.requests.post', return_value=mock_response):
            results = search_jina('test-key', 'foo', 5)

        self.assertEqual(results, [])

    def test_count_clamped_to_at_least_one(self):
        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {'data': []}

        with patch('open_webui.retrieval.web.jina_search.requests.post', return_value=mock_response) as mock_post:
            results = search_jina('test-key', 'hello', 0)

        self.assertEqual(results, [])
        self.assertEqual(mock_post.call_args.kwargs['json']['count'], 1)

    def test_search_web_rejects_empty_query(self):
        result = asyncio.run(search_web('   ', __request__=SimpleNamespace()))
        self.assertIn('Search query must not be empty', result)


if __name__ == '__main__':
    unittest.main()
