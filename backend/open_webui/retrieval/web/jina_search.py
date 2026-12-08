from __future__ import annotations

import logging

import requests
from open_webui.retrieval.web.main import SearchResult
from yarl import URL

log = logging.getLogger(__name__)


def search_jina(api_key: str, query: str, count: int, base_url: str = '') -> list[SearchResult]:
    """
    Search using Jina's Search API and return the results as a list of SearchResult objects.
    Args:
        api_key (str): The Jina API key
        query (str): The query to search for
        count (int): The number of results to return
        base_url (str): Optional custom base URL for the Jina API

    Returns:
        A list of SearchResult objects.
    """
    query = (query or '').strip()
    if not query:
        raise ValueError('Jina search query must not be empty')

    jina_search_endpoint = base_url or 'https://s.jina.ai/'

    headers = {
        'Accept': 'application/json',
        'Content-Type': 'application/json',
        'Authorization': api_key,
        'X-Retain-Images': 'none',
    }

    payload = {'q': query, 'count': max(1, min(int(count), 10))}

    url = str(URL(jina_search_endpoint))
    response = requests.post(url, headers=headers, json=payload)
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        if response.status_code == 422:
            try:
                err_body = response.json()
            except ValueError:
                err_body = {}
            if isinstance(err_body, dict) and (
                err_body.get('status') == 42206 or 'No search results available' in str(err_body.get('message', ''))
            ):
                log.info('Jina search returned no results for query: %s', query)
                return []
        detail = (response.text or '').strip()[:500]
        log.error('Jina search request failed (%s): %s', response.status_code, detail)
        if detail:
            raise requests.HTTPError(f'{exc} - {detail}', response=response) from exc
        raise
    data = response.json()

    results = []
    for result in data['data']:
        results.append(
            SearchResult(
                link=result['url'],
                title=result.get('title'),
                snippet=result.get('content'),
            )
        )

    return results
