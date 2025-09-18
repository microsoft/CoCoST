# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""search is a Python library for online searching, easily."""
from time import sleep
from bs4 import BeautifulSoup
from requests import get
from .user_agents import get_useragent, _useragent_list
import urllib
import random

AGENT_IDX_LIST=[i for i in range(len(_useragent_list))]
IDX=random.randint(0, len(AGENT_IDX_LIST)-1)

def request_url(url, is_google_search=False, params=None, proxies=None, timeout=None):
    global IDX,AGENT_IDX_LIST
    while True:
        if is_google_search:
            resp = get(url, headers={"User-Agent": get_useragent(AGENT_IDX_LIST[IDX])}, params=params, proxies=proxies, timeout=timeout)
        else:
            resp = get(url, headers={"User-Agent": get_useragent(AGENT_IDX_LIST[IDX])})
        if resp.status_code != 429:
            IDX=(IDX+1)%len(AGENT_IDX_LIST)
            return resp
        elif len(AGENT_IDX_LIST)!=1:
            del AGENT_IDX_LIST[IDX]
            print(f"Agent {IDX} is blocked. Removed from the list.")
            print(AGENT_IDX_LIST)
            IDX=IDX%len(AGENT_IDX_LIST)
        else:
            raise Exception("All agents are blocked.")

def _req(term, results, lang, start, proxies, timeout):
    resp=request_url("https://www.google.com/search", True, {"q": term, "num": results + 2, "hl": lang, "start": start}, proxies, timeout)
    # resp = get(
    #     url="https://www.google.com/search",
    #     headers={
    #         "User-Agent": get_useragent(AGENT_IDX_LIST[IDX])
    #     },
    #     params={
    #         "q": term,
    #         "num": results + 2,  # Prevents multiple requests
    #         "hl": lang,
    #         "start": start,
    #     },
    #     proxies=proxies,
    #     timeout=timeout,
    # )
    resp.raise_for_status()
    return resp


class SearchResult:
    def __init__(self, url, title, description):
        self.url = url
        self.title = title
        self.description = description

    def __repr__(self):
        return f"SearchResult(url={self.url}, title={self.title}, description={self.description})"


def search(term, num_results=10, lang="en", proxy=None, advanced=False, sleep_interval=0, timeout=5):
    """Search the Google search engine"""

    escaped_term = urllib.parse.quote_plus(term) # make 'site:xxx.xxx.xxx ' works.

    # Proxy
    proxies = None
    if proxy:
        if proxy.startswith("https"):
            proxies = {"https": proxy}
        else:
            proxies = {"http": proxy}

    # Fetch
    start = 0
    while start < num_results:
        # Send request
        resp = _req(escaped_term, num_results - start,
                    lang, start, proxies, timeout)

        # Parse
        soup = BeautifulSoup(resp.text, "html.parser")
        result_block = soup.find_all("div", attrs={"class": "g"})
        if len(result_block) ==0:
            start += 1
        for result in result_block:
            # Find link, title, description
            link = result.find("a", href=True)
            title = result.find("h3")
            description_box = result.find(
                "div", {"style": "-webkit-line-clamp:2"})
            if description_box:
                description = description_box.text
                if link and title and description:
                    start += 1
                    if advanced:
                        yield SearchResult(link["href"], title.text, description)
                    else:
                        yield link["href"]
        sleep(sleep_interval)

        if start == 0:
            return []