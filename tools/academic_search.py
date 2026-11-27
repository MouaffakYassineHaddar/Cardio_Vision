# tools/academic_search.py
import requests
import xml.etree.ElementTree as ET

def pubmed_search(query: str, max_results: int = 3) -> list:
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {'db': 'pubmed', 'term': query, 'retmax': max_results, 'retmode': 'json'}
    resp = requests.get(url, params=params)
    if resp.status_code != 200:
        return []
    data = resp.json()
    ids = data.get('esearchresult', {}).get('idlist', [])
    if not ids:
        return []
    # Récupérer les titres via efetch
    fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    fetch_params = {'db': 'pubmed', 'id': ','.join(ids), 'retmode': 'xml'}
    fetch_resp = requests.get(fetch_url, params=fetch_params)
    if fetch_resp.status_code != 200:
        return []
    root = ET.fromstring(fetch_resp.content)
    titles = []
    for article in root.findall('.//ArticleTitle'):
        titles.append(article.text)
    return titles[:max_results]

def arxiv_search(query: str, max_results: int = 3) -> list:
    url = "http://export.arxiv.org/api/query"
    params = {'search_query': f'all:{query}', 'max_results': max_results}
    resp = requests.get(url, params=params)
    if resp.status_code != 200:
        return []
    root = ET.fromstring(resp.content)
    titles = []
    for entry in root.findall('{http://www.w3.org/2005/Atom}entry'):
        title_elem = entry.find('{http://www.w3.org/2005/Atom}title')
        if title_elem is not None:
            titles.append(title_elem.text)
    return titles

def doaj_search(query: str, max_results: int = 3) -> list:
    url = f"https://doaj.org/api/search/articles/{query}"
    resp = requests.get(url)
    if resp.status_code != 200:
        return []
    data = resp.json()
    results = data.get('results', [])
    titles = []
    for r in results[:max_results]:
        bib = r.get('bibjson', {})
        title = bib.get('title', '')
        if title:
            titles.append(title)
    return titles