"""Adzuna jobs API exposed as a LangChain tool."""
import os, time
import requests
from langchain_core.tools import tool

BASE = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"


def _get(url, params, attempts=4):
    delay = 1.5
    for i in range(attempts):
        try:
            r = requests.get(url, params=params, timeout=15)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            if i == attempts - 1:
                raise
            time.sleep(delay); delay *= 2


@tool
def search_jobs(what: str, where: str = "", country: str = "us",
                max_days_old: int = 30, pages: int = 2) -> dict:
    """Search real job postings on Adzuna.

    Args:
        what: job title / keywords, e.g. "data analyst".
        where: location text (city/state). Empty = whole country.
        country: 2-letter Adzuna country code (in, us, gb, au, ca, de, fr, sg...).
        max_days_old: only postings newer than this many days.
        pages: pages of 50 results to pull (1-5).
    Returns a dict with 'postings' (list) and 'error' (str or None).
    """
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {"postings": [], "error": "Missing ADZUNA_APP_ID / ADZUNA_APP_KEY"}
    out, error = [], None
    for page in range(1, max(1, min(pages, 5)) + 1):
        params = {"app_id": app_id, "app_key": app_key, "results_per_page": 50,
                  "what": what, "max_days_old": max_days_old,
                  "content-type": "application/json"}
        if where:
            params["where"] = where
        try:
            data = _get(BASE.format(country=country, page=page), params)
        except Exception as e:  # keep partial results, report the failure
            error = f"{type(e).__name__}: {e} (page {page})"
            break
        results = data.get("results", [])
        for j in results:
            out.append({
                "id": str(j.get("id")),
                "title": j.get("title", ""),
                "company": (j.get("company") or {}).get("display_name", "Unknown"),
                "location": (j.get("location") or {}).get("display_name", ""),
                "created": j.get("created", ""),
                "salary_min": j.get("salary_min"),
                "salary_max": j.get("salary_max"),
                "salary_is_predicted": str(j.get("salary_is_predicted", "0")),
                "description": (j.get("description") or "")[:1200],
            })
        if len(results) < 50:
            break
    return {"postings": out, "error": error}
