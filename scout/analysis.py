"""Deterministic number-crunching. Every figure in the brief comes from here, not the LLM."""
import statistics
from collections import Counter
from datetime import datetime, timezone

CURRENCY = {"in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD",
            "de": "EUR", "fr": "EUR", "sg": "SGD", "nl": "EUR", "nz": "NZD"}

ALIASES = {"postgres": "postgresql", "postgre sql": "postgresql", "js": "javascript",
           "node": "node.js", "nodejs": "node.js", "powerbi": "power bi", "ms excel": "excel",
           "microsoft excel": "excel", "k8s": "kubernetes", "ml": "machine learning",
           "tf": "terraform", "golang": "go", "py": "python", "reactjs": "react"}


def canon(skill: str) -> str:
    s = skill.strip().lower().replace("_", " ")
    return ALIASES.get(s, s)


def annual_salary(p: dict):
    """Return a single annual figure, or None. Predicted salaries are excluded."""
    if p.get("salary_is_predicted") in ("1", 1, True):
        return None
    lo, hi = p.get("salary_min"), p.get("salary_max")
    if not lo and not hi:
        return None
    v = (lo + hi) / 2 if lo and hi else (lo or hi)
    if v < 500:           # looks hourly
        v *= 2080
    return v if v >= 1000 else None


def confidence(n: int) -> str:
    """Thresholds: High >= 50 postings, Medium 15-49, Low < 15."""
    return "High" if n >= 50 else "Medium" if n >= 15 else "Low"


def compute_stats(postings: list[dict], batch_results: list, country: str) -> dict:
    tags = {}
    for br in batch_results:
        for it in br["items"]:
            tags[it["id"]] = it
    relevant = [p for p in postings if tags.get(p["id"], {}).get("relevant", False)]
    n = len(relevant)

    now = datetime.now(timezone.utc)
    ages = []
    for p in relevant:
        try:
            ages.append((now - datetime.fromisoformat(p["created"].replace("Z", "+00:00"))).days)
        except Exception:
            pass

    employers = Counter(p["company"] for p in relevant).most_common(8)

    sal = [s for s in (annual_salary(p) for p in relevant) if s]
    salary = {"n_disclosed": len(sal), "share_disclosed": round(len(sal) / n, 2) if n else 0,
              "currency": CURRENCY.get(country, "local"), "period": "annual"}
    if len(sal) >= 4:
        q = statistics.quantiles(sal, n=4)
        salary.update(median=round(statistics.median(sal)), p25=round(q[0]), p75=round(q[2]))
    elif sal:
        salary.update(median=round(statistics.median(sal)), p25=round(min(sal)), p75=round(max(sal)))

    skill_ctr = Counter()
    for p in relevant:
        skills = {canon(s) for s in tags[p["id"]]["skills"] if s.strip()}  # set => once per posting
        skill_ctr.update(skills)
    top_skills = [{"skill": s, "n": c, "share": round(c / n, 2)} for s, c in skill_ctr.most_common(15)] if n else []

    return {"n_fetched": len(postings), "n_relevant": n,
            "median_age_days": statistics.median(ages) if ages else None,
            "pct_last_7_days": round(sum(a <= 7 for a in ages) / len(ages), 2) if ages else None,
            "top_employers": [{"employer": e, "n": c} for e, c in employers],
            "salary": salary, "top_skills": top_skills}
