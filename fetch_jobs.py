import json
import os
import re
from datetime import datetime, timezone, timedelta
from urllib.parse import urlparse
import requests

try:
    from langdetect import detect_langs, DetectorFactory

    DetectorFactory.seed = 0
except Exception:  # langdetect missing: treat everything as English
    detect_langs = None

# Optional Gemini enrichment for newly discovered jobs
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
JOOBLE_API_KEY = os.getenv("JOOBLE_API_KEY", "").strip()
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "").strip()
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "").strip()

IST = timezone(timedelta(hours=5, minutes=30))

SEARCH_QUERIES = [
    "Geospatial Data Scientist",
    "GeoAI",
    "PostGIS",
    "GIS Developer Cesium",
    "Remote Sensing Python",
    "FME GIS Engineer",
    "GIS Consultant Pre-Sales",
    "Digital Twin GIS",
]

# Weighted keyword rubric calibrated to Packiarajan's profile
SKILL_WEIGHTS = {
    "postgis": 10,
    "postgresql": 6,
    "geoai": 12,
    "cesium": 10,
    "digital twin": 10,
    "fme": 9,
    "geopandas": 8,
    "rasterio": 8,
    "pytorch": 7,
    "transformers": 7,
    "langgraph": 8,
    "langchain": 6,
    "fastapi": 7,
    "lidar": 7,
    "pdal": 7,
    "uav": 6,
    "drone": 6,
    "sar": 7,
    "sentinel": 6,
    "google earth engine": 6,
    "gee": 5,
    "arcgis": 6,
    "qgis": 5,
    "geoserver": 6,
    "aws": 6,
    "azure": 6,
    "docker": 5,
    "pre-sales": 10,
    "presales": 10,
    "rfp": 9,
    "solution architect": 8,
    "site selection": 9,
    "chennai": 10,
    "bengaluru": 5,
    "bangalore": 5,
    "hyderabad": 4,
}

# Countries to search: display name (Jooble) and Adzuna country code
COUNTRIES = [
    {"name": "India", "adzuna": "in", "region": "India", "queries": 8},
    {"name": "Netherlands", "adzuna": "nl", "region": "Europe", "queries": 8},
    {"name": "Germany", "adzuna": "de", "region": "Europe", "queries": 8},
    {"name": "Australia", "adzuna": "au", "region": "Australia", "queries": 8},
    # More of Europe. Adzuna covers some of these; the rest are searched through Jooble only.
    # Fewer queries per country keeps total API calls modest.
    {"name": "United Kingdom", "adzuna": "gb", "region": "Europe", "queries": 5},
    {"name": "France", "adzuna": "fr", "region": "Europe", "queries": 4},
    {"name": "Austria", "adzuna": "at", "region": "Europe", "queries": 4},
    {"name": "Italy", "adzuna": "it", "region": "Europe", "queries": 4},
    {"name": "Poland", "adzuna": "pl", "region": "Europe", "queries": 4},
    {"name": "Switzerland", "adzuna": None, "region": "Europe", "queries": 4},
    {"name": "Spain", "adzuna": None, "region": "Europe", "queries": 4},
    {"name": "Sweden", "adzuna": None, "region": "Europe", "queries": 4},
    {"name": "Ireland", "adzuna": None, "region": "Europe", "queries": 4},
    {"name": "Belgium", "adzuna": None, "region": "Europe", "queries": 4},
    {"name": "Finland", "adzuna": None, "region": "Europe", "queries": 4},
]

EXCLUDE_PATTERNS = re.compile(
    r"\b(intern|internship|fresher|0-1\s*yr|data\s*entry\s*operator|autocad\s*draftsman|telecaller|bpo)\b",
    re.IGNORECASE,
)


TRANSLATE_LANGS = ("de", "nl", "af", "fr", "it", "es", "pl", "sv", "da", "no", "pt", "fi")

ENGLISH_HINTS = {
    "data", "scientist", "engineer", "developer", "analyst", "manager", "consultant", "specialist",
    "senior", "junior", "lead", "architect", "geospatial", "gis", "remote", "sensing", "software",
    "solution", "solutions", "technical", "researcher", "research", "officer", "sales", "the", "and",
    "of", "for", "with", "in", "digital", "twin", "cloud", "full", "stack", "python", "spatial",
}

GEO_TERMS = re.compile(
    r"(\bgis\b|geospatial|geo-spatial|geoai|geoinformat|geodata|geodaten|geodät|remote sensing|"
    r"fernerkundung|earth observation|lidar|postgis|cartograph|kartograph|spatial data|"
    r"digital twin|digitaler zwilling|photogrammetr|geomatics|geomatik|qgis|arcgis|\bfme\b)",
    re.IGNORECASE,
)


def strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or "")).strip()


def to_english(text: str) -> tuple[str, bool]:
    """Translate German/Dutch (or any non-English) text to English. Returns (text, was_translated)."""
    if not text or len(text.strip()) < 4 or detect_langs is None:
        return text, False
    try:
        top = detect_langs(text)[0]
    except Exception:
        return text, False
    # Only translate text that is confidently in a European language (Afrikaans is often Dutch mis-detected)
    if not (top.lang in TRANSLATE_LANGS and top.prob >= 0.85):
        return text, False
    # Short English job titles (e.g. "Geospatial Data Scientist") are sometimes mis-detected: skip them
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if len(words) <= 6 and sum(w in ENGLISH_HINTS for w in words) >= 2:
        return text, False

    if GEMINI_API_KEY:
        try:
            from google import genai

            client = genai.Client(api_key=GEMINI_API_KEY)
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents="Translate this job-posting text to English. Return only the translation:\n" + text[:1500],
            )
            out = (resp.text or "").strip()
            if out:
                return out, True
        except Exception as e:
            print(f"[Translate] Gemini failed: {e}")
    try:
        from deep_translator import GoogleTranslator

        out = GoogleTranslator(source="auto", target="en").translate(text[:4500])
        if out:
            return out, True
    except Exception as e:
        print(f"[Translate] fallback failed: {e}")
    return text, False


def normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    return f"{parsed.netloc}{parsed.path}".rstrip("/").lower()


def score_job(title: str, location: str, summary: str) -> tuple[int, str, list[str]]:
    blob = f"{title} {location} {summary}".lower()
    raw_score = 48  # Baseline for matching a geospatial search query
    matched_skills = []

    for kw, weight in SKILL_WEIGHTS.items():
        if kw in blob:
            raw_score += weight
            matched_skills.append(kw.upper() if len(kw) <= 4 else kw.title())

    final_score = min(97, max(65, raw_score))
    if final_score >= 86:
        category = "Apply First"
    elif any(w in blob for w in ["foundation model", "researcher", "phd", "10+ years", "12+ years"]):
        category = "Stretch"
    else:
        category = "Good Match"

    return final_score, category, matched_skills[:6]


def enrich_with_gemini(title: str, company: str, summary: str, matched: list[str]) -> tuple[str, str]:
    if not GEMINI_API_KEY:
        match_txt = (
            f"Aligns with your {', '.join(matched)} stack and 14+ yrs enterprise cloud/data leadership."
            if matched
            else "Matches your M.Tech Geoinformatics, M.Sc. Data Science, and PostGIS/Python background."
        )
        return match_txt, "Verify domain-specific tooling in full JD."

    try:
        from google import genai

        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt = (
            f"Candidate: Senior Cloud/Data Architect (14+ yrs AWS/Azure/Pre-Sales) + M.Sc. Data Science + "
            f"M.Tech Geoinformatics (PostGIS, GeoAI, LangGraph, CesiumJS, FME, LiDAR, SAR).\n"
            f"Job: {title} at {company}. Description: {summary[:700]}\n"
            f"Return strictly valid JSON with keys 'match' (1 concise sentence) and 'gap' (1 short phrase)."
        )
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        text = resp.text.strip().removeprefix("```json").removesuffix("```").strip()
        parsed = json.loads(text)
        return parsed.get("match", ""), parsed.get("gap", "Check specific domain requirements.")
    except Exception:
        return (
            f"Strong overlap on {', '.join(matched) or 'PostGIS, Python & GeoAI'} plus enterprise architecture.",
            "Review full job description for niche domain tools.",
        )


def fetch_jooble() -> list[dict]:
    if not JOOBLE_API_KEY:
        return []
    results = []
    endpoint = f"https://jooble.org/api/{JOOBLE_API_KEY}"
    for country in COUNTRIES:
        for q in SEARCH_QUERIES[: country.get("queries", 8)]:
            try:
                r = requests.post(
                    endpoint,
                    json={"keywords": q, "location": country["name"], "page": 1},
                    timeout=15,
                )
                if r.status_code != 200:
                    continue
                for item in r.json().get("jobs", []):
                    title = item.get("title", "").strip()
                    snippet = re.sub(r"<[^>]+>", " ", item.get("snippet", "")).strip()
                    loc = item.get("location", country["name"]).strip()
                    link = item.get("link", "").strip()
                    comp = item.get("company", "Hiring Organization").strip()
                    if not title or not link or EXCLUDE_PATTERNS.search(title):
                        continue
                    results.append(
                        {
                            "title": title,
                            "company": comp,
                            "location": loc,
                            "country": country["name"],
                            "region": country["region"],
                            "exp": "3–10 Yrs",
                            "summary": snippet[:220] + ("..." if len(snippet) > 220 else ""),
                            "url": link,
                            "source": "Jooble",
                        }
                    )
            except Exception as e:
                print(f"[Jooble] {country['name']} / '{q}' failed: {e}")
    return results


def fetch_adzuna() -> list[dict]:
    if not (ADZUNA_APP_ID and ADZUNA_APP_KEY):
        return []
    results = []
    for country in COUNTRIES:
        if not country.get("adzuna"):
            continue
        for q in SEARCH_QUERIES[: min(5, country.get("queries", 5))]:
            try:
                url = f"https://api.adzuna.com/v1/api/jobs/{country['adzuna']}/search/1"
                params = {
                    "app_id": ADZUNA_APP_ID,
                    "app_key": ADZUNA_APP_KEY,
                    "what": q,
                    "results_per_page": 15,
                    "max_days_old": 14,
                }
                r = requests.get(url, params=params, timeout=15)
                if r.status_code != 200:
                    continue
                for item in r.json().get("results", []):
                    title = item.get("title", "").strip()
                    desc = item.get("description", "").strip()
                    loc = item.get("location", {}).get("display_name", country["name"])
                    comp = item.get("company", {}).get("display_name", "Enterprise Employer")
                    link = item.get("redirect_url", "").strip()
                    if not title or not link or EXCLUDE_PATTERNS.search(title):
                        continue
                    results.append(
                        {
                            "title": title,
                            "company": comp,
                            "location": loc,
                            "country": country["name"],
                            "region": country["region"],
                            "exp": "3–8 Yrs",
                            "summary": desc[:220] + ("..." if len(desc) > 220 else ""),
                            "url": link,
                            "source": "Adzuna",
                        }
                    )
            except Exception as e:
                print(f"[Adzuna] {country['name']} / '{q}' failed: {e}")
    return results


def fetch_arbeitnow() -> list[dict]:
    """Free, keyless job board API (mostly Germany / DACH, some NL). Filtered to geospatial roles."""
    results = []
    for page in (1, 2, 3):
        try:
            r = requests.get("https://www.arbeitnow.com/api/job-board-api", params={"page": page}, timeout=20)
            if r.status_code != 200:
                break
            for item in r.json().get("data", []):
                title = (item.get("title") or "").strip()
                desc = strip_html(item.get("description", ""))
                link = (item.get("url") or "").strip()
                loc = (item.get("location") or "Germany").strip()
                blob = f"{title} {' '.join(item.get('tags', []))} {desc[:600]}"
                if not title or not link or EXCLUDE_PATTERNS.search(title) or not GEO_TERMS.search(blob):
                    continue
                if item.get("remote"):
                    loc = f"{loc} (Remote)"
                results.append(
                    {
                        "title": title,
                        "company": (item.get("company_name") or "Hiring Organization").strip(),
                        "location": loc,
                        "country": "Germany",
                        "region": "Europe",
                        "exp": "3–8 Yrs",
                        "summary": desc[:220] + ("..." if len(desc) > 220 else ""),
                        "url": link,
                        "source": "Arbeitnow",
                    }
                )
        except Exception as e:
            print(f"[Arbeitnow] page {page} failed: {e}")
    return results


def fetch_remotive() -> list[dict]:
    """Free remote-jobs API. Kept to a few requests per day, as Remotive asks."""
    results = []
    for q in ("GIS", "geospatial", "remote sensing"):
        try:
            r = requests.get("https://remotive.com/api/remote-jobs", params={"search": q, "limit": 20}, timeout=20)
            if r.status_code != 200:
                continue
            for item in r.json().get("jobs", []):
                title = (item.get("title") or "").strip()
                desc = strip_html(item.get("description", ""))
                link = (item.get("url") or "").strip()
                if not title or not link or EXCLUDE_PATTERNS.search(title):
                    continue
                if not GEO_TERMS.search(f"{title} {desc[:600]}"):
                    continue
                results.append(
                    {
                        "title": title,
                        "company": (item.get("company_name") or "Hiring Organization").strip(),
                        "location": f"Remote ({(item.get('candidate_required_location') or 'Worldwide').strip()})",
                        "country": "Remote",
                        "region": "Remote",
                        "exp": "3–8 Yrs",
                        "summary": desc[:220] + ("..." if len(desc) > 220 else ""),
                        "url": link,
                        "source": "Remotive",
                    }
                )
        except Exception as e:
            print(f"[Remotive] Query '{q}' failed: {e}")
    return results


def main():
    existing_jobs = []
    if os.path.exists("jobs.json"):
        with open("jobs.json", "r", encoding="utf-8-sig") as f:
            data = json.load(f)
            existing_jobs = data.get("jobs", [])

    existing_by_url = {normalize_url(j["url"]): j for j in existing_jobs if j.get("url")}
    existing_by_key = {f"{j['title'].lower()}|{j['company'].lower()}": j for j in existing_jobs}

    fresh_raw = fetch_jooble() + fetch_adzuna() + fetch_arbeitnow() + fetch_remotive()
    merged = list(existing_jobs)

    new_count = 0
    for item in fresh_raw:
        norm_u = normalize_url(item["url"])
        dedup_key = f"{item['title'].lower()}|{item['company'].lower()}"
        if norm_u in existing_by_url or dedup_key in existing_by_key:
            continue

        # Translate German/Dutch (or any non-English) postings so scoring and display work in English
        if item.get("country") not in (None, "India"):
            orig_title = item["title"]
            item["title"], t1 = to_english(item["title"])
            item["summary"], t2 = to_english(item["summary"])
            item["translated"] = t1 or t2
            item["original_title"] = orig_title if t1 else ""

        score, cat, matched = score_job(item["title"], item["location"], item["summary"])
        if score < 70:
            continue

        match_txt, gap_txt = enrich_with_gemini(item["title"], item["company"], item["summary"], matched)
        new_entry = {
            "title": item["title"],
            "company": item["company"],
            "location": item["location"],
            "country": item.get("country", "India"),
            "region": item.get("region", "India"),
            "source": item.get("source", ""),
            "translated": item.get("translated", False),
            "original_title": item.get("original_title", ""),
            "exp": item["exp"],
            "score": score,
            "cat": cat,
            "summary": item["summary"],
            "match": match_txt,
            "gap": gap_txt,
            "url": item["url"],
            "added_date": datetime.now(IST).strftime("%Y-%m-%d"),
        }
        merged.append(new_entry)
        existing_by_url[norm_u] = new_entry
        existing_by_key[dedup_key] = new_entry
        new_count += 1

    # Sort by highest fit score, keep top 80 active roles, and assign rank
    merged.sort(key=lambda x: x.get("score", 0), reverse=True)
    merged = merged[:80]
    for idx, job in enumerate(merged, start=1):
        job["rank"] = idx

    payload = {
        "last_updated_ist": datetime.now(IST).strftime("%d %b %Y, %I:%M %p IST"),
        "new_roles_added_today": new_count,
        "total_roles": len(merged),
        "jobs": merged,
    }

    with open("jobs.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"Updated jobs.json: {len(merged)} total roles ({new_count} new).")


if __name__ == "__main__":
    main()