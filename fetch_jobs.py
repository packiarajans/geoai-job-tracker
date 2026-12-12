import json
import os
import re
from datetime import datetime, timezone, timedelta
from urllib.parse import urlparse
import requests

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
    {"name": "India", "adzuna": "in"},
    {"name": "Netherlands", "adzuna": "nl"},
    {"name": "Germany", "adzuna": "de"},
    {"name": "Australia", "adzuna": "au"},
]

EXCLUDE_PATTERNS = re.compile(
    r"\b(intern|internship|fresher|0-1\s*yr|data\s*entry\s*operator|autocad\s*draftsman|telecaller|bpo)\b",
    re.IGNORECASE,
)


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
        for q in SEARCH_QUERIES:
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
        for q in SEARCH_QUERIES[:5]:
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
                            "exp": "3–8 Yrs",
                            "summary": desc[:220] + ("..." if len(desc) > 220 else ""),
                            "url": link,
                            "source": "Adzuna",
                        }
                    )
            except Exception as e:
                print(f"[Adzuna] {country['name']} / '{q}' failed: {e}")
    return results


def main():
    existing_jobs = []
    if os.path.exists("jobs.json"):
        with open("jobs.json", "r", encoding="utf-8-sig") as f:
            data = json.load(f)
            existing_jobs = data.get("jobs", [])

    existing_by_url = {normalize_url(j["url"]): j for j in existing_jobs if j.get("url")}
    existing_by_key = {f"{j['title'].lower()}|{j['company'].lower()}": j for j in existing_jobs}

    fresh_raw = fetch_jooble() + fetch_adzuna()
    merged = list(existing_jobs)

    new_count = 0
    for item in fresh_raw:
        norm_u = normalize_url(item["url"])
        dedup_key = f"{item['title'].lower()}|{item['company'].lower()}"
        if norm_u in existing_by_url or dedup_key in existing_by_key:
            continue

        score, cat, matched = score_job(item["title"], item["location"], item["summary"])
        if score < 70:
            continue

        match_txt, gap_txt = enrich_with_gemini(item["title"], item["company"], item["summary"], matched)
        new_entry = {
            "title": item["title"],
            "company": item["company"],
            "location": item["location"],
            "country": item.get("country", "India"),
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