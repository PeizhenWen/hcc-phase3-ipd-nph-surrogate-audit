#!/usr/bin/env python
"""Article 13 - fetch verifiable etiology-subgroup (viral vs non-viral) HRs for ICI-based HCC phase III RCTs.

Public sources only:
  * Europe PMC REST (core metadata + open-access fullTextXML)
  * NCBI E-utilities (PubMed abstracts, efetch XML)
Every downloaded raw file is cached under _WORK/01_raw_data/literature/europepmc/ (re-runs reuse cache).

Stages
  1. fetch    : metadata / OA full text / PubMed abstract for target PMIDs + secondary-analysis searches
  2. candidates: regex scan (tables + paragraphs + abstracts) -> etiology_candidates.csv (for human curation)
  3. curated  : CURATED list below (filled after reading candidates); each snippet is verified to be an exact
                substring of its saved raw file; HR/CI are re-parsed from the snippet itself -> etiology_subgroup_hrs.csv

Run: shared-py310-omics python 01b_fetch_etiology_subgroups.py
"""
import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "01_raw_data" / "literature" / "europepmc"
OUT.mkdir(parents=True, exist_ok=True)
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
UA = {"User-Agent": "Article13-meta-epidemiology/1.0 (academic research; contact local)"}

TARGETS = {
    "IMbrave150": ("1L", ["32402160", "34902530"]),
    "HIMALAYA": ("1L", ["38319892", "38382875", "40222621"]),
    "CheckMate 9DW": ("1L", ["40349714"]),
    "CheckMate 459": ("1L", ["34914889"]),
    "RATIONALE-301": ("1L", ["37796513"]),
    "LEAP-002": ("1L", ["38039993"]),
    "CARES-310": ("1L", ["37499670", "41308676"]),
    "COSMIC-312": ("1L", ["35798016", "38364832"]),
    "ORIENT-32": ("1L", ["34143971"]),
    "KEYNOTE-240": ("2L", ["31790344", "37901200"]),
    "KEYNOTE-394": ("2L", []),
    "KEYNOTE-240/394 pooled": ("2L", ["40486134"]),
    "IMbrave050": ("adjuvant", ["37871608", "41580093"]),
    "LEAP-012": ("TACE", ["39798578"]),
    "EMERALD-1": ("TACE", ["39798579"]),
}

# Europe PMC queries for additional reports / dedicated etiology secondary analyses
SEARCHES = [
    ("KEYNOTE-394", 'KEYNOTE-394 AND pembrolizumab AND hepatocellular'),
    ("KEYNOTE-394", 'TITLE:"pembrolizumab" AND TITLE:"Asia" AND TITLE:"hepatocellular" AND PUB_YEAR:2023'),
    ("HIMALAYA", 'HIMALAYA AND tremelimumab AND (aetiology OR etiology OR "viral" OR "hepatitis B")'),
    ("IMbrave150", 'IMbrave150 AND (etiology OR aetiology OR "hepatitis B" OR "viral")'),
    ("KEYNOTE-240", 'KEYNOTE-240 AND ("hepatitis B" OR etiology OR aetiology OR Asian)'),
    ("CheckMate 459", '"CheckMate 459" AND (etiology OR aetiology OR "hepatitis")'),
    ("CheckMate 9DW", '"CheckMate 9DW" OR (nivolumab AND ipilimumab AND "first-line" AND hepatocellular AND "phase 3")'),
    ("RATIONALE-301", '"RATIONALE-301" OR (tislelizumab AND sorafenib AND hepatocellular)'),
    ("LEAP-002", '"LEAP-002" AND lenvatinib AND pembrolizumab'),
    ("CARES-310", '"CARES-310" OR (camrelizumab AND rivoceranib AND hepatocellular)'),
    ("COSMIC-312", '"COSMIC-312" OR (cabozantinib AND atezolizumab AND hepatocellular AND "phase 3")'),
    ("ORIENT-32", '"ORIENT-32" OR (sintilimab AND "IBI305" AND hepatocellular)'),
    ("IMbrave050", 'IMbrave050 AND (adjuvant OR etiology)'),
    ("LEAP-012", '"LEAP-012"'),
    ("EMERALD-1", '"EMERALD-1" AND durvalumab'),
    ("pooled", '(immunotherapy OR "immune checkpoint") AND hepatocellular AND (aetiology OR etiology) AND ("non-viral" OR nonviral) AND (meta-analysis OR "phase III" OR "phase 3")'),
    ("pooled", 'TITLE:("non-viral" OR nonviral OR "non-viral") AND TITLE:(immunotherapy OR "immune checkpoint") AND TITLE:hepatocellular'),
]


def get(url, binary=False, retries=3):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            time.sleep(0.3)
            return data if binary else data.decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            time.sleep(0.3)
            if e.code in (404, 400):
                return None
            if i == retries - 1:
                return None
        except Exception:
            time.sleep(1.5)
            if i == retries - 1:
                return None
    return None


def cached(path, url):
    if path.exists() and path.stat().st_size > 0:
        return path.read_text(encoding="utf-8")
    txt = get(url)
    if txt is not None:
        path.write_text(txt, encoding="utf-8")
    return txt


def epmc_core(pmid):
    url = f"{EPMC}/search?query=EXT_ID:{pmid}%20AND%20SRC:MED&resultType=core&format=json"
    txt = cached(OUT / f"core_{pmid}.json", url)
    try:
        res = json.loads(txt)["resultList"]["result"]
        return res[0] if res else {}
    except Exception:
        return {}


def fetch_paper(pmid, trial, role):
    rec = {"pmid": pmid, "trial": trial, "role": role}
    core = epmc_core(pmid)
    rec["title"] = core.get("title", "")
    rec["journal"] = (core.get("journalInfo") or {}).get("journal", {}).get("medlineAbbreviation", "")
    rec["year"] = core.get("pubYear", "")
    rec["pmcid"] = core.get("pmcid", "")
    rec["isOpenAccess"] = core.get("isOpenAccess", "N")
    rec["inEPMC"] = core.get("inEPMC", "N")
    rec["fulltext_file"] = ""
    if rec["pmcid"]:
        p = OUT / f"fulltext_{rec['pmcid']}.xml"
        txt = cached(p, f"{EPMC}/{rec['pmcid']}/fullTextXML")
        if txt and "<article" in txt:
            rec["fulltext_file"] = p.name
        elif p.exists() and (txt is None or "<article" not in txt):
            p.unlink()
    p = OUT / f"pubmed_{pmid}.xml"
    txt = cached(p, f"{EUTILS}/efetch.fcgi?db=pubmed&id={pmid}&retmode=xml")
    rec["abstract_file"] = p.name if txt and "<PubmedArticle" in txt else ""
    rec["fulltext_available"] = bool(rec["fulltext_file"])
    return rec


def stage_fetch():
    papers = {}
    for trial, (setting, pmids) in TARGETS.items():
        for pm in pmids:
            papers[pm] = (trial, "primary/update")
    search_log = []
    for trial, q in SEARCHES:
        url = f"{EPMC}/search?query={urllib.parse.quote(q)}&format=json&pageSize=40&resultType=lite"
        safe = re.sub(r"[^A-Za-z0-9]+", "_", q)[:80]
        txt = cached(OUT / f"search_{safe}.json", url)
        hits = []
        try:
            for r in json.loads(txt)["resultList"]["result"]:
                hits.append({k: r.get(k, "") for k in ("pmid", "pmcid", "title", "journalTitle", "pubYear", "isOpenAccess")})
        except Exception:
            pass
        search_log.append({"trial": trial, "query": q, "n_hits": len(hits), "hits": hits})
    # keep secondary hits whose title is plausibly a report/secondary analysis of a target trial
    kw = re.compile(r"(aetiolog|etiolog|viral|hepatitis|HBV|HCV|subgroup|Asia|KEYNOTE|IMbrave|HIMALAYA|CheckMate|LEAP|EMERALD|RATIONALE|CARES|COSMIC|ORIENT|phase 3|phase III)", re.I)
    for s in search_log:
        for h in s["hits"]:
            if h["pmid"] and h["pmid"] not in papers and kw.search(h["title"] or ""):
                papers[h["pmid"]] = (s["trial"], "search:" + s["query"][:60])
    recs = []
    for pm, (trial, role) in papers.items():
        recs.append(fetch_paper(pm, trial, role))
        print(pm, trial, recs[-1]["pmcid"], recs[-1]["fulltext_available"], recs[-1]["title"][:90], flush=True)
    json.dump({"papers": recs, "searches": search_log}, open(OUT / "etiology_search_log.json", "w"), indent=1)
    return recs


# ---------------------------------------------------------------- candidate extraction
LABEL = re.compile(r"(HBV|HCV|hepatitis\s*B|hepatitis\s*C|non[- ]?viral|nonviral|uninfected|non[- ]?HBV|viral|other\s+a?etiolog|no\s+viral|alcohol|NASH|NAFLD|MASLD)", re.I)
HRCI = re.compile(r"(\d\.\d{1,3})\s*[\[(;,]?\s*(?:95%\s*CI[:,]?\s*)?[\[(]?\s*(\d\.\d{1,3})\s*(?:-|–|—|‑|to|,)\s*(\d\.\d{1,3})")


def strip_with_map(raw):
    """Return plain text and mapping plain-index -> raw-index (tags removed, entities minimally decoded)."""
    out, mp = [], []
    i, n = 0, len(raw)
    ents = {"&amp;": "&", "&lt;": "<", "&gt;": ">", "&#x02013;": "–", "&#8211;": "–", "&#x02009;": " ", "&#160;": " ", "&#xa0;": " ", "&#x000a0;": " ", "&#x02212;": "−", "&#x02014;": "—"}
    while i < n:
        c = raw[i]
        if c == "<":
            j = raw.find(">", i)
            if j == -1:
                break
            tag = raw[i + 1:j].split()[0].strip("/").lower() if raw[i + 1:j].strip() else ""
            if tag in ("td", "th", "tr", "p", "title", "sec", "br", "abstracttext"):
                out.append(" | " if tag in ("td", "th") else " ")
                mp.extend([i] * (3 if tag in ("td", "th") else 1))
            i = j + 1
            continue
        if c == "&":
            j = raw.find(";", i)
            if 0 < j - i < 10:
                e = raw[i:j + 1]
                out.append(ents.get(e, " "))
                mp.append(i)
                i = j + 1
                continue
        out.append(c)
        mp.append(i)
        i += 1
    return "".join(out), mp


def scan_file(path):
    raw = path.read_text(encoding="utf-8")
    cands = []
    # tables rows
    for m in re.finditer(r"<tr\b.*?</tr>", raw, re.S):
        seg = m.group(0)
        txt, _ = strip_with_map(seg)
        if LABEL.search(txt) and HRCI.search(txt):
            cands.append(("table_row", re.sub(r"\s+", " ", txt)[:400], seg))
    # paragraphs / abstract text
    for m in re.finditer(r"<(p|AbstractText)\b[^>]*>.*?</\1>", raw, re.S):
        seg = m.group(0)
        txt, _ = strip_with_map(seg)
        for sent in re.split(r"(?<=[.;])\s+(?=[A-Z])", txt):
            if LABEL.search(sent) and HRCI.search(sent) and re.search(r"(HR|hazard)", sent, re.I):
                cands.append(("sentence", re.sub(r"\s+", " ", sent)[:500], ""))
    return cands


def stage_candidates(recs):
    rows = []
    for r in recs:
        for fkey in ("fulltext_file", "abstract_file"):
            if not r.get(fkey):
                continue
            for kind, txt, _ in scan_file(OUT / r[fkey]):
                rows.append({"trial": r["trial"], "pmid": r["pmid"], "pmcid": r["pmcid"], "file": r[fkey], "kind": kind, "text": txt})
    with open(OUT / "etiology_candidates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["trial", "pmid", "pmcid", "file", "kind", "text"])
        w.writeheader()
        w.writerows(rows)
    print("candidates:", len(rows))
    return rows


# ---------------------------------------------------------------- curated rows (verified against raw files)
# (trial, setting, comparison, subgroup, endpoint, n_subgroup, source_pmid, source_pmcid, source_file, verbatim_snippet)
CURATED = []


def parse_hr(snippet):
    t, _ = strip_with_map(snippet)
    t = t.replace("−", "-")
    m = HRCI.search(t)
    return (m.group(1), m.group(2), m.group(3)) if m else ("", "", "")


def stage_curated():
    out, bad = [], []
    for row in CURATED:
        (trial, setting, comp, sub, ep, n, pmid, pmcid, fname, snip, *hrs) = row
        raw = (OUT / fname).read_text(encoding="utf-8")
        if snip not in raw:
            bad.append((trial, sub, ep, fname))
            continue
        hr, lo, hi = hrs if hrs else parse_hr(snip)
        for v in (hr, lo, hi):
            assert v in snip, (trial, sub, v)
        out.append({"trial": trial, "setting": setting, "comparison": comp, "subgroup": sub, "endpoint": ep,
                    "hr": hr, "ci_lo": lo, "ci_hi": hi, "n_subgroup": n, "source_pmid": pmid,
                    "source_pmcid": pmcid, "source_file": fname, "verbatim_snippet": snip})
    with open(OUT / "etiology_subgroup_hrs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["trial", "setting", "comparison", "subgroup", "endpoint", "hr", "ci_lo", "ci_hi",
                                          "n_subgroup", "source_pmid", "source_pmcid", "source_file", "verbatim_snippet"])
        w.writeheader()
        w.writerows(out)
    print(f"curated rows verified: {len(out)}; failed substring check: {len(bad)} {bad}")


if __name__ == "__main__":
    stages = sys.argv[1:] or ["fetch", "candidates", "curated"]
    recs = None
    if "fetch" in stages:
        recs = stage_fetch()
    if recs is None:
        recs = json.load(open(OUT / "etiology_search_log.json"))["papers"]
    if "candidates" in stages:
        stage_candidates(recs)
    if "curated" in stages:
        stage_curated()
