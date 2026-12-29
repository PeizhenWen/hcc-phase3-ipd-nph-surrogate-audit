#!/usr/bin/env python3
"""Fast NCBI PMC Open-Access XML fetcher for Phase III HCC etiology subgroups.
Uses NCBI E-utilities (elink + esearch db=pmc + batch efetch db=pmc) to download
open-access full-text XML for HCC Phase III trials & etiology subgroup meta-analyses,
saving raw XML to _WORK/01_raw_data/literature/pmc_oa/ and scanning tables/text for
trial-level viral (HBV/HCV) vs non-viral HRs.
"""
from __future__ import annotations

import gzip
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "_WORK" / "01_raw_data" / "literature" / "pmc_oa"
OUT.mkdir(parents=True, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (H02-Academic-Research)"}


def fetch(url: str, timeout: int = 30) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


SEED_PMIDS = [
    "32402160", "34902530", "38319892", "38382875", "40222621", "40349714",
    "34914889", "34143971", "37499670", "41308676", "37796513", "35798016",
    "38364832", "38039993", "29433850", "33044793", "39798579", "39798578",
    "37871608", "41580093", "26361969", "31790344", "37901200", "36455168",
    "40486134", "29972759", "27932229", "30665869", "34173317", "33762733",
    "36089098", "37095516", "38325410", "41701457", "41764966",
]

PMC_QUERIES = [
    '("IMbrave150"[tw] AND "HIMALAYA"[tw] AND "CheckMate 459"[tw] AND "non-viral"[tw] AND "meta-analysis"[ti]) AND open access[filter]',
    '("LEAP-002"[tw] AND "COSMIC-312"[tw] AND "non-viral"[tw] AND ("meta-analysis"[ti] OR "etiology"[ti] OR "aetiology"[ti])) AND open access[filter]',
    '("CheckMate 9DW"[tw] AND ("non-viral"[tw] OR "HBV"[tw]) AND ("meta-analysis"[ti] OR "aetiology"[ti] OR "etiology"[ti] OR "viral"[ti])) AND open access[filter]',
    '("IMbrave050"[tw] OR "EMERALD-1"[tw] OR "LEAP-012"[tw]) AND ("HBV"[tw] AND "non-viral"[tw]) AND open access[filter]',
    '("KEYNOTE-240"[tw] AND "KEYNOTE-394"[tw] AND ("HBV"[tw] OR "viral"[tw])) AND open access[filter]',
]


def main():
    pmc_ids = set()
    # 1. elink seed PMIDs -> PMC
    u_link = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi?dbfrom=pubmed&db=pmc&retmode=json&id=" + ",".join(SEED_PMIDS)
    try:
        d = json.loads(fetch(u_link, 25).decode())
        for ls in d.get("linksets", []):
            for ldb in ls.get("linksetdbs", []):
                if ldb.get("linkname") == "pubmed_pmc":
                    for pid in ldb.get("links", []):
                        pmc_ids.add(str(pid))
    except Exception as e:
        print("elink err:", e)
    print(f"Seed PMIDs with PMC IDs: {len(pmc_ids)} -> {sorted(pmc_ids)}")

    # 2. Search PMC OA directly for etiology meta-analyses & subgroup tables
    for q in PMC_QUERIES:
        u = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pmc&retmode=json&retmax=10&sort=relevance&term=" + urllib.parse.quote(q)
        try:
            ids = json.loads(fetch(u, 20).decode())["esearchresult"]["idlist"]
            print(f"  Query -> {len(ids)} PMC hits: {ids[:6]}")
            for i in ids[:6]:
                pmc_ids.add(str(i))
        except Exception as e:
            print("  esearch err:", e)
        time.sleep(0.35)

    pmc_list = sorted(pmc_ids)
    print(f"Fetching {len(pmc_list)} PMC XML articles in batches...")
    xml_path = OUT / "pmc_oa_hcc_etiology_fulltexts.xml.gz"
    chunks = []
    for i in range(0, len(pmc_list), 10):
        batch = ",".join(pmc_list[i:i + 10])
        u = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&retmode=xml&id={batch}"
        try:
            chunks.append(fetch(u, 45).decode("utf-8", errors="ignore"))
        except Exception as e:
            print(f"  batch {i} err: {e}")
        time.sleep(0.4)

    with gzip.open(xml_path, "wt", encoding="utf-8") as gz:
        gz.write("\n<!-- CHUNK -->\n".join(chunks))
    print(f"Saved {xml_path.name} ({xml_path.stat().st_size/1e6:.2f} MB)")

    # Scan articles & tables for trial-level etiology HRs
    trials = ["IMbrave150", "HIMALAYA", "CheckMate 9DW", "CheckMate-9DW", "CheckMate 459", "CheckMate-459",
              "ORIENT-32", "CARES-310", "RATIONALE-301", "COSMIC-312", "LEAP-002", "KEYNOTE-240",
              "KEYNOTE-394", "IMbrave050", "EMERALD-1", "LEAP-012", "KEYNOTE-937", "REFLECT"]
    meta = []
    hits = []
    for ch in chunks:
        for art_m in re.finditer(r"<article\b.*?</article>", ch, re.S):
            art = art_m.group(0)
            pmcid_m = re.search(r'<article-id pub-id-type="pmc[^"]*">([^<]+)</article-id>', art)
            pmid_m = re.search(r'<article-id pub-id-type="pmid">([^<]+)</article-id>', art)
            ti_m = re.search(r"<article-title[^>]*>(.*?)</article-title>", art, re.S)
            pmcid = pmcid_m.group(1) if pmcid_m else "?"
            pmid = pmid_m.group(1) if pmid_m else "?"
            ti = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", ti_m.group(1))).strip() if ti_m else "?"
            has_body = "<body" in art
            meta.append({"pmcid": pmcid, "pmid": pmid, "has_body": has_body, "title": ti[:130]})
            if not has_body:
                continue
            # Scan tables for etiology HRs
            for tw in re.findall(r"<table-wrap[^>]*>.*?</table-wrap>", art, re.S):
                tw_clean = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", tw))
                if any(k in tw_clean.lower() for k in ("non-viral", "nonviral", "hbv", "hcv", "viral")) and re.search(r"\b[01]\.\d{2}\b", tw_clean):
                    for tr in re.findall(r"<tr[^>]*>.*?</tr>", tw, re.S):
                        rc = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " | ", tr)).strip(" |")
                        if (any(tn.lower() in rc.lower() for tn in trials) or any(k in rc.lower() for k in ("non-viral", "nonviral", "hbv", "hcv", "viral", "uninfected", "alcohol", "nash", "masld"))) and re.search(r"\b[01]\.\d{2}\b", rc):
                            hits.append(f"[PMC{pmcid}|PMID:{pmid}|{ti[:55]}] TBL: {rc[:260]}")
            # Scan body sentences mentioning trial + non-viral/HBV + HR
            body_m = re.search(r"<body.*?</body>", art, re.S)
            if body_m:
                bc = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", body_m.group(0)))
                for s in re.split(r"(?<=\.)\s+", bc):
                    if any(k in s.lower() for k in ("non-viral", "nonviral", "hbv", "hcv", "viral")) and re.search(r"HR|hazard ratio", s, re.I) and re.search(r"\b[01]\.\d{2}\b", s):
                        if any(tn.lower() in s.lower() for tn in trials) or pmid in SEED_PMIDS:
                            hits.append(f"[PMC{pmcid}|PMID:{pmid}|{ti[:55]}] TXT: {s[:300]}")

    (OUT / "pmc_oa_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (OUT / "pmc_oa_etiology_hits.txt").write_text("\n".join(hits), encoding="utf-8")
    print(f"Articles parsed: {len(meta)} ({sum(m['has_body'] for m in meta)} with full <body>) | candidate lines: {len(hits)}")


if __name__ == "__main__":
    main()
