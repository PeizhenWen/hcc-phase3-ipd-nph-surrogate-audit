#!/usr/bin/env python3
"""Stage 1 public-data acquisition for the Phase III HCC surrogate audit.

Downloads (all instant-open, sanctioned endpoints only):
1. EU EMA EPAR medicines report (JSON + XLSX) and post-authorisation report (JSON).
2. ESMO-MCBS official scorecard JSON (solid tumours).
3. openFDA Drugs@FDA application records and openFDA structured product labels for HCC agents.
4. ClinicalTrials.gov v2 record for the historical adjuvant anchor STORM (NCT00692770).
5. PubMed E-utilities: title-anchored searches for the primary publication and latest
   update of each landmark HCC RCT; abstracts saved as XML for verbatim metric extraction.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "_WORK" / "01_raw_data"
PRI = RAW / "primary"
VAL = RAW / "validation"
LIT = RAW / "literature"
for d in (PRI, VAL, LIT):
    d.mkdir(parents=True, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (H02 academic research)"}


def fetch(url: str, timeout: int = 120, retries: int = 3) -> bytes:
    err = None
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"fetch failed {url}: {err}")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# Title-anchored PubMed queries (primary report and most recent update of each trial)
PUBMED_QUERIES = {
    "IMbrave150_primary": '"Atezolizumab plus Bevacizumab in Unresectable Hepatocellular Carcinoma"[ti]',
    "IMbrave150_update": 'IMbrave150[tiab] AND "updated efficacy"[tiab]',
    "HIMALAYA_primary": '"Tremelimumab plus Durvalumab in Unresectable Hepatocellular Carcinoma"[ti]',
    "HIMALAYA_update": 'HIMALAYA[tiab] AND tremelimumab[tiab] AND (four-year[tiab] OR "4-year"[tiab] OR five-year[tiab] OR "5-year"[tiab])',
    "CheckMate9DW_primary": '"CheckMate 9DW"[tiab] AND nivolumab[tiab] AND ipilimumab[tiab]',
    "CheckMate459_primary": '"CheckMate 459"[tiab] AND nivolumab[tiab] AND sorafenib[tiab]',
    "ORIENT32_primary": 'sintilimab[ti] AND IBI305[tiab] AND sorafenib[tiab]',
    "CARES310_primary": 'camrelizumab[ti] AND rivoceranib[ti] AND sorafenib[ti]',
    "RATIONALE301_primary": 'tislelizumab[ti] AND sorafenib[ti] AND hepatocellular[ti]',
    "COSMIC312_primary": 'cabozantinib[ti] AND atezolizumab[ti] AND sorafenib[ti]',
    "LEAP002_primary": 'LEAP-002[tiab] AND lenvatinib[tiab] AND pembrolizumab[tiab]',
    "REFLECT_primary": '"Lenvatinib versus sorafenib in first-line treatment of patients with unresectable hepatocellular carcinoma"[ti]',
    "EMERALD1_primary": 'EMERALD-1[tiab] AND durvalumab[tiab] AND chemoembolisation[tiab]',
    "LEAP012_primary": 'LEAP-012[tiab] AND lenvatinib[tiab] AND chemoembolisation[tiab]',
    "IMbrave050_primary": 'IMbrave050[tiab] AND atezolizumab[tiab] AND "active surveillance"[tiab]',
    "KEYNOTE937_primary": 'KEYNOTE-937[tiab]',
    "STORM_primary": 'STORM[tiab] AND "adjuvant sorafenib"[tiab] AND resection[tiab]',
    "KEYNOTE240_primary": 'KEYNOTE-240[tiab] AND pembrolizumab[tiab]',
    "KEYNOTE394_primary": 'KEYNOTE-394[tiab] AND pembrolizumab[tiab]',
    "CELESTIAL_primary": '"Cabozantinib in Patients with Advanced and Progressing Hepatocellular Carcinoma"[ti]',
    "RESORCE_primary": 'RESORCE[tiab] AND regorafenib[tiab] AND "randomised, double-blind"[tiab]',
    "REACH2_primary": 'REACH-2[tiab] AND ramucirumab[tiab] AND alpha-fetoprotein[tiab]',
    "EMERALD2_any": 'EMERALD-2[tiab] AND durvalumab[tiab]',
    "CheckMate9DX_any": '"CheckMate 9DX"[tiab]',
}


# Explicit PMIDs (primary reports / updates not retrieved by the title queries, etiology analyses)
EXTRA_PMIDS = ["32402160", "38319892", "29972759", "29433850", "30665869", "33762733", "34173317",
               "40486134", "37901200", "28434648", "29875066", "33001135", "41308676", "37499670",
               "38364832", "41580093", "40222621", "26361969", "40349714"]
EXTRA_QUERIES = {
    "KEYNOTE394_title": '"Pembrolizumab Versus Placebo as Second-Line Therapy in Patients From Asia"[ti]',
    "etiology_meta": '(hepatocellular[ti]) AND (immunotherapy[ti] OR "immune checkpoint"[ti]) AND (aetiology[ti] OR etiology[ti] OR viral[ti] OR "non-viral"[ti]) AND meta-analysis[pt]',
}


def pubmed_extra():
    ids = list(EXTRA_PMIDS)
    found = {}
    for k, q in EXTRA_QUERIES.items():
        u = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&retmax=15&sort=relevance&term="
             + urllib.parse.quote(q))
        found[k] = json.loads(fetch(u, 30).decode())["esearchresult"]["idlist"]
        ids.extend(found[k])
        time.sleep(0.4)
    ids = sorted(set(ids))
    xml = fetch("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&retmode=xml&id=" + ",".join(ids), 90).decode("utf-8")
    with gzip.open(LIT / "pubmed_extra_abstracts.xml.gz", "wt", encoding="utf-8") as gz:
        gz.write(xml)
    (LIT / "pubmed_extra_queries.json").write_text(json.dumps({"explicit": EXTRA_PMIDS, "queries": EXTRA_QUERIES, "found": found}, indent=2), encoding="utf-8")
    print(f"  PubMed extra: {len(ids)} PMIDs")


def pubmed_block():
    out = {}
    all_ids = []
    for key, q in PUBMED_QUERIES.items():
        u = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&retmax=12&sort=relevance&term="
             + urllib.parse.quote(q))
        try:
            ids = json.loads(fetch(u, 30).decode())["esearchresult"]["idlist"]
        except Exception as e:  # noqa: BLE001
            ids = []
            print("  esearch fail", key, e)
        out[key] = {"query": q, "pmids": ids}
        all_ids.extend(ids)
        time.sleep(0.4)
    all_ids = sorted(set(all_ids))
    (LIT / "pubmed_trial_queries.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    xml_parts = []
    for i in range(0, len(all_ids), 50):
        chunk = ",".join(all_ids[i:i + 50])
        xml_parts.append(fetch("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&retmode=xml&id=" + chunk, 60).decode("utf-8"))
        time.sleep(0.4)
    with gzip.open(LIT / "pubmed_trial_abstracts.xml.gz", "wt", encoding="utf-8") as gz:
        gz.write("\n<!-- CHUNK -->\n".join(xml_parts))
    print(f"  PubMed: {len(all_ids)} unique PMIDs fetched")


def main():
    t0 = time.time()
    # 1. EMA
    ema_x = VAL / "ema_epar_medicines_report.xlsx"
    if not ema_x.exists():
        ema_x.write_bytes(fetch("https://www.ema.europa.eu/en/documents/report/medicines-output-medicines-report_en.xlsx"))
    ema_j = VAL / "ema_epar_medicines_report.json.gz"
    if not ema_j.exists():
        with gzip.open(ema_j, "wb") as gz:
            gz.write(fetch("https://www.ema.europa.eu/en/documents/report/medicines-output-medicines_json-report_en.json"))
    ema_pa = VAL / "ema_epar_post_auth_report.json.gz"
    if not ema_pa.exists():
        try:
            with gzip.open(ema_pa, "wb") as gz:
                gz.write(fetch("https://www.ema.europa.eu/en/documents/report/medicines-output-post_authorisation_json-report_en.json"))
        except Exception as e:  # noqa: BLE001
            print("  EMA post-auth unavailable", e)
    print("  EMA done")
    # 2. ESMO-MCBS
    esmo = VAL / "esmo_mcbs_scorecards_official.json"
    if not esmo.exists():
        esmo.write_bytes(fetch("https://dam.esmo.org/raw/upload/v1796894251/untitled_content_item_66b19ca.json"))
    print("  ESMO done")
    # 3. openFDA
    agents = ["SORAFENIB", "LENVATINIB", "REGORAFENIB", "CABOZANTINIB", "RAMUCIRUMAB", "NIVOLUMAB", "IPILIMUMAB",
              "PEMBROLIZUMAB", "ATEZOLIZUMAB", "BEVACIZUMAB", "DURVALUMAB", "TREMELIMUMAB", "TISLELIZUMAB",
              "CAMRELIZUMAB", "RIVOCERANIB", "SINTILIMAB"]
    daf_p = VAL / "openfda_drugsfda_hcc_agents_full.json.gz"
    lab_p = VAL / "openfda_labels_hcc_agents.json.gz"
    if not daf_p.exists() or not lab_p.exists():
        daf, lab = {}, {}
        for a in agents:
            for kind, store, url in (
                ("daf", daf, f'https://api.fda.gov/drug/drugsfda.json?search=products.active_ingredients.name:"{a}"&limit=20'),
                ("lab", lab, f'https://api.fda.gov/drug/label.json?search=openfda.generic_name:"{a}"&limit=5'),
            ):
                try:
                    store[a] = json.loads(fetch(url, 45, 2).decode()).get("results", [])
                except Exception as e:  # noqa: BLE001
                    store[a] = []
                    print("  openFDA none", kind, a, str(e)[:60])
                time.sleep(0.25)
        with gzip.open(daf_p, "wt", encoding="utf-8") as gz:
            json.dump(daf, gz)
        with gzip.open(lab_p, "wt", encoding="utf-8") as gz:
            json.dump(lab, gz)
    print("  openFDA done")
    # 4. STORM CT.gov
    storm = PRI / "ctgov_storm_NCT00692770.json"
    if not storm.exists():
        storm.write_bytes(fetch("https://clinicaltrials.gov/api/v2/studies/NCT00692770"))
    # 5. PubMed
    if not (LIT / "pubmed_trial_abstracts.xml.gz").exists():
        pubmed_block()
    if not (LIT / "pubmed_extra_abstracts.xml.gz").exists():
        pubmed_extra()

    # Manifest (all files under 01_raw_data)
    files = []
    for p in sorted(RAW.rglob("*")):
        if p.is_file() and p.name not in ("DATA_MANIFEST.json", "SHA256SUMS.txt") and not p.name.startswith("."):
            files.append({"relative_path": str(p.relative_to(RAW)), "bytes": p.stat().st_size, "sha256": sha256(p)})
    (RAW / "DATA_MANIFEST.json").write_text(json.dumps({
        "topic_id": "H02", "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(files), "total_mb": round(sum(f["bytes"] for f in files) / 1e6, 3), "files": files,
        "sources": {
            "ctgov": "https://clinicaltrials.gov/api/v2/studies",
            "ema": "https://www.ema.europa.eu/en/medicines/download-medicine-data",
            "esmo": "https://www.esmo.org/guidelines/esmo-mcbs/esmo-mcbs-for-solid-tumours/esmo-mcbs-scorecards",
            "openfda": "https://api.fda.gov/drug/drugsfda.json ; https://api.fda.gov/drug/label.json",
            "pubmed": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/",
        }}, indent=2), encoding="utf-8")
    (RAW / "SHA256SUMS.txt").write_text("".join(f"{f['sha256']}  {f['relative_path']}\n" for f in files), encoding="utf-8")
    print(f"=== done {time.time()-t0:.0f}s; {len(files)} files ===")


if __name__ == "__main__":
    main()
