"""Shared PubMed abstract loader for Article 13 (reads frozen XML in 01_raw_data/literature)."""
import gzip
import re
import xml.etree.ElementTree as ET
from pathlib import Path

LIT = Path(__file__).resolve().parents[1] / "01_raw_data" / "literature"


def load_abstracts():
    arts = {}
    for fn in ("pubmed_trial_abstracts.xml.gz", "pubmed_extra_abstracts.xml.gz", "pubmed_refs_abstracts.xml.gz"):
        p = LIT / fn
        if not p.exists():
            continue
        raw = gzip.open(p, "rt", encoding="utf-8").read()
        for chunk in raw.split("<!-- CHUNK -->"):
            chunk = re.sub(r"<\?xml[^>]*\?>", "", chunk.strip())
            chunk = re.sub(r"<!DOCTYPE[^>]*>", "", chunk)
            if not chunk:
                continue
            root = ET.fromstring(chunk)
            for a in root.findall(".//PubmedArticle"):
                pmid = a.findtext(".//MedlineCitation/PMID")
                title = "".join(a.find(".//ArticleTitle").itertext()).strip()
                ab = " ".join("".join(x.itertext()) for x in a.findall(".//Abstract/AbstractText"))
                arts[pmid] = {"title": title, "abstract": re.sub(r"\s+", " ", ab).strip(),
                              "journal": a.findtext(".//Journal/ISOAbbreviation") or "",
                              "year": a.findtext(".//JournalIssue/PubDate/Year") or (a.findtext(".//JournalIssue/PubDate/MedlineDate") or "")[:4]}
    return arts
