# TRI ARM NLP - XML Parser for Open-i Indiana Chest X-ray Dataset
import os
import xml.etree.ElementTree as ET
import pandas as pd
from tqdm import tqdm

DATASET_DIR = r"E:\SREC HACK\DATASET"
OUTPUT_CSV  = r"E:\SREC HACK\reports.csv"

def parse_xml(filepath: str) -> dict:
    try:
        tree = ET.parse(filepath)
        root = tree.getroot()

        # IDs
        uid     = root.findtext("uId[@id]")
        uid     = root.find("uId").get("id") if root.find("uId") is not None else ""
        pmc_id  = root.find("pmcId").get("id") if root.find("pmcId") is not None else ""

        # Abstract sections
        abstract = root.findall(".//AbstractText")
        sections = {a.get("Label", "").upper(): (a.text or "").strip() for a in abstract}

        findings   = sections.get("FINDINGS", "")
        impression = sections.get("IMPRESSION", "")
        indication = sections.get("INDICATION", "")
        comparison = sections.get("COMPARISON", "")

        # MeSH tags
        mesh_major = [m.text for m in root.findall(".//MeSH/major") if m.text]
        mesh_auto  = [m.text for m in root.findall(".//MeSH/automatic") if m.text]

        return {
            "uid":        uid,
            "pmc_id":     pmc_id,
            "indication": indication,
            "comparison": comparison,
            "findings":   findings,
            "impression": impression,
            "mesh_major": "|".join(mesh_major),
            "mesh_auto":  "|".join(mesh_auto),
        }

    except Exception as e:
        return None

def parse_all():
    xml_files = [f for f in os.listdir(DATASET_DIR) if f.endswith(".xml")]
    print(f"[TRI ARM NLP] Found {len(xml_files)} XML files")

    records = []
    failed  = 0

    for fname in tqdm(xml_files, desc="Parsing XMLs"):
        path   = os.path.join(DATASET_DIR, fname)
        record = parse_xml(path)
        if record:
            record["filename"] = fname
            records.append(record)
        else:
            failed += 1

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"[TRI ARM NLP] Parsed: {len(records)} | Failed: {failed}")
    print(f"[TRI ARM NLP] Saved to {OUTPUT_CSV}")
    print(f"\nSample:\n{df[['uid','findings','impression']].head(3)}")
    print(f"\nColumn list: {list(df.columns)}")
    return df

if __name__ == "__main__":
    parse_all()