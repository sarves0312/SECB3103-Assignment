import json
import os
import time
from datetime import datetime
import pandas as pd
import requests

STRING_BASE = "https://string-db.org/api/json"
UNIPROT_SEARCH = "https://rest.uniprot.org/uniprotkb/search"

TARGET_SPECIES = {
    9606: "Human",
    10090: "Mouse",
    10116: "Rat",
    9913: "Bovine",
    9031: "Chicken",
    8364: "African clawed frog",
    7955: "Zebrafish",
    7227: "Fruit fly",
}


def retrieve_ppi_string(target_protein: str, score_threshold: float = 0.7, limit: int = 100) -> pd.DataFrame:
    params = {
        "identifiers": target_protein,
        "species": 9606,
        "required_score": int(score_threshold * 1000),
        "limit": limit,
        "caller_identity": "secb3103_conservation_app",
    }
    resp = requests.get(f"{STRING_BASE}/interaction_partners", params=params, timeout=30)
    resp.raise_for_status()
    time.sleep(1)

    data = resp.json()
    if not isinstance(data, list) or len(data) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    if "score" not in df.columns:
        return pd.DataFrame()

    df = df[df["score"] >= score_threshold].copy()
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    return df


def _extract_gene_names(entry: dict) -> list[str]:
    names = []
    for g in entry.get("genes", []):
        gname = g.get("geneName", {}).get("value")
        if gname:
            names.append(gname.upper())
        for syn in g.get("synonyms", []):
            val = syn.get("value")
            if val:
                names.append(val.upper())
    return names


def _fetch_reviewed_species_sequences(gene_symbol: str) -> dict:
    """Returns {tax_id: {"accession": ..., "gene": ..., "sequence": ...}} for matching reviewed entries."""
    query = f"(gene:{gene_symbol}) AND (reviewed:true)"
    params = {
        "query": query,
        "format": "json",
        "size": 100,
        "fields": "accession,organism_id,gene_primary,gene_synonym,sequence",
    }
    resp = requests.get(UNIPROT_SEARCH, params=params, timeout=30)
    resp.raise_for_status()
    time.sleep(0.5)

    results = resp.json().get("results", [])
    by_species = {}
    gene_upper = gene_symbol.upper()

    for entry in results:
        tax_id = entry.get("organism", {}).get("taxonId")
        if tax_id not in TARGET_SPECIES or tax_id in by_species:
            continue

        seq = entry.get("sequence", {}).get("value", "")
        if not seq:
            continue

        genes = entry.get("genes", [])
        primary = genes[0].get("geneName", {}).get("value", "") if genes else ""
        all_names = _extract_gene_names(entry)

        if gene_upper == primary.upper() or gene_upper in all_names:
            by_species[tax_id] = {
                "accession": entry.get("primaryAccession", ""),
                "gene": primary or gene_symbol,
                "sequence": seq,
            }

    return by_species


def collect_assignment_dataset(seed_protein: str, data_dir: str = "data", max_partners: int = 20) -> dict:
    os.makedirs(data_dir, exist_ok=True)
    print(f"[1/4] Fetching STRING partners for seed: {seed_protein}...")
    partners_df = retrieve_ppi_string(seed_protein, score_threshold=0.7, limit=100)
    print(f"      Found {len(partners_df)} STRING partners with score >= 0.7.")

    selected_proteins = []
    families = {}

    seed_seqs = _fetch_reviewed_species_sequences(seed_protein)
    human_seed = seed_seqs.get(9606, {}).get("sequence", "")
    if not human_seed or len(human_seed) > 1000 or len(seed_seqs) < 3:
        raise ValueError(
            f"Seed {seed_protein} failed filter: human_len={len(human_seed)}, species_count={len(seed_seqs)}"
        )

    selected_proteins.append(seed_protein)
    families[seed_protein] = seed_seqs
    print(f"[2/4] Kept seed {seed_protein} ({len(seed_seqs)} species, human len {len(human_seed)}).")

    for _, row in partners_df.iterrows():
        if len(selected_proteins) >= max_partners + 1:
            break
        cand = row.get("preferredName_B")
        if not cand or cand in selected_proteins:
            continue

        species_seqs = _fetch_reviewed_species_sequences(cand)
        human_seq = species_seqs.get(9606, {}).get("sequence", "")
        if human_seq and len(human_seq) <= 1000 and len(species_seqs) >= 3:
            selected_proteins.append(cand)
            families[cand] = species_seqs
            print(f"      Kept ({len(selected_proteins)-1}/{max_partners}): {cand} ({len(species_seqs)} species)")
        else:
            print(f"      Skipped {cand} (species={len(species_seqs)}, human_len={len(human_seq)})")

    print(f"[3/4] Fetching sub-network for {len(selected_proteins)} proteins...")
    net_params = {
        "identifiers": "%0d".join(selected_proteins),
        "species": 9606,
        "required_score": 700,
        "caller_identity": "secb3103_conservation_app",
    }
    net_resp = requests.get(f"{STRING_BASE}/network", params=net_params, timeout=30)
    net_resp.raise_for_status()
    time.sleep(1)
    net_json = net_resp.json()
    network_df = pd.DataFrame(net_json) if isinstance(net_json, list) else pd.DataFrame()

    meta = {
        "seed_protein": seed_protein,
        "proteins": selected_proteins,
        "retrieved_at": datetime.now().isoformat(timespec="seconds"),
    }

    partners_df.to_csv(os.path.join(data_dir, "seed_partners.csv"), index=False)
    network_df.to_csv(os.path.join(data_dir, "subnetwork_edges.csv"), index=False)
    with open(os.path.join(data_dir, "families.json"), "w", encoding="utf-8") as f:
        json.dump(families, f, indent=2)
    with open(os.path.join(data_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("[4/4] Saved cached files to data/.")
    return {
        "metadata": meta,
        "partners_df": partners_df,
        "network_df": network_df,
        "families": families,
    }


def load_cached_dataset(data_dir: str = "data") -> dict:
    with open(os.path.join(data_dir, "metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(data_dir, "families.json"), "r", encoding="utf-8") as f:
        families = json.load(f)
    partners_path = os.path.join(data_dir, "seed_partners.csv")
    network_path = os.path.join(data_dir, "subnetwork_edges.csv")
    partners_df = pd.read_csv(partners_path) if os.path.exists(partners_path) else pd.DataFrame()
    network_df = pd.read_csv(network_path) if os.path.exists(network_path) else pd.DataFrame()
    return {
        "metadata": meta,
        "partners_df": partners_df,
        "network_df": network_df,
        "families": families,
    }