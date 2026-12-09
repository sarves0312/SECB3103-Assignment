import json
import os
from src.alignment import build_msa, conservation_score, per_column_conservation, sp_score
from src.data_fetcher import TARGET_SPECIES, collect_assignment_dataset
from src.network import generate_network, get_centralities

SEED_PROTEIN = "PCNA"  # <-- Change to match the last digit of your matric number!


def main():
    dataset = collect_assignment_dataset(SEED_PROTEIN, data_dir="data", max_partners=20)
    proteins = dataset["metadata"]["proteins"]
    families = dataset["families"]

    msa_results = {}
    summary_rows = []

    for protein in proteins:
        species_map = families[protein]
        seqs = [info["sequence"] for info in species_map.values()]
        species_names = [TARGET_SPECIES[int(tax_id)] for tax_id in species_map.keys()]

        msa = build_msa(seqs)
        score_sp = sp_score(msa)
        cons_score = conservation_score(msa)
        col_cons = per_column_conservation(msa)

        msa_results[protein] = {
            "species": species_names,
            "alignment": msa,
            "sp_score": score_sp,
            "conservation_score": cons_score,
            "per_column_conservation": col_cons,
        }
        summary_rows.append({
            "Protein": protein,
            "Num_Species": len(seqs),
            "Alignment_Length": len(msa[0]) if msa else 0,
            "SP_Score": score_sp,
            "Conservation": cons_score,
        })

    graph = generate_network(dataset["network_df"], nodes=proteins)
    cent_df = get_centralities(graph)

    import pandas as pd
    cons_df = pd.DataFrame(summary_rows)
    merged_df = cent_df.merge(cons_df, on="Protein", how="left")
    merged_df.to_csv(os.path.join("data", "metrics_summary.csv"), index=False)

    with open(os.path.join("data", "msa_results.json"), "w", encoding="utf-8") as f:
        json.dump(msa_results, f, indent=2)

    print("Done! Saved dataset, alignments, and metrics to ./data/")


if __name__ == "__main__":
    main()