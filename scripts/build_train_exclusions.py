"""Builds <corpus-dir>/train_exclusions.parquet: the discovery proteins to leave out of training so a
held-out PTM site's context is not seen. One row per flagged protein, one boolean column per rule:

  partner_related  on Member 2's list (excluded.parquet, reason "related to an N1 holdout protein"; a
                   copy of their build-time exclusion ledger, whole-protein and domain-level matches)
  site_window      a counted alignment near a held-out site (scripts/site_window_relatives.py)

The loader (`train_exclusions` in the training config) drops a protein flagged by any rule it is given,
from training only. Run:

    uv run python scripts/build_train_exclusions.py --corpus-dir data/processed_v2 --partner-excluded <excluded.parquet>
"""

import argparse
from pathlib import Path

import pandas as pd

PARTNER_REASON = "related to an N1 holdout protein"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus-dir", required=True, type=Path)
    parser.add_argument("--partner-excluded", required=True, type=Path, help="Member 2's excluded.parquet (accession, reason, ...)")
    args = parser.parse_args()

    corpus = pd.read_parquet(args.corpus_dir / "corpus.parquet", columns=["uniprot_id", "partition"])
    discovery = set(corpus.loc[corpus["partition"].isin(["discovery_train", "discovery_val"]), "uniprot_id"])
    partner = pd.read_parquet(args.partner_excluded, columns=["accession", "reason"])
    partner_ids = set(partner.loc[partner["reason"] == PARTNER_REASON, "accession"])
    window_ids = set(pd.read_parquet(args.corpus_dir / "site_window_relatives.parquet")["uniprot_id"])

    ledger = pd.DataFrame({"uniprot_id": sorted((partner_ids | window_ids) & discovery)})
    ledger["partner_related"] = ledger["uniprot_id"].isin(partner_ids)
    ledger["site_window"] = ledger["uniprot_id"].isin(window_ids)
    ledger.to_parquet(args.corpus_dir / "train_exclusions.parquet", index=False)
    print(
        f"{len(ledger):,} proteins flagged: {int(ledger['partner_related'].sum()):,} partner_related, "
        f"{int(ledger['site_window'].sum()):,} site_window, "
        f"{int((ledger['partner_related'] & ledger['site_window']).sum()):,} both"
    )


if __name__ == "__main__":
    main()
