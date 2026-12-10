"""Discovery proteins that match the neighbourhood of a held-out PTM site.

A whole-protein relation misses a training protein that shares only the region around a held-out site
(a motif, a domain), which is how a site's context can leak. MMseqs2 aligns every WHOLE held-out protein
to every discovery protein (cutting windows out first truncates the alignments and inflates their
identity: 3,268 proteins flagged that way against 1,825 here), then the window is applied to the result.
An alignment counts at `--min-identity` percent identity over `--min-aligned` residues (Member 2's
local rule: 40% over 50). Two rules mark a discovery protein as related:

  window  a counted alignment comes within `--half-window` residues of a held-out site
  site    a counted alignment also lines up the site's own residue with the same residue in the match

Output: <corpus-dir>/site_window_relatives.parquet with one row per related discovery protein
(uniprot_id, window, site, window_sites, site_sites). Run:

    uv run python scripts/site_window_relatives.py --mmseqs <path to mmseqs(.bat)> --corpus-dir data/processed_v2
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HIT_COLUMNS = ["query", "target", "qstart", "qend", "evalue", "pident", "qaln", "taln"]


def aligned_residues_match(qaln: str, taln: str, qstart: int, site: int) -> bool:
    """True when the alignment pairs query position `site` (1-based, protein coordinates) with the
    same residue. `qstart` is the protein coordinate of the alignment's first query residue."""
    column = qstart
    for q_char, t_char in zip(qaln, taln, strict=True):
        if q_char == "-":
            continue
        if column == site:
            return q_char == t_char
        column += 1
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mmseqs", required=True, type=Path)
    parser.add_argument("--corpus-dir", required=True, type=Path)
    parser.add_argument("--half-window", type=int, default=30)
    parser.add_argument("--evalue", type=float, default=1e-3)
    parser.add_argument("--min-identity", type=float, default=40.0, help="percent identity of an alignment to count")
    parser.add_argument("--min-aligned", type=int, default=50, help="residues an alignment must span to count")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--work-dir", type=Path, help="MMseqs2 scratch (default: a temporary directory)")
    args = parser.parse_args()

    corpus = pd.read_parquet(args.corpus_dir / "corpus.parquet").set_index("uniprot_id")
    sites = pd.read_parquet(args.corpus_dir / "labels_stratified.parquet", columns=["uniprot_id", "position", "partition"])
    held_sites = sites[sites["partition"] == "held_out"]
    held_positions = {uid: np.sort(group["position"].unique()) for uid, group in held_sites.groupby("uniprot_id")}

    work = args.work_dir or Path(tempfile.mkdtemp(prefix="site_windows_"))
    work.mkdir(parents=True, exist_ok=True)
    with open(work / "query.fasta", "w") as query:
        query.writelines(f">{uid}\n{corpus.at[uid, 'sequence']}\n" for uid in held_positions)
    discovery = corpus[corpus["partition"].isin(["discovery_train", "discovery_val", "excluded"])]
    with open(work / "target.fasta", "w") as target:
        target.writelines(f">{uid}\n{sequence}\n" for uid, sequence in discovery["sequence"].items())

    hits_path = work / "hits.tsv"
    subprocess.run(  # noqa: S603 -- a binary the user chose, argv list
        [
            str(args.mmseqs), "easy-search", str(work / "query.fasta"), str(work / "target.fasta"), str(hits_path),
            str(work / "tmp"), "--threads", str(args.threads), "-e", str(args.evalue), "-s", "7.5",
            "--max-seqs", "20000", "--format-output", ",".join(HIT_COLUMNS),
        ],
        check=True,
    )  # fmt: skip
    hits = pd.read_csv(hits_path, sep="\t", names=HIT_COLUMNS)
    print(f"{len(hits):,} alignments at e-value <= {args.evalue:g} over {hits['target'].nunique():,} discovery proteins")
    hits = hits[(hits["pident"] >= args.min_identity) & (hits["qend"] - hits["qstart"] + 1 >= args.min_aligned)]
    print(f"{len(hits):,} alignments over {hits['target'].nunique():,} proteins at >= {args.min_identity:g}% identity, >= {args.min_aligned} residues")

    window_sites: dict[str, int] = {}
    site_sites: dict[str, int] = {}
    for hit in hits.itertuples():
        positions = held_positions[hit.query]
        near = positions[(positions >= hit.qstart - args.half_window) & (positions <= hit.qend + args.half_window)]
        if len(near) == 0:
            continue
        window_sites[hit.target] = window_sites.get(hit.target, 0) + len(near)
        inside = positions[(positions >= hit.qstart) & (positions <= hit.qend)]
        matched = sum(aligned_residues_match(hit.qaln, hit.taln, hit.qstart, int(pos)) for pos in inside)
        if matched:
            site_sites[hit.target] = site_sites.get(hit.target, 0) + matched

    related = pd.DataFrame({"uniprot_id": sorted(window_sites)})
    related["window_sites"] = related["uniprot_id"].map(window_sites)
    related["site_sites"] = related["uniprot_id"].map(site_sites).fillna(0).astype(int)
    related["window"] = True
    related["site"] = related["site_sites"] > 0
    related.to_parquet(args.corpus_dir / "site_window_relatives.parquet", index=False)
    print(f"window rule: {len(related):,} proteins; site rule: {int(related['site'].sum()):,} proteins")


if __name__ == "__main__":
    main()
