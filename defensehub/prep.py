"""Stage 1: unified Pyrodigal ORF calling -> proteins.faa, orfs.tsv, genome.gff."""
import gzip
import re
from pathlib import Path

import pyrodigal


def read_fasta(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    name, parts = None, []
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(parts).upper()
                name, parts = line[1:].split()[0], []
            elif name is not None:
                parts.append(line.strip())
    if name is not None:
        yield name, "".join(parts).upper()


def run_prep(genome, outdir):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    contigs = list(read_fasta(genome))
    if not contigs:
        raise ValueError(f"No sequences in {genome}")
    names = [n for n, _ in contigs]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate contig names in input FASTA")
    total = sum(len(s) for _, s in contigs)
    if total >= 100_000:
        finder = pyrodigal.GeneFinder(meta=False)
        finder.train(*[s.encode() for _, s in contigs])
        mode = "single (trained on all contigs)"
    else:
        finder = pyrodigal.GeneFinder(meta=True)
        mode = "meta"

    n_genes = 0
    with open(out / "proteins.faa", "w") as faa, open(out / "orfs.tsv", "w") as tsv, \
            open(out / "genome.gff", "w") as gff:
        tsv.write("gene_id\tcontig\tidx\tstart\tend\tstrand\taa_len\tpartial\tsequence\n")
        gff.write("##gff-version 3\n")
        for n, s in contigs:
            gff.write(f"##sequence-region {n} 1 {len(s)}\n")
        for n, s in contigs:
            genes = finder.find_genes(s.encode())
            for i, g in enumerate(genes, start=1):
                gid = f"{n}_{i}"
                prot = g.translate(include_stop=False).rstrip("*")
                if not prot:
                    continue
                strand = "+" if g.strand == 1 else "-"
                partial = int(g.partial_begin or g.partial_end)
                faa.write(f">{gid}\n{prot}\n")
                tsv.write(f"{gid}\t{n}\t{i}\t{g.begin}\t{g.end}\t{strand}\t{len(prot)}\t{partial}\t{prot}\n")
                gff.write(f"{n}\tPyrodigal\tCDS\t{g.begin}\t{g.end}\t.\t{strand}\t0\tID={gid};locus_tag={gid}\n")
                n_genes += 1
        gff.write("##FASTA\n")
        for n, s in contigs:
            gff.write(f">{n}\n")
            for j in range(0, len(s), 80):
                gff.write(s[j:j + 80] + "\n")
    (out / "prep.done").write_text(f"contigs={len(contigs)}\ngenes={n_genes}\nmode={mode}\n")
    return n_genes
