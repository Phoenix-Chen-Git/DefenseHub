# DefenseHub

**DefenseHub** is an end-to-end prokaryotic anti-phage and anti-plasmid defense discovery suite integrating **four complementary discovery engines**, **smart full-quality 3D structural validation**, **defense-island dark-matter detection**, **cohort-scale anti-plasmid matrices**, and a **pure-white 60 fps interactive genome track browser**.

## Architecture

```mermaid
flowchart LR
    FA["Genome FASTA<br/>(Complete or Multi-Contig)"] --> PREP["Stage 1: Prep<br/>Pyrodigal Unified ORFs + GFF3"]
    PREP --> DF["DefenseFinder v3<br/>HMM Systems + Solo Hits"]
    PREP --> GCLR["GeneCLR-DF<br/>Genomic-Context Contrastive LM"]
    PREP --> DP["DefensePredictor<br/>ESM2 + 5-Fold LightGBM"]
    PREP --> P5["ProstT5 AA->3Di + Foldseek<br/>vs DefenseStructDB v3 (4,331)"]
    DF --> INT["Stage 3: Lossless 4-Engine Integration<br/>Tiers 1-4 + Island Dark Matter + Track Browser"]
    GCLR --> INT
    DP --> INT
    P5 --> INT
    INT --> SMART{"Optional Stage 4<br/>--fold-mode smart (default)"}
    SMART -->|"DF/GeneCLR/DP hits missed by ProstT5"| MSA["MMseqs2-GPU MSA + Full ESMFold2 + 3D Foldseek"]
    SMART -->|"ProstT5 confirmed / --no-structure"| OUT["TSVs + Report + Interactive Browser + Cohort Atlas"]
    MSA --> OUT
```

## Highlights

- **Lossless 4-Engine Union**: Combines **DefenseFinder v3**, **GeneCLR-DF**, **DefensePredictor**, and whole-genome **ProstT5 (AA→3Di) + Foldseek** against **DefenseStructDB v3** (`4,331` curated structures across `504` systems / `1,174` subsystems, strictly separating `4,059` Defense and `272` Antidefense folds; `97–99%` coverage of DefenseFinder, CasFinder, PADLOC v2, NetFlax TA, TADB 3.0, and PHOLD AcrDB).
- **Defense-Island Dark Matter (`◇ IDM`)**: Automatically flags non-candidate ORFs embedded between defense loci or flanking known systems with sub-threshold structural similarity (`island_dark_matter.tsv`), without inflating Tier 1–4 counts.
- **Smart Full-Quality Folding (`--fold-mode smart`)**: Folds only candidates found by DF/GeneCLR/DP that ProstT5 missed—preserving uncompromised ESMFold2 quality for true `Putative_Novel_Fold` discovery while cutting GPU folding time by ~75%.
- **High-Throughput Multi-GPU Batch Mode (`defensehub batch`)**: Persistent GPU model loading + global exact-sequence ProstT5 deduplication across cohorts + unified searchable HTML cohort portal (`index.html` + one-click `view.sh`).
- **Anti-Plasmid Landscape Matrix (`defensehub matrix`)**: Generates publication-ready Red/Blue anti-plasmid matrices (high-res PNG, SVG, interactive click-to-track HTML, and Excel-ready UTF-8-BOM CSV).
- **Minimalist Pure-White Interactive Track Browser**: Zero-dependency offline HTML with 60 fps pan/zoom, synchronized `INTEGRATED`, `ORFs`, `DefenseFinder`, `GeneCLR` (line), `DefPred` (line), and `Foldseek` (`3D` + `[3Di]` + purple `[ADF]`) tracks, plus URL deep-linking (`?contig=...&start=...&end=...`).

## Installation

### 1. Create Conda environment & install package

```bash
conda env create -f environment.yml
conda activate defensehub
```

Or install into an existing Python >=3.9 environment:

```bash
pip install -e ".[all]"
```

### 2. Install pre-built DefenseStructDB v3 (~12 MB)

```bash
# From GitHub Release (or pass --from-file dist/defensehub-db-v3.tar.gz offline)
defensehub download-db --save-config
```

### 3. Verify environment & databases

```bash
defensehub doctor
```

## Quickstart

### Single genome (local, 4-engine fast mode without ESMFold2)

```bash
defensehub run-local genome.fna -o results/ --no-structure --gpus 0,1,2,3
./results/<sample>/view.sh 8765
```

### Single genome (with Smart ESMFold2 + 3D Foldseek)

```bash
defensehub run-local genome.fna -o results/ --fold-mode smart --gpus 0,1,2,3
```

### Multi-genome cohort / 96-well plate (local multi-GPU batch)

```bash
defensehub batch --genomes-dir ./genomes/ -o cohort_out/ --prefix my_cohort --gpus 0,1,2,3 --matrix
./cohort_out/view.sh 8766
```

Or pass a rich metadata manifest TSV (`sample_id`, `fasta`, plus optional `plate`, `well`, `species`, `genus`, `family`):

```bash
defensehub batch --manifest plate_manifest.tsv -o cohort_out/ --prefix bacteroidota --gpus 0,1,2,3 --matrix
```

### Slurm HPC cluster submission

```bash
defensehub submit ./genomes/ -o slurm_out/ --fold-mode smart --wait
defensehub status slurm_out/
```

### Anti-plasmid Red/Blue matrix from any completed cohort

```bash
defensehub matrix cohort_out/ --prefix my_cohort
```

## Configuration

DefenseHub resolves settings in clean priority order:
1. CLI flags / `--config <json>`
2. Environment variables (`DEFENSEHUB_CONFIG`, `DEFENSEHUB_DB_DIR`, `DEFENSEHUB_PROSTT5_MODEL_DIR`, `DEFENSEHUB_DF_MODELS_DIR`, `DEFENSEHUB_GENECLR_MODELS`, `DEFENSEHUB_ESMFOLD2_ROOT`, `DEFENSEHUB_FOLD_MODE`)
3. User config (`~/.config/defensehub/config.json`) — generate a starter template via `defensehub init-config`
4. Auto-detected executables on `PATH`

## Key Outputs

Per-strain (`<workdir>/integrated/`):
- `all_genes_integrated.tsv` — Every ORF with DefenseFinder, GeneCLR, DefensePredictor, ProstT5/Foldseek, tier, and `island_dark_matter` annotations
- `defense_genes_all_candidates.tsv` — Union of Tier 1–4 candidate genes (with protein sequences)
- `defense_systems_integrated.tsv` — Known systems & clustered novel candidate loci
- `island_dark_matter.tsv` — Non-candidate ORFs embedded in/flanking defense islands
- `defense_systems.gff3`, `defense_proteins.faa`, `defense_loci.fna`, `summary.json`, `report.md`
- `defense_browser.html` & `<workdir>/view.sh` — One-click interactive track browser

Cohort (`<cohort_out>/`):
- `<prefix>_strain_summary.tsv`, `<prefix>_system_matrix.tsv`, `<prefix>_all_systems.tsv`, `<prefix>_tier2_novel_loci.tsv`, `<prefix>_prostt5_rescues.tsv`
- `<prefix>_antiplasmid_matrix.{csv,html,png,svg}`
- `index.html` & `view.sh` — Unified searchable cohort portal linking all strain track browsers

## Testing

```bash
pytest -v tests/
```

## Support

If you find DefenseHub useful in your research, you can support the author on Afdian:
[https://afdian.com/a/handsomefish](https://afdian.com/a/handsomefish)

## License

MIT License — see [LICENSE](LICENSE).
