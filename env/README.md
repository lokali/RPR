# Environment

```bash
conda env create -f env/environment.yml
conda activate boltz-rpr
pip install -e boltz2_rpr      # the Boltz-2 fork carrying the method and the baselines
```

Alignment generation (DATA.md steps 20–21) needs a **separate** environment, because
ColabFold's MMseqs2 build conflicts with the training stack:

```bash
conda create -n cfsearch -c conda-forge -c bioconda colabfold mmseqs2
```

and a local ColabFold database (UniRef30 + envDB, 1.4 TB) built with
`colabfold/setup_databases.sh`. Skip both by downloading the released MSAs.

Hardware the paper used: 4 × NVIDIA A100-80GB per training run; one GPU per evaluation
job; 32 CPU cores and 200 GB RAM per alignment job (the MMseqs2 index is 278 GB and
should stay in page cache).
