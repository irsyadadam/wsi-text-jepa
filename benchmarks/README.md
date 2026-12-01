# Benchmark folds and labels (placeholder)

Fill this folder from the two public benchmark repositories (GitHub `zylbuaa/PIBD` and `binging512/ICFNet`).
The code expects:

```
benchmarks/
  PIBD/
    splits/5foldcv/tcga_<cancer>/splits_<k>.csv        cancer in {blca, brca, coadread, hnsc, stad}, k in 0..4
    datasets_csv/metadata/tcga_<cancer>.csv            survival_months, censorship per case_id
  ICFNet/
    splits/5foldcv/tcga_<cancer>/splits_<k>.csv        cancer in {blca, brca, gbmlgg, luad, ucec}, k in 0..4
    datasets_csv_sig/labels/tcga_<cancer>_all_clean.csv
```

ICFNet ships its label files as `tcga_<cancer>_all_clean.csv.zip`; each zip contains another file that is a plain
CSV despite its `.zip` name. Extract the inner file and save it as `tcga_<cancer>_all_clean.csv`.
Split files are used verbatim (column `val` is the test fold).
