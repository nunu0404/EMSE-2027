# Reader ratings of the benchmarks

The ratings of Buse and Weimer, Dorn, and Scalabrino et al. are not part of this package. We found no licence or terms of use for them,
neither on the page that hosts the archives (https://dibt.unimol.it/report/readability/) nor in the archives. The scripts here
rebuild the values from those archives.

`bash benchmarks/fetch_benchmarks.sh` runs all steps. For the ratings alone, with the three archives in `benchmarks/downloads/`:

```
python3 benchmark_ratings/ratings.py build benchmarks/downloads benchmarks/snippet_locator.csv benchmarks/ratings.csv
python3 benchmark_ratings/ratings.py restore . benchmarks/ratings.csv     # after unpack_large_files.py
```

`build` writes one row per snippet. `restore` replaces the references in the files listed in `RESTORE_RATINGS.csv` and checks the
SHA-256 of each restored file. The docstring of `ratings.py` explains the references.

## From the archives to the values

| Benchmark | Archive, file | Column of snippet file *k* (counted from 0) |
|---|---|---|
| Buse and Weimer, Java | `DatasetBW.zip`, `oracle.csv` | *k* + 1 (two leading columns, files start at 1) |
| Scalabrino et al., Java | `Dataset.zip`, `Dataset/scores.csv` | *k* (one leading column and a header row, files start at 1) |
| Dorn, Java | `DatasetDorn.zip`, `dataset/scores/java.csv` | *k* − 100 (column 0 is the reader number, files start at 101) |
| Dorn, Python and CUDA | `DatasetDorn.zip`, `dataset/scores/{python,cuda}.csv` | *k* + 1 (column 0 is the reader number, files start at 0) |

1. The mean rating of a snippet is the mean of the numeric cells of its column; blank cells are skipped.
2. The standardised score is (mean − pool mean) / pool standard deviation (divisor *n*). The pool is the set of the study's Java
   snippets of the same benchmark (Buse and Weimer 99, Dorn 90, Scalabrino et al. 124); for Python and CUDA it is all 360
   snippets of Dorn. The snippet tables also hold the score within benchmark and language.
3. The preferred snippet of a pair is the one with the higher standardised score; the score difference gives the stratum.

An earlier mapping read the Dorn Java ratings from the column of the preceding snippet (`labels_dorn_corrected/README.md`). Files
that document the correction hold both versions, so `ratings.py` computes both. In the earlier mapping the value of file 101
(3.6667) matches no rating column and is a constant in the script.
