# Too Detailed to Share?

This repository contains the code for the paper "Too Detailed to Share? Towards Risk-Based Privacy Protection of Fine-Grained Educational Data" by Ito H., Hsu C.-Y. and Ogata H., presented at the International Conference on Computers in Education (ICCE 2025).

- [Paper](https://researchmap.jp/hibiki.ito/published_papers/50830696?lang=en)
- [Slides](https://researchmap.jp/hibiki.ito/misc/51784849?lang=en)

## Reproduce the results

In the paper, we used two real-world private datasets and two public datasets. Here we show how to reproduce the results for the public dataset. The same code was used to produce the results for the private datasets.

1. Set up the environment.

```
poetry install
```

2. Download and pre-process the datasets.

```
poetry run python prepare_duolingo.py
poetry run python prepare_ednet.py
```

3. Estimate the re-identification risk through unicity.

```
poetry run python unicity.py --data_path data/ednet.csv --qi_list 1min --n_jobs -1
poetry run python unicity.py --data_path data/ednet.csv --qi_list 15min --n_jobs -1
poetry run python unicity.py --data_path data/ednet.csv --qi_list 1d --n_jobs -1
poetry run python unicity.py --data_path data/duolingo.csv --qi_list 1min --n_jobs -1
poetry run python unicity.py --data_path data/duolingo.csv --qi_list 15min --n_jobs -1
poetry run python unicity.py --data_path data/duolingo.csv --qi_list 1d --n_jobs -1
```

4. Show the plots in `plot.ipynb`.

To include other quasi-identifiers, list them to the argument `--qi_list`. For example, if `1min` and `learning_language` are the quasi-identifiers of the Duolingo dataset, run the following:

```
poetry run python unicity.py --data_path data/duolingo.csv --qi_list 1min learning_language --n_jobs -1
```
