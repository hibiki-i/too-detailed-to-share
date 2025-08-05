# unicity.py
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import argparse
from tqdm_joblib import tqdm_joblib
import os
from typing import List, Dict, Set, Tuple


def parse_command_line():
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--n_seeds', type=int, default=10)
    parser.add_argument('--eps_list', type=int, nargs='*', default=[1, 2, 3, 4, 5, 6, 7, 8])
    parser.add_argument('--qi_list', type=str, nargs='*', default=['1min'])
    parser.add_argument('--n_sample', type=int, default=2500)
    parser.add_argument('--n_jobs', type=int, default=-1)

    args = parser.parse_args()

    return args


def build_indices(df: pd.DataFrame, qi_list: List[str], n_sample_requested: int) -> Tuple[np.ndarray, Dict[str, np.ndarray], List[Set[str]], int]:
    if df['actor_account_name'].dtype != 'category':
        df['actor_account_name'] = df['actor_account_name'].astype('category')
    df['actor_id'] = df['actor_account_name'].cat.codes

    events = (
        df.groupby(qi_list, sort=False)['actor_id']
          .agg(lambda s: set(s.to_numpy()))
          .reset_index(drop=False)
    )
    event_to_actors = events['actor_id'].tolist()

    trajectories = {}
    for event_idx, actors in enumerate(event_to_actors):
        for u in sorted(actors):
            trajectories.setdefault(u, []).append(event_idx)
    trajectories = {u: np.asarray(idx_list, dtype=np.int32) for u, idx_list in trajectories.items()}

    all_actors = np.array(list(trajectories.keys()), dtype=object)

    n_sample = len(all_actors) if (n_sample_requested == -1 or n_sample_requested > len(all_actors)) else n_sample_requested
    return all_actors, trajectories, event_to_actors, n_sample


def calculate_unicity(task: Tuple[int, int]) -> dict:
    seed, eps = task
    rng = np.random.default_rng(seed)

    sampled_actors = rng.choice(ALL_ACTORS, N_SAMPLE, replace=False)

    lengths = np.fromiter((len(TRAJECTORIES[u]) for u in sampled_actors), dtype=np.int32, count=N_SAMPLE)
    observation_len = np.minimum(eps, lengths)

    max_k = int(observation_len.max(initial=0))
    if max_k == 0:
        # no one has any trajectory points
        return {
            'unicity': 0.0,
            'epsilon': int(eps),
            'n_sample': int(N_SAMPLE),
            'qi_list': QI_LIST,
            'seed': int(seed),
        }
    
    observations = np.full((N_SAMPLE, max_k), -1, dtype=np.int32)
    for i, u in enumerate(sampled_actors):
        k = int(observation_len[i])
        if k == 0:
            continue
        trajectory = TRAJECTORIES[u]
        observations[i, :k] = rng.choice(trajectory, size=k, replace=False)

    unicity = 0
    for i, actor in enumerate(sampled_actors):
        k = int(observation_len[i])
        if k == 0:
            continue
        observation_ids = observations[i, :k]
        order = sorted(range(k), key=lambda j: len(EVENT_TO_ACTORS[observation_ids[j]]))  # for efficiency
        candidates = EVENT_TO_ACTORS[observation_ids[order[0]]].copy()
        for j in order[1:]:
            candidates &= EVENT_TO_ACTORS[observation_ids[j]]
            if not candidates:  # early stop if empty
                break
        if candidates == {actor}:
            unicity += 1

    unicity = unicity / N_SAMPLE
    return {
        'unicity': float(unicity),
        'epsilon': int(eps),
        'n_sample': int(N_SAMPLE),
        'qi_list': " ".join(QI_LIST),
        'seed': int(seed),
    }


def main():
    args = parse_command_line()

    print(f"Loading data from {args.data_path}...")
    df = pd.read_csv(args.data_path)

    if 'device_code' in args.qi_list or 'context_id' in args.qi_list:
        df.dropna(inplace=True, subset=args.qi_list)
    
    print("Data loaded successfully. Building indices...")
    global ALL_ACTORS, TRAJECTORIES, EVENT_TO_ACTORS, QI_LIST, N_SAMPLE
    QI_LIST = args.qi_list
    ALL_ACTORS, TRAJECTORIES, EVENT_TO_ACTORS, N_SAMPLE = build_indices(df, args.qi_list, args.n_sample)

    seeds = [100 * i for i in range(1, args.n_seeds + 1)]
    tasks = [(seed + j, eps) for seed in seeds for j, eps in enumerate(args.eps_list)]

    results = []
    with tqdm_joblib(desc="Unicity calculation", total=len(tasks)) as _:
        for out in Parallel(n_jobs=args.n_jobs, prefer="processes")(
            delayed(calculate_unicity)(task) for task in tasks
        ):
            results.append(out)

    final_results = pd.DataFrame(results)

    filename = os.path.splitext(os.path.basename(args.data_path))[0]
    save_dir = 'results'
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f'{filename}_{"_".join(args.qi_list)}.csv')
    final_results.to_csv(save_path, index=False)

    print(f'Results saved to {save_path}')


if __name__ == '__main__':
    main()