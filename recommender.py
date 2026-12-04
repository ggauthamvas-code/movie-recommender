"""MovieLens 20M recommender — stateful class, UI-agnostic."""
import os, pickle, time
import numpy as np
import pandas as pd
from collections import Counter
from scipy.sparse import csr_matrix, load_npz, save_npz
from sklearn.preprocessing import normalize

MIN_MOVIE_RATINGS   = 200
TOP_N               = 10
GENRE_PER_GENRE     = 10
GENRE_SEED_COUNT    = 3
GENRE_RELAXED_FLOOR = 20

CACHE_MATRIX = 'item_matrix_20m.npz'
CACHE_META   = 'item_meta_20m.pkl'


def _find_csv(name, roots=('/kaggle/input', 'ml-20m', 'data', '.')):
    for root in roots:
        if not os.path.exists(root):
            continue
        for dirpath, _, files in os.walk(root):
            if name in files:
                return os.path.join(dirpath, name)
    return None


def _download_ml20m():
    import urllib.request, zipfile
    url = 'https://files.grouplens.org/datasets/movielens/ml-20m.zip'
    print('Downloading ml-20m (~200 MB)...')
    urllib.request.urlretrieve(url, 'ml-20m.zip')
    with zipfile.ZipFile('ml-20m.zip') as z:
        z.extractall('.')
    print('Done.')


class Recommender:
    def __init__(self):
        if _find_csv('ratings.csv') is None:
            _download_ml20m()

        self.movies = pd.read_csv(_find_csv('movies.csv'))
        self.movies_by_id = self.movies.set_index('movieId')
        self.known_genres = sorted({
            g for s in self.movies['genres'] for g in s.split('|')
            if g != '(no genres listed)'
        })
        self._load_or_build()

        pop_genres_sets = [set(g.split('|')) for g in self.pop_movies['genres']]
        self.genre_mask = {g: np.array([g in s for s in pop_genres_sets], dtype=bool)
                           for g in self.known_genres}

    # ---------------- data ----------------
    def _load_or_build(self):
        if os.path.exists(CACHE_MATRIX) and os.path.exists(CACHE_META):
            self.X = load_npz(CACHE_MATRIX).tocsr()
            with open(CACHE_META, 'rb') as f:
                meta = pickle.load(f)
            self.popular_ids = meta['popular_ids']
            self.item_index  = meta['item_index']
            self.counts      = meta['counts']
            self.user_history = meta['user_history']
        else:
            print('Loading 20M ratings...')
            t0 = time.time()
            ratings = pd.read_csv(
                _find_csv('ratings.csv'),
                dtype={'userId': np.int32, 'movieId': np.int32, 'rating': np.float32})
            print(f'  {len(ratings):,} rows in {time.time()-t0:.1f}s')

            self.counts = ratings['movieId'].value_counts()
            self.popular_ids = self.counts[self.counts >= MIN_MOVIE_RATINGS].index.to_numpy()
            self.pop_movies = (self.movies[self.movies['movieId'].isin(self.popular_ids)]
                               .reset_index(drop=True))
            self.item_index = {int(m): i for i, m in enumerate(self.pop_movies['movieId'])}

            print('Building user history + item matrix...')
            t0 = time.time()
            sub = ratings[ratings['movieId'].isin(self.popular_ids)]

            self.user_history = {}
            for uid, grp in sub.groupby('userId', sort=False):
                self.user_history[int(uid)] = (
                    grp['movieId'].to_numpy(dtype=np.int32),
                    grp['rating'].to_numpy(dtype=np.float32),
                )

            user_index = {int(u): i for i, u in enumerate(sub['userId'].unique())}
            rows = sub['userId'].map(user_index).to_numpy()
            cols = sub['movieId'].map(self.item_index).to_numpy()
            X = csr_matrix((np.ones(len(sub), np.float32), (rows, cols)),
                           shape=(len(user_index), len(self.popular_ids)))
            self.X = normalize(X, axis=0)

            save_npz(CACHE_MATRIX, self.X)
            with open(CACHE_META, 'wb') as f:
                pickle.dump({'popular_ids': self.popular_ids,
                             'item_index': self.item_index,
                             'counts': self.counts,
                             'user_history': self.user_history}, f)
            print(f'  built in {time.time()-t0:.1f}s')
            del ratings, sub                       # free ~1 GB

        if not hasattr(self, 'pop_movies'):
            self.pop_movies = (self.movies[self.movies['movieId'].isin(self.popular_ids)]
                               .reset_index(drop=True))
        self.pop_movie_ids = self.pop_movies['movieId'].to_numpy()
        self.n_items = len(self.popular_ids)

    # ---------------- scoring ----------------
    def _score(self, profile):
        p = np.zeros(self.n_items, np.float32)
        for i, w in profile.items():
            p[i] = w
        return np.asarray(self.X.T @ (self.X @ p)).ravel()

    def _top_k(self, scores, k, mask=None, exclude=()):
        s = scores.copy()
        if mask is not None: s[~mask] = -np.inf
        if len(exclude):     s[np.asarray(list(exclude), np.int64)] = -np.inf
        valid = np.isfinite(s); n = int(valid.sum())
        if n == 0: return []
        k = min(k, n)
        cand = np.where(valid)[0] if k == n else np.argpartition(-s, k-1)[:k]
        cand = cand[np.argsort(-s[cand])][:k]
        out = []
        for i in cand:
            if not np.isfinite(s[i]): continue
            mid = int(self.pop_movie_ids[int(i)])
            row = self.movies_by_id.loc[mid]
            out.append({'movie_id': mid, 'title': row['title'],
                        'genres': row['genres'], 'score': float(s[i])})
        return out

    # ---------------- mode 1 ----------------
    def recommend_for_user(self, user_id, n=TOP_N):
        hist = self.user_history.get(int(user_id))
        if hist is None:
            return {'error': f'User {user_id} has no ratings in the popular pool.'}
        mids, ratings = hist
        user_mean = float(ratings.mean())
        cols = np.array([self.item_index.get(int(m), -1) for m in mids])
        keep = cols >= 0
        cols, w = cols[keep], (ratings[keep] - user_mean).astype(np.float32)
        if len(cols) == 0:
            return {'error': 'User has no ratings in the popular pool.'}

        profile = {}
        for c, ww in zip(cols, w):
            profile[int(c)] = profile.get(int(c), 0.0) + float(ww)

        five = self.movies[self.movies['movieId'].isin(mids[ratings == 5.0].astype(int))]
        gs = "|".join(five['genres']).split('|') if not five.empty else []
        top_g = [g for g, _ in Counter(gs).most_common(4) if g != '(no genres listed)']

        return {'user_id': int(user_id),
                'five_star_titles': five['title'].head(3).tolist(),
                'top_genres': top_g[:3],
                'results': self._top_k(self._score(profile), n, exclude=profile.keys())}

    # ---------------- mode 2 ----------------
    def resolve_titles(self, raw_text):
        matched, skipped = [], []
        for q in [x.strip() for x in raw_text.split(',') if x.strip()]:
            hits = self.movies[self.movies['title'].str.contains(q, case=False, regex=False)]
            if hits.empty:
                skipped.append(q); continue
            hits = hits.assign(n=hits['movieId'].map(self.counts)).sort_values('n', ascending=False)
            best = hits.iloc[0]
            if best['movieId'] not in {m['movie_id'] for m in matched}:
                matched.append({'movie_id': int(best['movieId']),
                                'title': best['title'], 'genres': best['genres']})
        return matched, skipped

    def recommend_for_favourites(self, raw_text, n=TOP_N):
        matched, skipped = self.resolve_titles(raw_text)
        profile, in_pool, out_of_pool = {}, [], []
        for m in matched:
            col = self.item_index.get(m['movie_id'])
            if col is None:
                out_of_pool.append(m); continue
            profile[col] = 1.0; in_pool.append(m)
        results = self._top_k(self._score(profile), n, exclude=profile.keys()) if profile else []
        return {'matched': matched, 'skipped': skipped,
                'in_pool': in_pool, 'out_of_pool': out_of_pool, 'results': results}

    # ---------------- mode 3 ----------------
    def resolve_genres(self, raw_text):
        matched, skipped = [], []
        for q in [x.strip() for x in raw_text.split(',') if x.strip()]:
            hits = [g for g in self.known_genres if q.lower() in g.lower()]
            if not hits: skipped.append(q); continue
            for g in hits:
                if g not in matched: matched.append(g)
        return matched, skipped

    def recommend_by_genre(self, raw_text):
        genres, skipped = self.resolve_genres(raw_text)
        return {'genres': genres, 'skipped': skipped,
                'per_genre': {g: self._genre_top_n(g, GENRE_PER_GENRE) for g in genres}}

    def _genre_top_n(self, genre, n):
        mask = self.genre_mask[genre]
        pool = int(mask.sum())
        if pool == 0: return []

        idxs = np.where(mask)[0]
        order = idxs[np.argsort(
            -self.pop_movies.iloc[idxs]['movieId'].map(self.counts).to_numpy())]
        seeds = [int(i) for i in order[:GENRE_SEED_COUNT]]
        scores = self._score({s: 1.0 for s in seeds})

        if pool >= n + len(seeds):
            picks = self._top_k(scores, n, mask=mask, exclude=seeds)
        elif pool >= n:
            picks = self._top_k(scores, n, mask=mask)
        else:
            picks = self._top_k(scores, pool, mask=mask)

        if len(picks) < n:
            picked = {p['movie_id'] for p in picks}
            in_genre = self.movies[
                self.movies['genres'].apply(lambda s: genre in s.split('|'))
            ].copy()
            in_genre['n'] = in_genre['movieId'].map(self.counts)
            in_genre = (in_genre.dropna(subset=['n'])
                                .query('n >= @GENRE_RELAXED_FLOOR')
                                .sort_values('n', ascending=False))
            for _, row in in_genre.iterrows():
                mid = int(row['movieId'])
                if mid in picked: continue
                picks.append({'movie_id': mid, 'title': row['title'],
                              'genres': row['genres'], 'score': float(row['n'])})
                picked.add(mid)
                if len(picks) >= n: break
        return picks