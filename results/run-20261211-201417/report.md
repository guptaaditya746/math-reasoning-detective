| feature set | model | rows | AUC | bootstrap 95% | null mean | null 95th | perm p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| meta (model_id x effort one-hot) | logistic | 80 | 0.322 | [0.23, 0.44] | 0.44 | 0.59 | 0.856 |
| meta + log problem length | logistic | 80 | 0.498 | [0.28, 0.74] | 0.38 | 0.61 | 0.169 |
| HEADLINE reader L16 (mid) + meta | ridge | 80 | 0.641 | [0.42, 0.84] | 0.47 | 0.70 | 0.144 |
| reader L8 (25%) alone | ridge | 80 | 0.574 | [0.34, 0.82] | 0.48 | 0.74 | 0.274 |
| reader L16 (50%) alone | ridge | 80 | 0.647 | [0.43, 0.85] | 0.48 | 0.71 | 0.154 |
| reader L24 (75%) alone | ridge | 80 | 0.480 | [0.26, 0.73] | 0.48 | 0.69 | 0.493 |
| reader L32 (100%) alone | ridge | 80 | 0.595 | [0.36, 0.82] | 0.48 | 0.73 | 0.239 |
| reader scalars (surprisal, entropy, ...) + meta | logistic | 80 | 0.637 | [0.41, 0.86] | 0.42 | 0.66 | 0.070 |
| reader L16 + meta, regress max_drop (94 rows) | ridge | 80 | 0.691 | [0.49, 0.86] | 0.44 | 0.68 | 0.050 |
| meta only, self rows | logistic | 43 | 0.089 | [0.02, 0.25] | 0.38 | 0.63 | 0.935 |
| own-model scalars + meta | logistic | 43 | 0.341 | [0.07, 0.73] | 0.23 | 0.42 | 0.154 |
