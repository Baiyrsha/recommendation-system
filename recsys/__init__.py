# -*- coding: utf-8 -*-
"""recsys — MovieLens-1M top-N рекомендатель на sparse-матрицах.

Модули:
  data.py         загрузка MovieLens-1M и сборка scipy.sparse.csr_matrix (никогда не плотная)
  split.py        temporal leave-last-one-out + проверки утечки
  baseline.py     most-popular бейзлайн (popularity считается только по train)
  model.py        implicit ALS (CPU) и сериализация артефакта
  recommend.py    top-N + cold-start fallback (общий код для eval и serving)
  eval.py         Recall@10 / NDCG@10 / coverage / cold-start -> metrics/recsys_metrics.json
"""

__all__ = ["data", "split", "baseline", "model", "recommend", "eval"]
