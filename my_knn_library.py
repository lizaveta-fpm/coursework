import numpy as np
from scipy.spatial.distance import cdist


class KNNAnomalyDetector:
    """Детектор аномалий на основе kNN с поддержкой режимов оценки."""
    
    def __init__(self, n_neighbors=5, metric='euclidean', contamination=0.1, method='mean'):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.contamination = contamination
        self.method = method  # 'largest', 'mean', или 'median'
        self.X_train = None
        self.threshold_ = None
    
    def _compute_distances(self, X):
        X = np.array(X, dtype=np.float32)
        if self.metric == 'euclidean':
            return cdist(X, self.X_train, metric='euclidean')
        elif self.metric == 'manhattan':
            return cdist(X, self.X_train, metric='cityblock')
        elif self.metric == 'cosine':
            return cdist(X, self.X_train, metric='cosine')
        else:
            return cdist(X, self.X_train, metric='euclidean')

    def _get_scores(self, distances, is_train=False):
        # Сортируем расстояния по строкам
        sorted_dist = np.sort(distances, axis=1)
        # Если это обучение, первый столбец - это расстояние элемента до самого себя (0), исключаем его
        start_idx = 1 if is_train else 0
        k_dist = sorted_dist[:, start_idx:start_idx + self.n_neighbors]
        
        if self.method == 'largest':
            return k_dist[:, -1]
        elif self.method == 'median':
            return np.median(k_dist, axis=1)
        else:  # mean
            return np.mean(k_dist, axis=1)

    def fit(self, X):
        self.X_train = np.array(X, dtype=np.float32)
        distances = self._compute_distances(self.X_train)
        # Исключаем расстояние до самого себя корректно с флагом is_train=True
        scores = self._get_scores(distances, is_train=True)
        self.threshold_ = np.percentile(scores, 100 * (1 - self.contamination))
        return self
    
    def predict(self, X):
        distances = self._compute_distances(X)
        scores = self._get_scores(distances, is_train=False)
        return np.where(scores > self.threshold_, -1, 1)
    
    def score_samples(self, X):
        """Оценка аномальности без вычитания порога: среднее расстояние до k соседей."""
        distances = self._compute_distances(X)
        return self._get_scores(distances, is_train=False)

    def decision_function(self, X):
        return self.score_samples(X) - self.threshold_
