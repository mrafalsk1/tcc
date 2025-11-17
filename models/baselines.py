import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional
import warnings

warnings.filterwarnings("ignore")


class IsolationForestBaseline:
    """
    Isolation Forest for anomaly detection.

    Fast, tree-based method that isolates anomalies rather than profiling normal points.
    Good baseline for high-dimensional data.
    """

    def __init__(
        self,
        contamination: float = 0.1,
        n_estimators: int = 100,
        random_state: int = 42,
    ):
        """
        Initialize Isolation Forest.

        Args:
            contamination: Expected proportion of anomalies
            n_estimators: Number of trees
            random_state: Random seed
        """
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
        )
        self.scaler = StandardScaler()

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """
        Fit on training data (unsupervised).

        Args:
            X: Training data (n_samples, window_size, n_features) or (n_samples, n_features)
            y: Ignored (unsupervised)
        """
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], -1)

        X_scaled = self.scaler.fit_transform(X)

        self.model.fit(X_scaled)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomaly labels.

        Args:
            X: Test data

        Returns:
            Binary labels (0=normal, 1=anomaly)
        """
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], -1)

        X_scaled = self.scaler.transform(X)

        predictions = self.model.predict(X_scaled)

        return (predictions == -1).astype(int)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores (negative = more anomalous).

        Args:
            X: Test data

        Returns:
            Anomaly scores
        """
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], -1)

        X_scaled = self.scaler.transform(X)

        scores = self.model.decision_function(X_scaled)

        return -scores


class ZScoreBaseline:
    """
    Statistical anomaly detection using Z-scores.

    Simple but effective for normally distributed data.
    Flags points that deviate significantly from the mean.
    """

    def __init__(self, threshold: float = 3.0):
        """
        Initialize Z-score detector.

        Args:
            threshold: Z-score threshold (typically 2.5-3.5)
        """
        self.threshold = threshold
        self.mean = None
        self.std = None

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """
        Fit on training data.

        Args:
            X: Training data
            y: Ignored
        """
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], -1)

        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0) + 1e-8

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomaly labels.

        Args:
            X: Test data

        Returns:
            Binary labels
        """
        scores = self.decision_function(X)
        return (scores > self.threshold).astype(int)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores (max absolute Z-score across features).

        Args:
            X: Test data

        Returns:
            Anomaly scores
        """
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], -1)

        z_scores = np.abs((X - self.mean) / self.std)

        return np.max(z_scores, axis=1)


class MADBaseline:
    """
    Median Absolute Deviation (MAD) based anomaly detection.

    More robust to outliers than Z-score method.
    Good for non-Gaussian distributions.
    """

    def __init__(self, threshold: float = 3.5):
        """
        Initialize MAD detector.

        Args:
            threshold: MAD threshold (typically 3-4)
        """
        self.threshold = threshold
        self.median = None
        self.mad = None

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """
        Fit on training data.

        Args:
            X: Training data
            y: Ignored
        """
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], -1)

        self.median = np.median(X, axis=0)

        absolute_deviations = np.abs(X - self.median)
        self.mad = np.median(absolute_deviations, axis=0) + 1e-8

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomaly labels.

        Args:
            X: Test data

        Returns:
            Binary labels
        """
        scores = self.decision_function(X)
        return (scores > self.threshold).astype(int)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores (max modified Z-score using MAD).

        Args:
            X: Test data

        Returns:
            Anomaly scores
        """
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], -1)

        modified_z_scores = 0.6745 * np.abs((X - self.median) / self.mad)

        return np.max(modified_z_scores, axis=1)


class OneClassSVMBaseline:
    """
    One-Class SVM for anomaly detection.

    Learns a decision boundary around normal data.
    More sophisticated than statistical methods but slower.
    """

    def __init__(self, nu: float = 0.1, kernel: str = "rbf", gamma: str = "scale"):
        """
        Initialize One-Class SVM.

        Args:
            nu: Upper bound on fraction of outliers
            kernel: Kernel type
            gamma: Kernel coefficient
        """
        self.model = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)
        self.scaler = StandardScaler()

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """
        Fit on training data.

        Args:
            X: Training data
            y: Ignored
        """
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], -1)

        X_scaled = self.scaler.fit_transform(X)

        self.model.fit(X_scaled)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomaly labels.

        Args:
            X: Test data

        Returns:
            Binary labels
        """
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], -1)

        X_scaled = self.scaler.transform(X)

        predictions = self.model.predict(X_scaled)

        return (predictions == -1).astype(int)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores.

        Args:
            X: Test data

        Returns:
            Anomaly scores (higher = more anomalous)
        """
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], -1)

        X_scaled = self.scaler.transform(X)

        scores = self.model.decision_function(X_scaled)

        return -scores.ravel()


def create_baseline(method: str, **kwargs):
    """
    Factory function to create baseline models.

    Args:
        method: Baseline method name
        **kwargs: Method-specific parameters

    Returns:
        Baseline model instance
    """
    baselines = {
        "isolation_forest": IsolationForestBaseline,
        "zscore": ZScoreBaseline,
        "mad": MADBaseline,
        "ocsvm": OneClassSVMBaseline,
    }

    if method not in baselines:
        raise ValueError(
            f"Unknown baseline: {method}. Choose from {list(baselines.keys())}"
        )

    return baselines[method](**kwargs)


if __name__ == "__main__":
    print("Testing baseline models...\n")

    np.random.seed(42)
    n_normal = 900
    n_anomaly = 100

    X_normal = np.random.randn(n_normal, 10, 5)
    X_anomaly = np.random.randn(n_anomaly, 10, 5) + 3.0

    X = np.vstack([X_normal, X_anomaly])
    y_true = np.array([0] * n_normal + [1] * n_anomaly)

    split = int(0.7 * n_normal)
    X_train = X_normal[:split]
    X_test = X
    y_test = y_true

    baselines = {
        "Isolation Forest": IsolationForestBaseline(contamination=0.1),
        "Z-Score": ZScoreBaseline(threshold=3.0),
        "MAD": MADBaseline(threshold=3.5),
        "One-Class SVM": OneClassSVMBaseline(nu=0.1),
    }

    from sklearn.metrics import roc_auc_score, f1_score

    for name, model in baselines.items():
        print(f"Testing {name}...")

        model.fit(X_train)

        scores = model.decision_function(X_test)
        predictions = model.predict(X_test)

        roc_auc = roc_auc_score(y_test, scores)
        f1 = f1_score(y_test, predictions)

        print(f"  ROC-AUC: {roc_auc:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print()
