import argparse
import random
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from readdata import METHODS, load_all_methods


# ---------------------------------------------------------------------------
# Outils de manipulation des données
# ---------------------------------------------------------------------------
def build_dataset(selected_methods: Iterable[str] = None, first_five: bool = False):
    """Charge les vecteurs MET et ne garde que les échantillons présents pour toutes les méthodes."""
    all_data = load_all_methods()
    methods = list(selected_methods) if selected_methods else METHODS

    method_maps: Dict[str, Dict[Tuple[int, int], np.ndarray]] = {}
    for method in methods:
        method_maps[method] = {
            (item["classe"], item["num"]): np.asarray(item["vector"], dtype=float)
            for item in all_data[method]
        }

    common_keys = set.intersection(*[set(m.keys()) for m in method_maps.values()])
    if first_five:
        common_keys = {k for k in common_keys if 1 <= k[0] <= 5}
    keys = sorted(common_keys)
    if not keys:
        raise ValueError("Aucun échantillon commun entre les méthodes sélectionnées.")

    labels = np.array([k[0] for k in keys], dtype=int)
    ids = [f"S{k[0]:02d}N{k[1]:03d}" for k in keys]
    features = {
        method: np.stack([method_maps[method][k] for k in keys])
        for method in methods
    }
    return ids, labels, features


def stratified_split(labels: Sequence[int], train_ratio: float, seed: int = 0):
    """Découpage train/test en conservant la proportion de chaque classe."""
    rng = random.Random(seed)
    per_class = defaultdict(list)
    for idx, label in enumerate(labels):
        per_class[label].append(idx)

    train_idx, test_idx = [], []
    for label, indices in per_class.items():
        rng.shuffle(indices)
        cut = max(1, int(len(indices) * train_ratio))
        train_idx.extend(indices[:cut])
        test_idx.extend(indices[cut:])

    train_idx.sort()
    test_idx.sort()
    return np.array(train_idx), np.array(test_idx)


# ---------------------------------------------------------------------------
# Classifieurs
# ---------------------------------------------------------------------------
def _compute_distances(x: np.ndarray, y: np.ndarray, metric: str) -> np.ndarray:
    """Calcule la matrice des distances entre deux ensembles de vecteurs."""
    if metric == "l1":
        # distance de Manhattan
        return np.sum(np.abs(x[:, None, :] - y[None, :, :]), axis=2)
    if metric == "l2":
        # distance euclidienne (avec optimisation)
        x_sq = np.sum(x**2, axis=1)[:, None]
        y_sq = np.sum(y**2, axis=1)[None, :]
        cross = x @ y.T
        return np.sqrt(np.clip(x_sq + y_sq - 2 * cross, a_min=0.0, a_max=None))
    raise ValueError(f"Métrique inconnue: {metric}")


class KNNClassifier:
    def __init__(self, k: int = 3, metric: str = "l2"):
        self.k = k
        self.metric = metric
        self.samples = None
        self.labels = None
        self.classes_ = None

    def fit(self, x: np.ndarray, y: np.ndarray):
        """Mémorise directement l’ensemble d’apprentissage (k-NN paresseux)."""
        self.samples = np.asarray(x, dtype=float)
        self.labels = np.asarray(y, dtype=int)
        self.classes_ = np.unique(self.labels)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Retourne, pour chaque échantillon, la distribution de vote des k plus proches voisins."""
        distances = _compute_distances(np.asarray(x, dtype=float), self.samples, self.metric)
        neighbor_idx = np.argpartition(distances, self.k, axis=1)[:, : self.k]
        neighbor_labels = self.labels[neighbor_idx]

        proba = np.zeros((neighbor_labels.shape[0], len(self.classes_)))
        for i, labels in enumerate(neighbor_labels):
            counts = Counter(labels)
            total = float(self.k)
            for j, cls in enumerate(self.classes_):
                proba[i, j] = counts.get(cls, 0) / total
        return proba

    def predict(self, x: np.ndarray):
        """Prédit la classe dominante ainsi qu’un score de confiance et les probabilités par classe."""
        proba = self.predict_proba(x)
        best_idx = np.argmax(proba, axis=1)
        preds = self.classes_[best_idx]
        scores = np.max(proba, axis=1)
        return preds, scores, proba


class KMeansClustering:
    def __init__(self, k: int, metric: str = "l2", max_iter: int = 100, tol: float = 1e-4, seed: int = 0):
        self.k = k
        self.metric = metric
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.centers = None
        self.cluster_labels = None

    def fit(self, x: np.ndarray):
        """Lance k-means et renvoie l’assignation des échantillons aux clusters."""
        rng = np.random.default_rng(self.seed)
        x = np.asarray(x, dtype=float)
        if len(x) < self.k:
            raise ValueError("k supérieur au nombre d'échantillons.")
        init_idx = rng.choice(len(x), size=self.k, replace=False)
        centers = x[init_idx]

        for _ in range(self.max_iter):
            distances = _compute_distances(x, centers, self.metric)
            labels = np.argmin(distances, axis=1)

            new_centers = np.empty_like(centers)
            for i in range(self.k):
                members = x[labels == i]
                if len(members) == 0:
                    # si le cluster est vide, on le réinitialise sur un point au hasard
                    new_centers[i] = x[rng.integers(0, len(x))]
                else:
                    new_centers[i] = members.mean(axis=0)

            shift = np.max(np.linalg.norm(centers - new_centers, axis=1))
            centers = new_centers
            if shift < self.tol:
                break

        self.centers = centers
        return labels

    def assign_clusters(self, x: np.ndarray) -> np.ndarray:
        """Assigne chaque échantillon au centre le plus proche."""
        distances = _compute_distances(np.asarray(x, dtype=float), self.centers, self.metric)
        return np.argmin(distances, axis=1)

    def derive_labels(self, cluster_ids: np.ndarray, y_true: np.ndarray):
        """Associe à chaque cluster la classe la plus fréquente dans les données d’apprentissage."""
        mapping = {}
        for cluster in range(self.k):
            members = [yt for yt, cid in zip(y_true, cluster_ids) if cid == cluster]
            if members:
                mapping[cluster] = Counter(members).most_common(1)[0][0]
        self.cluster_labels = mapping
        return mapping

    def predict(self, x: np.ndarray):
        """Si un mapping cluster→classe existe, renvoie les classes, sinon les indices de cluster."""
        clusters = self.assign_clusters(x)
        if not self.cluster_labels:
            return clusters
        preds = [self.cluster_labels.get(cid, -1) for cid in clusters]
        return np.array(preds)


class MajorityVoteClassifier:
    def __init__(self, methods: List[str], base_builder):
        self.methods = methods
        self.base_builder = base_builder
        self.models = {}
        self.classes_ = None

    def fit(self, features: Dict[str, np.ndarray], y: np.ndarray):
        """Entraîne un classifieur par méthode, tous basés sur la même classe de modèle."""
        self.classes_ = np.unique(y)
        for method in self.methods:
            model = self.base_builder()
            model.fit(features[method], y)
            self.models[method] = model
        return self

    def predict(self, features: Dict[str, np.ndarray]):
        """Combine les prédictions de chaque méthode par vote majoritaire et moyenne des probabilités."""
        all_preds = {}
        for method, model in self.models.items():
            preds, _, proba = model.predict(features[method])
            all_preds[method] = (preds, proba)

        n = len(next(iter(features.values())))
        votes = []
        scores = []
        proba_stack = np.zeros((n, len(self.classes_)))
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}

        for i in range(n):
            labels = [all_preds[m][0][i] for m in self.methods]
            counts = Counter(labels)
            best_label, best_count = max(counts.items(), key=lambda x: (x[1], -x[0]))
            votes.append(best_label)
            scores.append(best_count / len(self.methods))

            for m in self.methods:
                row = all_preds[m][1][i]
                proba_stack[i] += row
            proba_stack[i] /= len(self.methods)

        return np.array(votes), np.array(scores), proba_stack


# ---------------------------------------------------------------------------
# Mesures de performance
# ---------------------------------------------------------------------------
def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int]) -> np.ndarray:
    """Construit une matrice de confusion en respectant l’ordre des étiquettes fourni."""
    idx = {label: i for i, label in enumerate(labels)}
    mat = np.zeros((len(labels), len(labels)), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        mat[idx[yt], idx[yp]] += 1
    return mat


def classification_report(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int]):
    """Calcule accuracy, F1 macro et les scores par classe, ainsi que la matrice de confusion."""
    conf = confusion_matrix(y_true, y_pred, labels)
    per_class = {}
    for i, label in enumerate(labels):
        tp = conf[i, i]
        fp = conf[:, i].sum() - tp
        fn = conf[i, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1}

    accuracy = np.trace(conf) / np.sum(conf)
    macro_f1 = float(np.mean([stats["f1"] for stats in per_class.values()]))
    return {"accuracy": accuracy, "macro_f1": macro_f1, "per_class": per_class, "confusion": conf}


def binary_pr_curve(y_true_binary: np.ndarray, scores: np.ndarray):
    """Construit la courbe précision/rappel (cas binaire) et calcule l’aire sous la courbe."""
    order = np.argsort(scores)[::-1]
    tp = fp = 0
    pos_total = int(y_true_binary.sum())
    curve = [(0.0, 1.0)]

    for idx in order:
        if y_true_binary[idx]:
            tp += 1
        else:
            fp += 1
        precision = tp / (tp + fp)
        recall = tp / pos_total if pos_total > 0 else 0.0
        curve.append((recall, precision))

    auc = 0.0
    for (r1, p1), (r2, p2) in zip(curve[:-1], curve[1:]):
        auc += (r2 - r1) * (p1 + p2) / 2
    return curve, auc


# ---------------------------------------------------------------------------
# Fonctions d’évaluation
# ---------------------------------------------------------------------------
def evaluate_knn(features, labels, train_idx, test_idx, k, metric, pr_label=None):
    """Évalue un k-NN classique sur un découpage train/test."""
    model = KNNClassifier(k=k, metric=metric).fit(features[train_idx], labels[train_idx])
    y_pred, _, proba = model.predict(features[test_idx])
    y_true = labels[test_idx]
    labels_sorted = sorted(np.unique(labels[test_idx]))
    report = classification_report(y_true, y_pred, labels_sorted)
    pr = None
    if pr_label is not None:
        class_to_idx = {c: i for i, c in enumerate(model.classes_)}
        if pr_label in class_to_idx:
            positive_scores = proba[:, class_to_idx[pr_label]]
            curve, auc = binary_pr_curve((y_true == pr_label).astype(int), positive_scores)
            pr = {"label": pr_label, "curve": curve, "auc": auc}
    return report, pr


def evaluate_kmeans(features, labels, train_idx, test_idx, k, metric):
    """Évalue un k-means en dérivant des étiquettes de classe à partir des clusters."""
    kmeans = KMeansClustering(k=k, metric=metric, seed=0)
    initial_clusters = kmeans.fit(features[train_idx])
    kmeans.derive_labels(initial_clusters, labels[train_idx])
    y_pred = kmeans.predict(features[test_idx])
    y_true = labels[test_idx]
    labels_sorted = sorted(np.unique(labels))
    report = classification_report(y_true, y_pred, labels_sorted)
    return report


def evaluate_vote(features_dict, labels, train_idx, test_idx, k, metric, methods, pr_label=None):
    """Évalue un vote majoritaire de plusieurs méthodes, chaque méthode étant classifiée par un k-NN."""
    def builder():
        return KNNClassifier(k=k, metric=metric)

    model = MajorityVoteClassifier(methods=methods, base_builder=builder)
    model.fit({m: feats[train_idx] for m, feats in features_dict.items()}, labels[train_idx])
    y_pred, scores, proba = model.predict({m: feats[test_idx] for m, feats in features_dict.items()})
    y_true = labels[test_idx]
    labels_sorted = sorted(np.unique(labels))
    report = classification_report(y_true, y_pred, labels_sorted)
    pr = None
    if pr_label is not None:
        class_to_idx = {c: i for i, c in enumerate(model.classes_)}
        if pr_label in class_to_idx:
            positive_scores = proba[:, class_to_idx[pr_label]]
            curve, auc = binary_pr_curve((y_true == pr_label).astype(int), positive_scores)
            pr = {"label": pr_label, "curve": curve, "auc": auc}
    return report, pr


def print_report(title: str, report: dict):
    """Affiche un récapitulatif lisible des résultats obtenus."""
    print(f"\n== {title} ==")
    print(f"Taux de bonnes classifications : {report['accuracy']:.3f} | F1 macro : {report['macro_f1']:.3f}")
    print("Détail par classe :")
    for cls, stats in sorted(report["per_class"].items()):
        print(
            f"  C{cls:02d} -> Précision:{stats['precision']:.3f} Rappel:{stats['recall']:.3f} F1:{stats['f1']:.3f}"
        )
    print("Matrice de confusion (lignes = classe réelle, colonnes = classe prédite) :")
    print(report["confusion"])


def save_pr_curve(curve: List[Tuple[float, float]], path: str):
    """Enregistre la courbe précision/rappel dans un fichier CSV simple (recall,precision)."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("recall,precision\n")
        for recall, precision in curve:
            f.write(f"{recall:.6f},{precision:.6f}\n")


def main():
    parser = argparse.ArgumentParser(description="Projet RF 2025 : classification/clustering sur BDshape")
    parser.add_argument("--classifier", choices=["knn", "kmeans", "vote"], default="knn")
    parser.add_argument("--methods", nargs="+", default=METHODS, help="Liste des méthodes MET à prendre en compte")
    parser.add_argument("--k", type=int, default=9, help="Nombre de voisins (k-NN) ou de centres (k-means)")
    parser.add_argument("--metric", choices=["l1", "l2"], default="l2")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--first-five", action="store_true", help="Ne garder que les classes 1 à 5")
    parser.add_argument("--pr-label", type=int, help="Classe considérée comme positive pour la courbe PR")
    parser.add_argument("--pr-out", type=str, help="Fichier CSV de sortie pour la courbe PR")
    args = parser.parse_args()

    ids, labels, features = build_dataset(args.methods, first_five=args.first_five)
    train_idx, test_idx = stratified_split(labels, args.train_ratio, seed=args.seed)

    if args.classifier == "knn":
        if len(args.methods) != 1:
            raise ValueError("Pour k-NN, choisir exactement une seule méthode (ex: --methods E34).")
        feats = features[args.methods[0]]
        report, pr = evaluate_knn(feats, labels, train_idx, test_idx, args.k, args.metric, args.pr_label)
        print_report(f"k-NN sur {args.methods[0]}", report)
    elif args.classifier == "kmeans":
        if len(args.methods) != 1:
            raise ValueError("Pour k-means, choisir exactement une seule méthode (ex: --methods E34).")
        feats = features[args.methods[0]]
        report = evaluate_kmeans(feats, labels, train_idx, test_idx, args.k, args.metric)
        print_report(f"k-means sur {args.methods[0]}", report)
        pr = None
    else:
        report, pr = evaluate_vote(features, labels, train_idx, test_idx, args.k, args.metric, args.methods, args.pr_label)
        print_report(f"Vote majoritaire sur {args.methods}", report)

    if pr and args.pr_out:
        save_pr_curve(pr["curve"], args.pr_out)
        print(f"Courbe PR pour la classe {pr['label']} sauvegardée dans {args.pr_out} (AUC={pr['auc']:.3f})")
    elif pr:
        print(f"AUC de la courbe PR pour la classe {pr['label']} : {pr['auc']:.3f}")


if __name__ == "__main__":
    main()
