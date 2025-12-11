# Projet RF 2025 – Évaluations BDshape

Ce dépôt correspond à un mini-outil de classification et de clustering pour la base **BDshape** (reconnaissance de formes) en Python, utilisable en ligne de commande.

Il permet notamment :
- de charger des descripteurs (vecteurs MET) provenant de plusieurs méthodes,
- de classifier les formes avec un **k-plus proches voisins (k-NN)**,
- de faire du **clustering k-means** puis d’assigner des étiquettes de classe aux clusters,
- de combiner plusieurs méthodes par **vote majoritaire**,
- de calculer des métriques classiques (accuracy, F1, matrice de confusion),
- de générer des **courbes précision / rappel** (PR) et leur **AUC**.

> Remarque : les vecteurs et la liste des méthodes sont fournis par `readdata.py` (fourni avec le sujet du projet).  
> Le module expose au minimum :
> - une constante `METHODS` : `List[str]` (noms de méthodes disponibles),
> - une fonction `load_all_methods()` : `Dict[method_name, List[dict]]` contenant pour chaque méthode
>   des éléments de la forme :
>   ```python
>   {
>       "classe": int,        # étiquette de classe (1..N)
>       "num": int,           # numéro d’échantillon
>       "vector": List[float] # descripteur
>   }
>   ```

---

## 1. Prérequis

- Python **3.8+**
- Bibliothèques Python :
  - `numpy`

Installation minimale (via `pip`) :

```bash
pip install numpy
```

Placez tous les fichiers du projet (dont `project.py` et `readdata.py`) dans le même répertoire, par exemple :

```text
c:\Users\Dell\Downloads\Projetrf\
    project.py
    readdata.py
    ...
```

---

## 2. Structure générale du code

Le fichier principal est :

- `project.py`  
  Contient :
  - Utilitaires de **chargement et préparation des données** (`build_dataset`, `stratified_split`).
  - Implémentations des modèles :
    - `KNNClassifier`
    - `KMeansClustering`
    - `MajorityVoteClassifier`
  - Fonctions de **métriques** :
    - `confusion_matrix`
    - `classification_report`
    - `binary_pr_curve`
  - Fonctions d’**expérimentation** :
    - `evaluate_knn`
    - `evaluate_kmeans`
    - `evaluate_vote`
  - Fonction `main()` avec l’interface en ligne de commande.

Le module `readdata.py` est responsable du chargement effectif des vecteurs MET.

---

## 3. Chargement et préparation des données

### 3.1. `build_dataset(selected_methods=None, first_five=False)`

- Charge tous les vecteurs pour les méthodes spécifiées (ou toutes `METHODS` par défaut).
- Aligne les échantillons pour ne garder **que les clés communes** entre méthodes :
  - Clé : `(classe, num)`
- Option `first_five=True` : limite aux classes 1..5.

Retourne :
- `ids` : liste d’identifiants texte du type `S{classe}N{num}` (ex. `S01N003`),
- `labels` : `np.ndarray` d’étiquettes (entiers),
- `features` : `Dict[method_name, np.ndarray]` des matrices de descripteurs, une par méthode.

### 3.2. `stratified_split(labels, train_ratio, seed=0)`

- Découpage **stratifié** en train / test, par classe.
- Conserve approximativement `train_ratio` exemples par classe pour l’apprentissage.

Retourne :
- `train_idx` : indices d’apprentissage (`np.ndarray[int]`),
- `test_idx` : indices de test (`np.ndarray[int]`).

---

## 4. Modèles implémentés

### 4.1. k-NN : `KNNClassifier`

Paramètres :
- `k` : nombre de voisins (par défaut 3),
- `metric` : `"l1"` ou `"l2"`.

Méthodes principales :
- `fit(x, y)` :
  - `x` : matrice `(n_samples, n_features)`,
  - `y` : labels `(n_samples,)`.
- `predict_proba(x)` :
  - renvoie la matrice de probabilités par classe obtenue par vote des `k` voisins.
- `predict(x)` :
  - renvoie un triplet `(preds, scores, proba)` :
    - `preds` : classe prédite,
    - `scores` : confiance (proportion de voisins majoritaires),
    - `proba` : probabilités par classe.

Distance :
- `l1` : somme des valeurs absolues,
- `l2` : norme euclidienne.

### 4.2. k-means : `KMeansClustering`

Paramètres :
- `k` : nombre de clusters,
- `metric` : `"l1"` ou `"l2"` pour les distances,
- `max_iter` : nombre max d’itérations,
- `tol` : seuil de convergence (déplacement max des centres),
- `seed` : graine aléatoire.

Méthodes :
- `fit(x)` :
  - initialise `k` centres aléatoires,
  - itère assignation + recalcul des centres,
  - gère les clusters vides (ré-échantillonnage d’un point).
  - retourne les labels de cluster initiaux (`np.ndarray[int]`).
- `derive_labels(cluster_ids, y_true)` :
  - associe à chaque cluster la **classe majoritaire** (mode) de ses points d’apprentissage,
  - stocke ce mapping dans `self.cluster_labels`.
- `assign_clusters(x)` :
  - assigne chaque point au centre le plus proche.
- `predict(x)` :
  - s’il existe `self.cluster_labels`, retourne la classe dérivée,
  - sinon, retourne juste les indices de cluster.

### 4.3. Vote majoritaire : `MajorityVoteClassifier`

Combine plusieurs méthodes (plusieurs espaces de descripteurs) en utilisant un même classifieur de base (par défaut k-NN).

Paramètres :
- `methods` : liste de noms de méthodes MET à combiner (ex. `["E34", "E64"]`),
- `base_builder` : fonction sans argument qui renvoie un modèle (par ex. `lambda: KNNClassifier(k=9, metric="l2")`).

Méthodes :
- `fit(features: Dict[str, np.ndarray], y)` :
  - entraîne un modèle par méthode.
- `predict(features: Dict[str, np.ndarray])` :
  - pour chaque échantillon :
    - récupère les prédictions de tous les modèles,
    - effectue un vote majoritaire sur les labels,
    - moyenne les probabilités par classe sur les méthodes.
  - retourne `(votes, scores, proba)` :
    - `votes` : label final choisi par vote,
    - `scores` : proportion de méthodes qui choisissent le label majoritaire,
    - `proba` : probabilités moyennes par classe.

---

## 5. Métriques

### 5.1. Matrice de confusion & rapport de classification

- `confusion_matrix(y_true, y_pred, labels)` :
  - construit une matrice `(n_classes, n_classes)` selon l’ordre de `labels`.

- `classification_report(y_true, y_pred, labels)` :
  - calcule pour chaque classe :
    - précision = TP / (TP + FP),
    - rappel = TP / (TP + FN),
    - F1 = 2PR / (P + R).
  - retourne un dictionnaire :
    ```python
    {
        "accuracy": float,
        "macro_f1": float,
        "per_class": {label: {"precision": ..., "recall": ..., "f1": ...}},
        "confusion": np.ndarray
    }
    ```

### 5.2. Courbe précision / rappel (PR)

`binary_pr_curve(y_true_binary, scores)` :

- `y_true_binary` : tableau binaire (0/1) indiquant la classe positive,
- `scores` : scores de confiance pour la classe positive.

La fonction :
- trie les échantillons par score décroissant,
- calcule précision / rappel à chaque seuil,
- calcule l’**AUC PR** (aire sous la courbe).

Retourne :
- `curve` : liste de couples `(recall, precision)`,
- `auc` : aire sous la courbe.

Fonction associée :

- `save_pr_curve(curve, path)` :
  - sauvegarde la courbe dans un fichier CSV au format :
    ```text
    recall,precision
    0.000000,1.000000
    ...
    ```

---

## 6. Scripts d’évaluation (ligne de commande)

Toutes les expériences se lancent via :

```bash
python project.py [OPTIONS]
```

### 6.1. Options de base

- `--classifier {knn,kmeans,vote}`  
  Type de modèle (par défaut `knn`).

- `--methods M1 M2 ...`  
  Liste des méthodes MET à utiliser (défaut : toutes `METHODS` de `readdata.py`).

  - Pour `knn` et `kmeans` : **une seule méthode** doit être fournie.
  - Pour `vote` : une ou plusieurs méthodes peuvent être utilisées.

- `--k INT`  
  - k-NN : nombre de voisins `k`,  
  - k-means : nombre de clusters `k`.  
  Valeur par défaut : `9`.

- `--metric {l1,l2}`  
  Métrique utilisée (`l2` par défaut).

- `--train-ratio FLOAT`  
  Proportion d’exemples par classe utilisés pour l’apprentissage (reste en test).  
  Par défaut : `0.7`.

- `--seed INT`  
  Graine aléatoire pour la séparation stratifiée et k-means.  
  Par défaut : `0`.

- `--first-five`  
  Si présent, restreint le dataset aux **classes 1 à 5**.

- `--pr-label INT`  
  Calcule la courbe PR en considérant la classe donnée comme positive.

- `--pr-out PATH`  
  Enregistre la courbe PR (si `--pr-label` a été donné) dans un CSV.

---

## 7. Exemples d’utilisation

### 7.1. k-NN sur une méthode unique

Classification avec k-NN, métrique L2, 70 % train / 30 % test, sur la méthode `E34` :

```bash
python project.py --classifier knn --methods E34 --k 9 --metric l2 --train-ratio 0.7 --seed 0
```

Affiche :
- l’accuracy globale,
- le macro-F1,
- les métriques par classe,
- la matrice de confusion.

### 7.2. k-NN avec courbe PR sur une classe donnée

Exemple pour la classe 3, avec sortie de la courbe dans `pr_c3.csv` :

```bash
python project.py --classifier knn --methods E34 --k 9 --metric l2 \
  --pr-label 3 --pr-out pr_c3.csv
```

Affiche en plus :
- l’AUC PR pour la classe choisie,
- écrit un fichier CSV exploitable (par exemple dans Excel ou matplotlib).

### 7.3. k-means (clustering + étiquetage)

Clustering non supervisé, puis attribution d’étiquettes par majorité de classe dans les clusters :

```bash
python project.py --classifier kmeans --methods E34 --k 10 --metric l2
```

Le script :
1. Entraîne k-means sur les données d’apprentissage.
2. Calcule, pour chaque cluster, la classe la plus fréquente dans le train.
3. Prédit ces classes pour les données de test.
4. Calcule les métriques de classification sur ce mapping.

### 7.4. Vote majoritaire sur plusieurs méthodes

Combinaison par vote majoritaire de trois méthodes (`E34`, `E64`, `E128`) :

```bash
python project.py --classifier vote --methods E34 E64 E128 --k 9 --metric l2
```

Le script :
- entraîne un k-NN sur chaque méthode,
- fait voter les prédictions pour chaque échantillon,
- moyenne les probabilités,
- affiche le rapport de classification.

On peut aussi combiner avec une courbe PR :

```bash
python project.py --classifier vote --methods E34 E64 E128 \
  --k 9 --metric l2 --pr-label 2 --pr-out pr_vote_c2.csv
```

---

## 8. Interprétation des résultats

Pour chaque exécution, le script affiche :

- `Accuracy` : proportion globale de prédictions correctes.
- `Macro-F1` : moyenne des F1 par classe (toutes les classes ont le même poids).
- Par classe :
  - `P` (précision),
  - `R` (rappel),
  - `F1`.
- Matrice de confusion :
  - lignes : classes vraies,
  - colonnes : classes prédites.

Lorsque `--pr-label` est utilisé :
- l’AUC PR donne la qualité de la séparation pour la classe positive :
  - plus elle est proche de 1, mieux c’est.

---

## 9. Personnalisation / extensions

Quelques pistes possibles :
- Ajouter d’autres classifieurs de base (SVM, Random Forest, etc.) en gardant la même API (`fit`, `predict`).
- Tester d’autres stratégies de vote (pondération par AUC, par F1, etc.).
- Ajouter des options pour sauvegarder / charger des modèles déjà entraînés.
- Intégrer une visualisation des courbes PR (matplotlib, seaborn, etc.) plutôt que de générer seulement un CSV.

---

## 10. Exécution rapide

Pour démarrer rapidement (supposant une méthode `E34` définie dans `readdata.py`) :

```bash
cd c:\Users\Dell\Downloads\Projetrf

python project.py --classifier knn --methods E34
```

ou, pour tester le vote majoritaire sur plusieurs méthodes :

```bash
python project.py --classifier vote --methods E34 E64
```

Consultez l’aide intégrée :

```bash
python project.py -h
```

pour voir la liste complète des options et leurs valeurs par défaut.
