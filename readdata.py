import os

# Dossiers contenant les fichiers MET
DATA_DIR = "data"

METHODS = ["E34", "GFD", "SA", "F0", "F2"]


def extract_labels(filename):
    """
    Extrait classe et numéro à partir du nom du fichier.
    Exemple : S03N011.GFD -> classe = 3, echantillon = 11
    """
    classe = int(filename[1:3])
    echantillon = int(filename[4:7])
    return classe, echantillon


def read_vector(filepath):
    """
    Lis un fichier MET et retourne un vecteur de float.
    """
    with open(filepath, "r") as f:
        content = f.read().split()
        return [float(x) for x in content]


def load_method(method):
    """
    Charge tous les fichiers d'une méthode (ex: E34)
    Retourne une liste de tuples : (vecteur, classe, echantillon)
    """
    folder = os.path.join(DATA_DIR, method)
    data = []

    for filename in os.listdir(folder):
        if filename.endswith(method):  # ex: *.E34
            filepath = os.path.join(folder, filename)

            classe, echantillon = extract_labels(filename)
            vecteur = read_vector(filepath)

            data.append({
                "classe": classe,
                "num": echantillon,
                "vector": vecteur
            })

    return data


def load_all_methods():
    """
    Charge toutes les méthodes et les stocke dans un dictionnaire :
    {
        "E34": [...],
        "GFD": [...],
        ...
    }
    """
    all_data = {}

    for method in METHODS:
        print(f"Chargement de {method}...")
        all_data[method] = load_method(method)

    print("Lecture terminée")
    return all_data


