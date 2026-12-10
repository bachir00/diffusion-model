import os

def delete_half_files(folder_path):
    """
    Supprime la moitié des fichiers contenus dans folder_path.
    Conserve la première moitié (tri alphabétique) et supprime la seconde.
    """
    # Lister les fichiers triés
    files = sorted(os.listdir(folder_path))

    # Garder seulement les fichiers (pas les dossiers)
    files = [f for f in files if os.path.isfile(os.path.join(folder_path, f))]

    total = len(files)
    half = total // 2   # Nombre de fichiers à supprimer

    # Fichiers à supprimer = seconde moitié
    to_delete = files[half:]

    print(f"Nombre total de fichiers : {total}")
    print(f"Nombre de fichiers supprimés : {len(to_delete)}")

    for filename in to_delete:
        file_path = os.path.join(folder_path, filename)
        os.remove(file_path)
        print(f"❌ Supprimé : {filename}")

    print("✔️ Suppression terminée !")

if __name__ == "__main__":
    print("Suppression des fichiers...")
    folder_path = "data/train/cats_cleaned/good"
    delete_half_files(folder_path)
