from pathlib import Path
import cv2
import joblib
import numpy as np
from sklearn.svm import SVC

CLASES = ["escritorio", "laptop", "proyector", "silla"]
TAMANO = (128, 128)
EXT_VALIDAS = {".png", ".jpg", ".jpeg"}

hog = cv2.HOGDescriptor(
    _winSize=TAMANO,
    _blockSize=(16, 16),
    _blockStride=(8, 8),
    _cellSize=(8, 8),
    _nbins=9,
)


def extraer_hog(img_bgr: np.ndarray) -> np.ndarray:
    gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    redim = cv2.resize(gris, TAMANO, interpolation=cv2.INTER_AREA)
    return hog.compute(redim).flatten()


def main():
    raiz = Path(__file__).resolve().parent.parent
    carpeta_train = raiz / "dataset" / "train"
    carpeta_modelo = raiz / "modelo"
    carpeta_modelo.mkdir(exist_ok=True)

    X_train, y_train = [], []
    print("=== Entrenamiento HOG + SVM ===")
    for clase in CLASES:
        archivos = sorted(
            p for p in (carpeta_train / clase).iterdir()
            if p.is_file() and p.suffix.lower() in EXT_VALIDAS
        )
        print(f"  - {clase:<12}: {len(archivos)} recortes de entrenamiento")
        for ruta in archivos:
            img = cv2.imread(str(ruta))
            if img is None:
                continue
            X_train.append(extraer_hog(img))
            y_train.append(clase)

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    modelo = SVC(kernel="linear", C=1.0, random_state=42)
    modelo.fit(X_train, y_train)

    ruta_modelo = carpeta_modelo / "modelo_hog_svm.joblib"
    joblib.dump({"modelo": modelo, "clases": CLASES, "tamano": TAMANO}, ruta_modelo)
    print(f"\nModelo entrenado con {len(X_train)} recortes y guardado en: {ruta_modelo}")


if __name__ == "__main__":
    main()