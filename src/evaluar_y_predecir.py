import json
from collections import Counter
from pathlib import Path
import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from preparar_dataset import ANCHO_RECT, ALTO_RECT, MARGEN, rectificar, seleccionar_4_esquinas

FILAS = 2
COLS = 4
EXT_IMG = {".jpg", ".jpeg", ".png"}


def crear_hog(tamano):
    return cv2.HOGDescriptor(
        _winSize=tuple(tamano),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
    )


def main():
    raiz = Path(__file__).resolve().parent.parent
    paquete = joblib.load(raiz / "modelo" / "modelo_hog_svm.joblib")
    modelo = paquete["modelo"]
    clases = paquete["clases"]
    tamano = tuple(paquete["tamano"])
    hog = crear_hog(tamano)

    carpeta_raw_test = raiz / "dataset" / "raw" / "test"
    carpeta_test_recortes = raiz / "dataset" / "test"
    carpeta_anotadas = raiz / "evidencias" / "escenas_anotadas"
    carpeta_anotadas.mkdir(parents=True, exist_ok=True)

    for c in clases:
        (carpeta_test_recortes / c).mkdir(parents=True, exist_ok=True)
        for viejo in (carpeta_test_recortes / c).glob("*.png"):
            viejo.unlink()

    imagenes_test = sorted(
        p for p in carpeta_raw_test.iterdir()
        if p.is_file() and p.suffix.lower() in EXT_IMG
    )
    if not imagenes_test:
        raise FileNotFoundError(f"No se encontraron fotos de prueba en {carpeta_raw_test}")

    # FASE 1: Enmarcar y predecir usando SOLO las fotografías
    h_celda, w_celda = ALTO_RECT // FILAS, ANCHO_RECT // COLS
    resultados_fase1 = {}

    for ruta_img in imagenes_test:
        img = cv2.imread(str(ruta_img))
        print(f"Enmarcando foto de prueba {ruta_img.name} (Sup-Izq, Sup-Der, Inf-Der, Inf-Izq -> ENTER)...")
        pts = seleccionar_4_esquinas(img, ruta_img.name)
        rect = rectificar(img, pts)

        preds = []
        recortes = {}
        for f in range(FILAS):
            for c in range(COLS):
                recorte = rect[
                    f * h_celda + MARGEN : (f + 1) * h_celda - MARGEN,
                    c * w_celda + MARGEN : (c + 1) * w_celda - MARGEN,
                ]
                gris = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
                redim = cv2.resize(gris, tamano, interpolation=cv2.INTER_AREA)
                feat = hog.compute(redim).flatten().reshape(1, -1)
                pred = str(modelo.predict(feat)[0])
                preds.append({"fila": f, "columna": c, "predicha": pred})
                recortes[(f, c)] = recorte

        resultados_fase1[ruta_img.stem] = {"rect": rect, "preds": preds, "recortes": recortes, "archivo": ruta_img.name}

    # FASE 2: Abrir JSON de referencia únicamente para evaluar y guardar recortes de test
    y_real, y_pred, detalles = [], [], []
    inventario_por_escena = {}

    print("\n=== Predicciones sobre fotografías de prueba ===")
    for ruta_img in imagenes_test:
        nombre = ruta_img.stem
        ruta_json = ruta_img.with_suffix(".json")
        meta = json.loads(ruta_json.read_text(encoding="utf-8"))
        mapa_real = {(cel["fila"], cel["columna"]): cel["clase"] for cel in meta["celdas"]}

        anotada = resultados_fase1[nombre]["rect"].copy()
        conteo_escena = Counter()
        print(f"\nEscena: {ruta_img.name}")

        for item in resultados_fase1[nombre]["preds"]:
            f, c, pred = item["fila"], item["columna"], item["predicha"]
            real = str(mapa_real[(f, c)])
            ok = pred == real
            y_real.append(real)
            y_pred.append(pred)
            conteo_escena[pred] += 1

            # Guardar recorte etiquetado en dataset/test/<clase>/
            cv2.imwrite(
                str(carpeta_test_recortes / real / f"{nombre}_f{f}_c{c}.png"),
                resultados_fase1[nombre]["recortes"][(f, c)],
            )

            detalles.append({
                "escena": nombre,
                "fila": f,
                "columna": c,
                "real": real,
                "predicha": pred,
                "correcto": bool(ok),
            })

            estado = "OK" if ok else "ERROR"
            print(f"  [{estado:<5}] celda ({f},{c}) | real: {real:<10} | predicha: {pred:<10}")

            color = (34, 139, 34) if ok else (0, 0, 220)
            x1, y1 = c * w_celda + 4, f * h_celda + 4
            x2, y2 = (c + 1) * w_celda - 4, (f + 1) * h_celda - 4
            cv2.rectangle(anotada, (x1, y1), (x2, y2), color, 3)
            etiqueta = pred if ok else f"P:{pred} / R:{real}"
            cv2.putText(anotada, etiqueta, (x1 + 8, y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imwrite(str(carpeta_anotadas / f"{nombre}_anotada.png"), anotada)
        inventario_por_escena[nombre] = dict(conteo_escena)

    conteo_train = {c: len(list((raiz / "dataset" / "train" / c).glob("*.png"))) for c in clases}
    conteo_test = {c: len(list((raiz / "dataset" / "test" / c).glob("*.png"))) for c in clases}

    print("\n=== Distribución del dataset (recortes por clase) ===")
    for c in clases:
        print(f"  {c:<12} | train: {conteo_train[c]:>2} | test: {conteo_test[c]:>2} | total: {conteo_train[c] + conteo_test[c]:>2}")

    acc = accuracy_score(y_real, y_pred)
    matriz = confusion_matrix(y_real, y_pred, labels=clases)
    inventario_total = dict(Counter(y_pred))

    print(f"\n=== Métricas de evaluación ===")
    print(f"Accuracy: {acc:.2%} ({sum(r == p for r, p in zip(y_real, y_pred))}/{len(y_real)} posiciones correctas)\n")
    print("Matriz de confusión (filas = real, columnas = predicha):")
    print("            " + " ".join(f"{c:>10}" for c in clases))
    for i, c in enumerate(clases):
        print(f"{c:<12}" + " ".join(f"{matriz[i, j]:>10}" for j in range(len(clases))))

    print("\n=== Inventario detectado en escenas de prueba ===")
    for esc, inv in inventario_por_escena.items():
        print(f"  {esc}: {inv}")
    print(f"  TOTAL: {inventario_total}")

    evidencias = raiz / "evidencias"
    resumen = {
        "escenas_train": len(list((raiz / "dataset" / "raw" / "train").glob("*.json"))),
        "escenas_test": len(imagenes_test),
        "distribucion_recortes": {"train": conteo_train, "test": conteo_test},
        "accuracy": round(float(acc), 4),
        "clases": clases,
        "matriz_confusion": matriz.tolist(),
        "inventario_por_escena": inventario_por_escena,
        "inventario_total": inventario_total,
        "predicciones": detalles,
    }
    (evidencias / "resultados_evaluacion.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (evidencias / "reporte_metricas.txt").write_text(
        f"Accuracy: {acc:.2%}\n\n" + classification_report(y_real, y_pred, labels=clases, zero_division=0),
        encoding="utf-8",
    )
    print(f"\nEscenas anotadas guardadas en: {carpeta_anotadas}")
    print("Evidencias guardadas en: evidencias/resultados_evaluacion.json y evidencias/reporte_metricas.txt")


if __name__ == "__main__":
    main()