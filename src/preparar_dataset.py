import json
from pathlib import Path
import cv2
import numpy as np

CLASES = ["escritorio", "laptop", "proyector", "silla"]
ANCHO_RECT, ALTO_RECT = 1024, 512
MARGEN = 12
EXT_IMG = {".jpg", ".jpeg", ".png"}


def buscar_imagen(ruta_json: Path) -> Path:
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        candidata = ruta_json.with_suffix(ext)
        if candidata.exists():
            return candidata
    raise FileNotFoundError(f"No se encontró foto JPG/PNG para {ruta_json.name}")


def seleccionar_4_esquinas(img: np.ndarray, titulo: str) -> np.ndarray:
    h, w = img.shape[:2]
    escala = min(1150 / w, 680 / h, 1.0)
    disp_w, disp_h = int(w * escala), int(h * escala)
    base = cv2.resize(img, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    puntos = []
    nombres_esq = ["1: Sup-Izq", "2: Sup-Der", "3: Inf-Der", "4: Inf-Izq"]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(puntos) < 4:
            puntos.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            puntos.clear()

    win = f"Enmarcar 4 esquinas - {titulo}"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        vista = base.copy()
        for i, (px, py) in enumerate(puntos):
            cv2.circle(vista, (px, py), 7, (0, 255, 0), -1)
            cv2.putText(vista, str(i + 1), (px + 10, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if len(puntos) >= 2:
            for i in range(len(puntos) - 1):
                cv2.line(vista, puntos[i], puntos[i + 1], (0, 200, 255), 2)
        if len(puntos) == 4:
            cv2.line(vista, puntos[3], puntos[0], (0, 200, 255), 2)
            msg = "4 esquinas listas -> Pulsa ENTER para confirmar | R para reiniciar"
            color = (0, 255, 0)
        else:
            msg = f"Haz clic en {nombres_esq[len(puntos)]} | R o clic der. para reiniciar"
            color = (0, 215, 255)

        cv2.rectangle(vista, (0, 0), (disp_w, 36), (20, 20, 20), -1)
        cv2.putText(vista, msg, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        cv2.imshow(win, vista)

        tecla = cv2.waitKey(20) & 0xFF
        if tecla in (ord("r"), ord("R")):
            puntos.clear()
        elif tecla in (13, 32) and len(puntos) == 4:
            break
        elif tecla == 27:
            cv2.destroyAllWindows()
            raise SystemExit("Cancelado por el usuario.")

    cv2.destroyWindow(win)
    return np.array([(x / escala, y / escala) for x, y in puntos], dtype=np.float32)


def rectificar(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    dst = np.array(
        [[0, 0], [ANCHO_RECT - 1, 0], [ANCHO_RECT - 1, ALTO_RECT - 1], [0, ALTO_RECT - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(img, M, (ANCHO_RECT, ALTO_RECT))


def main():
    raiz = Path(__file__).resolve().parent.parent
    carpeta_raw = raiz / "dataset" / "raw" / "train"
    carpeta_train = raiz / "dataset" / "train"
    carpeta_rect = raiz / "evidencias" / "train_rectificadas"
    carpeta_rect.mkdir(parents=True, exist_ok=True)

    for clase in CLASES:
        (carpeta_train / clase).mkdir(parents=True, exist_ok=True)
        for viejo in (carpeta_train / clase).glob("*.png"):
            viejo.unlink()

    archivos_json = sorted(carpeta_raw.glob("*.json"))
    if not archivos_json:
        raise FileNotFoundError(f"No hay archivos JSON en {carpeta_raw}")

    conteo = {c: 0 for c in CLASES}
    for ruta_json in archivos_json:
        ruta_img = buscar_imagen(ruta_json)
        img = cv2.imread(str(ruta_img))
        if img is None:
            raise ValueError(f"No se pudo leer {ruta_img}")

        print(f"Enmarcando {ruta_img.name} (orden: Sup-Izq, Sup-Der, Inf-Der, Inf-Izq -> ENTER)...")
        pts = seleccionar_4_esquinas(img, ruta_img.name)
        rect = rectificar(img, pts)
        cv2.imwrite(str(carpeta_rect / f"{ruta_json.stem}_rectificada.png"), rect)

        meta = json.loads(ruta_json.read_text(encoding="utf-8"))
        filas, cols = meta["filas"], meta["columnas"]
        h_celda, w_celda = ALTO_RECT // filas, ANCHO_RECT // cols

        for celda in meta["celdas"]:
            f, c, clase = celda["fila"], celda["columna"], celda["clase"]
            recorte = rect[
                f * h_celda + MARGEN : (f + 1) * h_celda - MARGEN,
                c * w_celda + MARGEN : (c + 1) * w_celda - MARGEN,
            ]
            cv2.imwrite(str(carpeta_train / clase / f"{ruta_json.stem}_f{f}_c{c}.png"), recorte)
            conteo[clase] += 1

    print("\n=== Recortes de ENTRENAMIENTO generados ===")
    for clase, total in conteo.items():
        print(f"  - {clase:<12}: {total} recortes")
    print(f"Total train: {sum(conteo.values())} recortes")


if __name__ == "__main__":
    main()