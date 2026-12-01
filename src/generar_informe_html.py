import html
import json
from pathlib import Path


def calcular_metricas_por_clase(clases: list[str], matriz: list[list[int]]):
    filas = []
    f1s = []
    for i, clase in enumerate(clases):
        tp = matriz[i][i]
        total_real = sum(matriz[i])
        total_pred = sum(matriz[r][i] for r in range(len(clases)))
        prec = (tp / total_pred) if total_pred > 0 else 0.0
        rec = (tp / total_real) if total_real > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        filas.append({
            "clase": clase,
            "reales": total_real,
            "predichas": total_pred,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        })
    f1_macro = sum(f1s) / len(f1s) if f1s else 0.0
    return filas, f1_macro


def main():
    raiz = Path(__file__).resolve().parent.parent
    carpeta_evidencias = raiz / "evidencias"
    ruta_json = carpeta_evidencias / "resultados_evaluacion.json"
    if not ruta_json.exists():
        raise FileNotFoundError(f"No existe {ruta_json}. Ejecuta primero src/evaluar_y_predecir.py")

    datos = json.loads(ruta_json.read_text(encoding="utf-8"))
    clases = datos["clases"]
    matriz = datos["matriz_confusion"]
    preds = datos["predicciones"]
    dist_train = datos["distribucion_recortes"]["train"]
    dist_test = datos["distribucion_recortes"]["test"]
    inv_escena = datos["inventario_por_escena"]
    inv_total = datos["inventario_total"]

    total_pos = len(preds)
    correctas = sum(1 for p in preds if p["correcto"])
    errores = [p for p in preds if not p["correcto"]]
    acc = datos["accuracy"] * 100
    metricas_clase, f1_macro = calcular_metricas_por_clase(clases, matriz)

    # Filas tabla de rendimiento y distribución
    filas_metricas = ""
    for m in metricas_clase:
        c = m["clase"]
        filas_metricas += f"""
        <tr>
          <td><strong>{html.escape(c.capitalize())}</strong></td>
          <td>{dist_train.get(c, 0)}</td>
          <td>{dist_test.get(c, 0)}</td>
          <td>{m['predichas']}</td>
          <td>{m['precision']*100:.1f}%</td>
          <td>{m['recall']*100:.1f}%</td>
          <td>{m['f1']*100:.1f}%</td>
        </tr>"""

    # Matriz de confusión HTML
    encabezado_cm = "".join(f"<th>{html.escape(c.capitalize())}</th>" for c in clases)
    filas_cm = ""
    for i, c in enumerate(clases):
        celdas = ""
        for j, val in enumerate(matriz[i]):
            if i == j and val > 0:
                clase_css = "diag"
            elif i != j and val > 0:
                clase_css = "err"
            else:
                clase_css = "zero"
            celdas += f'<td class="{clase_css}">{val}</td>'
        total_fila = sum(matriz[i])
        filas_cm += f"""
        <tr>
          <th class="row-head">{html.escape(c.capitalize())}</th>
          {celdas}
          <td class="total-col">{total_fila}</td>
        </tr>"""

    # Inventario detectado
    filas_inv = ""
    for esc, conteo in inv_escena.items():
        cols_inv = "".join(f"<td>{conteo.get(c, 0)}</td>" for c in clases)
        filas_inv += f"<tr><td><strong>{html.escape(esc)}</strong></td>{cols_inv}<td>{sum(conteo.values())}</td></tr>"
    cols_total = "".join(f"<td><strong>{inv_total.get(c, 0)}</strong></td>" for c in clases)
    filas_inv += f'<tr class="fila-total"><td><strong>TOTAL</strong></td>{cols_total}<td><strong>{sum(inv_total.values())}</strong></td></tr>'

    # Sección de errores
    if not errores:
        bloque_errores = '<p class="ok-msg">No se registraron errores en las posiciones evaluadas.</p>'
    else:
        items_err = "".join(
            f"<li><strong>{html.escape(e['escena'])}</strong> celda ({e['fila']},{e['columna']}): "
            f"real <code>{html.escape(e['real'])}</code> → predicha <code>{html.escape(e['predicha'])}</code></li>"
            for e in errores
        )
        bloque_errores = f"<ul>{items_err}</ul>"

    # Galería de escenas anotadas
    tarjetas_escenas = ""
    for esc in inv_escena.keys():
        ruta_rel = f"escenas_anotadas/{esc}_anotada.png"
        tarjetas_escenas += f"""
        <div class="escena-card">
          <h4>{html.escape(esc)}</h4>
          <img src="{html.escape(ruta_rel)}" alt="Escena anotada {html.escape(esc)}">
        </div>"""

    html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <title>Informe de Evaluación – Inventariado Universitario</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ font-family: "Segoe UI", Arial, sans-serif; margin: 0; padding: 28px 18px; background: #f3f5f8; color: #1e293b; }}
    .wrap {{ max-width: 1080px; margin: 0 auto; }}
    .tag {{ font-size: 12px; font-weight: 700; letter-spacing: 0.08em; color: #0f766e; text-transform: uppercase; }}
    h1 {{ margin: 6px 0 4px; font-size: 28px; color: #0f172a; }}
    .sub {{ margin: 0 0 22px; color: #475569; font-size: 14px; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 20px; }}
    .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px 18px; }}
    .kpi .lbl {{ font-size: 12px; color: #64748b; margin-bottom: 6px; }}
    .kpi .val {{ font-size: 30px; font-weight: 700; color: #0f172a; }}
    .kpi .det {{ font-size: 12px; color: #64748b; margin-top: 4px; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 20px 22px; margin-bottom: 18px; }}
    .card h2 {{ margin: 0 0 8px; font-size: 18px; color: #0f172a; }}
    .card p.desc {{ margin: 0 0 14px; font-size: 13px; color: #64748b; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #e2e8f0; text-align: center; }}
    th {{ background: #f8fafc; color: #334155; font-weight: 600; }}
    td:first-child, th.row-head {{ text-align: left; }}
    td.diag {{ background: #bbf7d0; color: #14532d; font-weight: 700; }}
    td.err {{ background: #fecaca; color: #7f1d1d; font-weight: 700; }}
    td.zero {{ color: #94a3b8; }}
    td.total-col {{ background: #f8fafc; font-weight: 700; }}
    tr.fila-total td {{ background: #f1f5f9; border-top: 2px solid #cbd5e1; }}
    .ok-msg {{ color: #15803d; font-weight: 600; margin: 4px 0 0; }}
    .grid-escenas {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 16px; }}
    .escena-card {{ border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px; background: #f8fafc; }}
    .escena-card h4 {{ margin: 0 0 8px; font-size: 14px; color: #0f172a; }}
    .escena-card img {{ width: 100%; height: auto; border-radius: 6px; border: 1px solid #cbd5e1; display: block; }}
    .nota {{ background: #ecfdf5; border: 1px solid #a7f3d0; color: #065f46; border-radius: 10px; padding: 14px 16px; font-size: 13px; line-height: 1.5; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="tag">Inventariado Universitario · Visión por Computadora</div>
    <h1>Evaluación del modelo HOG + SVM</h1>
    <p class="sub">Comparación de las predicciones sobre {datos['escenas_test']} fotografías nuevas de prueba ({total_pos} posiciones) frente a los JSON de referencia.</p>

    <div class="kpis">
      <div class="kpi">
        <div class="lbl">Accuracy</div>
        <div class="val">{acc:.1f}%</div>
        <div class="det">{correctas} de {total_pos} posiciones correctas</div>
      </div>
      <div class="kpi">
        <div class="lbl">F1 macro</div>
        <div class="val">{f1_macro*100:.1f}%</div>
        <div class="det">Promedio entre las {len(clases)} clases</div>
      </div>
      <div class="kpi">
        <div class="lbl">Errores</div>
        <div class="val">{len(errores)}</div>
        <div class="det">Posiciones mal clasificadas</div>
      </div>
      <div class="kpi">
        <div class="lbl">Escenas evaluadas</div>
        <div class="val">{datos['escenas_test']}</div>
        <div class="det">Entrenado con {datos['escenas_train']} escenas ({sum(dist_train.values())} recortes)</div>
      </div>
    </div>

    <div class="card">
      <h2>1. Distribución del dataset y rendimiento por categoría</h2>
      <p class="desc">Métricas calculadas sobre los recortes de prueba extraídos con OpenCV tras corregir la perspectiva.</p>
      <table>
        <thead>
          <tr>
            <th>Categoría</th>
            <th>Train</th>
            <th>Test (Real)</th>
            <th>Predichas</th>
            <th>Precisión</th>
            <th>Recall</th>
            <th>F1</th>
          </tr>
        </thead>
        <tbody>{filas_metricas}</tbody>
      </table>
    </div>

    <div class="card">
      <h2>2. Matriz de confusión</h2>
      <p class="desc">Filas = clase real; columnas = clase predicha. La diagonal verde muestra los aciertos.</p>
      <table>
        <thead>
          <tr>
            <th>Real ↓ / Predicha →</th>
            {encabezado_cm}
            <th>Total</th>
          </tr>
        </thead>
        <tbody>{filas_cm}</tbody>
      </table>
    </div>

    <div class="card">
      <h2>3. Inventario detectado por escena de prueba</h2>
      <p class="desc">Conteo de activos identificados automáticamente por el clasificador en cada fotografía.</p>
      <table>
        <thead>
          <tr>
            <th>Escena</th>
            {encabezado_cm}
            <th>Total activos</th>
          </tr>
        </thead>
        <tbody>{filas_inv}</tbody>
      </table>
    </div>

    <div class="card">
      <h2>4. Errores del modelo</h2>
      {bloque_errores}
    </div>

    <div class="card">
      <h2>5. Escenas de prueba rectificadas y anotadas</h2>
      <p class="desc">Cada celda muestra la clase predicha por HOG + SVM (verde = acierto, rojo = error).</p>
      <div class="grid-escenas">{tarjetas_escenas}</div>
    </div>

    <div class="nota">
      <strong>Interpretación y alcance:</strong> El modelo clasificó correctamente {correctas} de {total_pos} posiciones ({acc:.1f}% de accuracy) sobre {datos['escenas_test']} fotografías tomadas con celular. Al tratarse de un prototipo con un dataset pequeño (24 recortes de entrenamiento provenientes de 3 escenas) e ilustraciones controladas en cuadrícula 2×4, los resultados demuestran la viabilidad técnica del flujo OpenCV + HOG + SVM, pero no garantizan el mismo rendimiento frente a fotografías de aulas reales con oclusiones, perspectiva libre o iluminación extrema.
    </div>
  </div>
</body>
</html>
"""

    ruta_html = carpeta_evidencias / "informe_evaluacion.html"
    ruta_html.write_text(html_doc, encoding="utf-8")
    print(f"Informe HTML generado en: {ruta_html}")


if __name__ == "__main__":
    main()