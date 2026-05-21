from flask import Flask, render_template, Response, request, redirect, send_file
import cv2
import sqlite3
import numpy as np
import os
from datetime import datetime, timedelta

app = Flask(__name__)

camera = cv2.VideoCapture(0)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

tempo_verificacao = 5
inicio_verificacao = None

def conectar():

    conn = sqlite3.connect("database.db")

    return conn

def criar_tabelas():

    conn = conectar()

    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS usuarios(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        nome TEXT NOT NULL
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS presencas(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        usuario_id INTEGER,
        data TEXT
    )
    """)

    conn.commit()

    conn.close()

criar_tabelas()

def salvar_rosto(usuario_id, frame):

    pasta = "rostos"

    if not os.path.exists(pasta):

        os.makedirs(pasta)

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_cascade.detectMultiScale(
        gray,
        1.3,
        5
    )

    for (x, y, w, h) in faces:

        rosto = gray[y:y+h, x:x+w]

        rosto = cv2.resize(
            rosto,
            (200, 200)
        )

        caminho = f"{pasta}/{usuario_id}.jpg"

        cv2.imwrite(
            caminho,
            rosto
        )

        return True

    return False

def registrar_presenca(usuario_id):

    hoje = datetime.now().strftime("%Y-%m-%d")

    conn = conectar()

    cursor = conn.cursor()

    cursor.execute("""
    SELECT * FROM presencas
    WHERE usuario_id = ?
    AND data = ?
    """, (usuario_id, hoje))

    existe = cursor.fetchone()

    if not existe:

        cursor.execute("""
        INSERT INTO presencas(usuario_id, data)
        VALUES(?, ?)
        """, (usuario_id, hoje))

        conn.commit()

    conn.close()


def reconhecer_rosto(rosto_atual):

    conn = conectar()

    cursor = conn.cursor()

    cursor.execute("""
    SELECT * FROM usuarios
    """)

    usuarios = cursor.fetchall()

    conn.close()

    rosto_atual = cv2.cvtColor(
        rosto_atual,
        cv2.COLOR_BGR2GRAY
    )

    rosto_atual = cv2.resize(
        rosto_atual,
        (200, 200)
    )

    melhor_usuario = None

    menor_diferenca = 999999

    melhor_id = None

    for usuario in usuarios:

        usuario_id = usuario[0]

        nome = usuario[1]

        caminho = f"rostos/{usuario_id}.jpg"

        if not os.path.exists(caminho):
            continue

        rosto_salvo = cv2.imread(
            caminho,
            cv2.IMREAD_GRAYSCALE
        )

        if rosto_salvo is None:
            continue

        rosto_salvo = cv2.resize(
            rosto_salvo,
            (200, 200)
        )

        diferenca = cv2.absdiff(
            rosto_salvo,
            rosto_atual
        )

        resultado = np.mean(diferenca)

        if resultado < menor_diferenca:

            menor_diferenca = resultado

            melhor_usuario = nome

            melhor_id = usuario_id

    if menor_diferenca < 45:

        registrar_presenca(
            melhor_id
        )

        return melhor_usuario

    return None

def gerar_frames():

    global inicio_verificacao

    while True:

        sucesso, frame = camera.read()

        if not sucesso:
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        tempo_restante = 0

        if inicio_verificacao:

            fim = inicio_verificacao + timedelta(
                minutes=tempo_verificacao
            )

            agora = datetime.now()

            diferenca = fim - agora

            tempo_restante = int(
                diferenca.total_seconds()
            )

            if tempo_restante <= 0:

                inicio_verificacao = None

        for (x, y, w, h) in faces:

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (37, 99, 235),
                2
            )

            rosto = frame[y:y+h, x:x+w]

            nome = reconhecer_rosto(
                rosto
            )

            if nome:

                cv2.putText(
                    frame,
                    f"Presente: {nome}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "Nao reconhecido",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

        if tempo_restante > 0:

            minutos = tempo_restante // 60

            segundos = tempo_restante % 60

            texto = (
                f"Tempo restante: "
                f"{minutos}:{segundos:02}"
            )

            cv2.putText(
                frame,
                texto,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                3
            )

        ret, buffer = cv2.imencode(
            ".jpg",
            frame
        )

        frame = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            frame +
            b"\r\n"
        )

@app.route("/")
def index():

    conn = conectar()

    cursor = conn.cursor()

    cursor.execute("""
    SELECT id, nome
    FROM usuarios
    ORDER BY nome
    """)

    usuarios = cursor.fetchall()

    hoje = datetime.now().strftime("%Y-%m-%d")

    cursor.execute("""
    SELECT usuario_id
    FROM presencas
    WHERE data = ?
    """, (hoje,))

    presentes = cursor.fetchall()

    presentes_ids = []

    for p in presentes:

        presentes_ids.append(p[0])

    total = len(usuarios)

    qtd_presentes = len(presentes_ids)

    ausentes = total - qtd_presentes

    taxa = 0

    if total > 0:

        taxa = int(
            (qtd_presentes / total) * 100
        )

    conn.close()

    return render_template(
        "index.html",
        usuarios=usuarios,
        presentes=qtd_presentes,
        ausentes=ausentes,
        total=total,
        taxa=taxa,
        presentes_ids=presentes_ids,
        tempo_verificacao=tempo_verificacao
    )

@app.route("/cadastro", methods=["GET", "POST"])
def cadastro():

    if request.method == "POST":

        nome = request.form["nome"]

        conn = conectar()

        cursor = conn.cursor()

        cursor.execute("""
        INSERT INTO usuarios(nome)
        VALUES(?)
        """, (nome,))

        conn.commit()

        usuario_id = cursor.lastrowid

        conn.close()

        sucesso = False

        while not sucesso:

            ret, frame = camera.read()

            if ret:

                sucesso = salvar_rosto(
                    usuario_id,
                    frame
                )

        return redirect("/")

    return render_template(
        "cadastro.html"
    )

@app.route("/reconhecimento", methods=["GET", "POST"])
def reconhecimento():

    global inicio_verificacao
    global tempo_verificacao

    if request.method == "POST":

        tempo_verificacao = int(
            request.form["tempo"]
        )

        inicio_verificacao = datetime.now()

    return render_template(
        "reconhecimento.html",
        tempo_verificacao=tempo_verificacao
    )

@app.route("/video")
def video():

    return Response(
        gerar_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/editar/<int:id>", methods=["GET", "POST"])
def editar(id):

    conn = conectar()

    cursor = conn.cursor()

    if request.method == "POST":

        novo_nome = request.form["nome"]

        cursor.execute("""
        UPDATE usuarios
        SET nome = ?
        WHERE id = ?
        """, (novo_nome, id))

        conn.commit()

        conn.close()

        return redirect("/")

    cursor.execute("""
    SELECT * FROM usuarios
    WHERE id = ?
    """, (id,))

    usuario = cursor.fetchone()

    conn.close()

    return render_template(
        "editar.html",
        usuario=usuario
    )

@app.route("/exportar")
def exportar():

    conn = conectar()

    cursor = conn.cursor()

    hoje = datetime.now().strftime("%Y-%m-%d")

    cursor.execute("""
    SELECT usuarios.nome, presencas.data
    FROM presencas
    INNER JOIN usuarios
    ON usuarios.id = presencas.usuario_id
    WHERE presencas.data = ?
    """, (hoje,))

    dados = cursor.fetchall()

    conn.close()

    arquivo = "relatorio_presenca.txt"

    with open(
        arquivo,
        mode="w",
        encoding="utf-8"
    ) as txtfile:

        txtfile.write("RELATÓRIO DE PRESENÇA\n")
        txtfile.write("======================\n\n")
        txtfile.write("Nome - Data\n\n")

        for linha in dados:
            nome = linha[0]
            data = linha[1]
            txtfile.write(f"{nome} - {data}\n")

    return send_file(
        arquivo,
        as_attachment=True
    )

if __name__ == "__main__":

    app.run(debug=True)