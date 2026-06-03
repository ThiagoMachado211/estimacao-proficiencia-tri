import numpy as np
import matplotlib.pyplot as plt
from codigo.configuracoes import (COLUNA_DISCIPLINA, COLUNA_NOTA_REAL, NOMES_DISCIPLINAS)



def salvar_histograma_erro_absoluto(
    df_comparacao,
    caminho_saida,
    largura_intervalo=10,
):
    """
    Gera histograma do erro absoluto.

    Cada barra cobre intervalos de 10 em 10 pontos:
        0-10
        10-20
        20-30
        ...

    Inclui rótulos com valor absoluto e percentual.
    """

    df = df_comparacao.dropna(subset=["ERRO_ABSOLUTO"]).copy()

    erros = df["ERRO_ABSOLUTO"].to_numpy()

    if len(erros) == 0:
        print("Aviso: não há erros absolutos para gerar histograma.")
        return

    limite_superior = np.ceil(erros.max() / largura_intervalo) * largura_intervalo

    bins = np.arange(0, limite_superior + largura_intervalo, largura_intervalo)

    frequencias, intervalos = np.histogram(erros, bins=bins)

    percentuais = frequencias / frequencias.sum() * 100

    plt.figure(figsize=(12, 6))

    barras = plt.bar(
        x=intervalos[:-1],
        height=frequencias,
        width=largura_intervalo,
        align="edge",
        edgecolor="black",
    )

    plt.xlabel("Erro absoluto")
    plt.ylabel("Quantidade de alunos")
    plt.title("Histograma do erro absoluto")

    rotulos_x = [
        f"{int(intervalos[i])}-{int(intervalos[i + 1])}"
        for i in range(len(intervalos) - 1)
    ]

    plt.xticks(
        ticks=intervalos[:-1] + largura_intervalo / 2,
        labels=rotulos_x,
        rotation=45,
    )

    for barra, freq, perc in zip(barras, frequencias, percentuais):
        if freq > 0:
            x = barra.get_x() + barra.get_width() / 2
            y = barra.get_height()

            plt.text(
                x,
                y,
                f"{freq}\n{perc:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()

    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(caminho_saida, dpi=300)
    plt.close()


def salvar_dispersao_real_vs_estimado(df_comparacao, caminho_saida):
    """
    Gera gráfico de dispersão entre nota real e nota estimada.
    """

    df = df_comparacao.dropna(
        subset=[COLUNA_NOTA_REAL, "NOTA_ESTIMADA"]
    ).copy()

    if df.empty:
        print("Aviso: não há dados para gerar gráfico de dispersão.")
        return

    x = df[COLUNA_NOTA_REAL]
    y = df["NOTA_ESTIMADA"]

    minimo = min(x.min(), y.min())
    maximo = max(x.max(), y.max())

    plt.figure(figsize=(8, 8))

    plt.scatter(x, y, alpha=0.4)

    plt.plot(
        [minimo, maximo],
        [minimo, maximo],
        linestyle="--",
        linewidth=2,
    )

    plt.xlabel("Nota real")
    plt.ylabel("Nota estimada")
    plt.title("Nota real vs. nota estimada")

    plt.tight_layout()

    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(caminho_saida, dpi=300)
    plt.close()


def salvar_histograma_theta(df_proficiencias, caminho_saida):
    """
    Gera histograma das proficiências theta EAP.
    """

    df = df_proficiencias.dropna(subset=["THETA_EAP"]).copy()

    if df.empty:
        print("Aviso: não há proficiências para gerar histograma.")
        return

    plt.figure(figsize=(10, 6))

    plt.hist(df["THETA_EAP"], bins=40, edgecolor="black")

    plt.xlabel("Theta EAP")
    plt.ylabel("Quantidade de alunos")
    plt.title("Distribuição das proficiências estimadas")

    plt.tight_layout()

    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(caminho_saida, dpi=300)
    plt.close()


def salvar_histograma_notas(df_comparacao, caminho_saida):
    """
    Gera histogramas comparando notas reais e notas estimadas.
    """

    df = df_comparacao.dropna(
        subset=[COLUNA_NOTA_REAL, "NOTA_ESTIMADA"]
    ).copy()

    if df.empty:
        print("Aviso: não há notas para gerar histograma.")
        return

    plt.figure(figsize=(10, 6))

    plt.hist(
        df[COLUNA_NOTA_REAL],
        bins=40,
        alpha=0.5,
        label="Nota real",
        edgecolor="black",
    )

    plt.hist(
        df["NOTA_ESTIMADA"],
        bins=40,
        alpha=0.5,
        label="Nota estimada",
        edgecolor="black",
    )

    plt.xlabel("Nota")
    plt.ylabel("Quantidade de alunos")
    plt.title("Distribuição das notas reais e estimadas")
    plt.legend()

    plt.tight_layout()

    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(caminho_saida, dpi=300)
    plt.close()


def salvar_graficos_por_disciplina(df_comparacao, pasta_saida):
    """
    Gera histogramas de erro absoluto por disciplina.
    """

    for id_disciplina, df_disc in df_comparacao.groupby(COLUNA_DISCIPLINA):
        nome_disciplina = NOMES_DISCIPLINAS.get(
            id_disciplina,
            str(id_disciplina),
        )

        nome_arquivo = (
            f"histograma_erro_absoluto_disciplina_{id_disciplina}.png"
        )

        caminho = pasta_saida / nome_arquivo

        salvar_histograma_erro_absoluto(
            df_comparacao=df_disc,
            caminho_saida=caminho,
            largura_intervalo=10,
        )

        print(f"Gráfico salvo: {nome_disciplina} -> {caminho}")




