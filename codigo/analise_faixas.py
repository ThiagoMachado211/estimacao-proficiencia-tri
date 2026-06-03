# codigo/analise_faixas.py

import numpy as np
import pandas as pd

from codigo.configuracoes import COLUNA_NOTA_REAL


def analisar_erros_por_faixa(df_comparacao):
    """
    Compara os erros da nota estimada por TRI e da nota estimada por acertos
    em faixas de 100 pontos da nota real.
    """

    df = df_comparacao.copy()

    bins = list(range(0, 1100, 100))

    labels = [
        f"{i}-{i + 100}"
        for i in range(0, 1000, 100)
    ]

    df["FAIXA_NOTA"] = pd.cut(
        df[COLUNA_NOTA_REAL],
        bins=bins,
        labels=labels,
        include_lowest=True,
        right=False,
    )

    resultados = []

    for faixa, grupo in df.groupby("FAIXA_NOTA", observed=False):

        if len(grupo) == 0:
            continue

        erro_tri = grupo["NOTA_ESTIMADA"] - grupo[COLUNA_NOTA_REAL]
        erro_acertos = grupo["NOTA_ESTIMADA_ACERTOS"] - grupo[COLUNA_NOTA_REAL]

        resultados.append(
            {
                "FAIXA": str(faixa),
                "N": len(grupo),
                "NOTA_REAL_MEDIA": grupo[COLUNA_NOTA_REAL].mean(),
                "MAE_TRI": np.mean(np.abs(erro_tri)),
                "RMSE_TRI": np.sqrt(np.mean(erro_tri ** 2)),
                "ERRO_MEDIO_TRI": erro_tri.mean(),
                "MAE_ACERTOS": np.mean(np.abs(erro_acertos)),
                "RMSE_ACERTOS": np.sqrt(np.mean(erro_acertos ** 2)),
                "ERRO_MEDIO_ACERTOS": erro_acertos.mean(),
            }
        )

    df_resultado = pd.DataFrame(resultados)

    if df_resultado.empty:
        return df_resultado

    colunas_arredondar = [
        "NOTA_REAL_MEDIA",
        "MAE_TRI",
        "RMSE_TRI",
        "ERRO_MEDIO_TRI",
        "MAE_ACERTOS",
        "RMSE_ACERTOS",
        "ERRO_MEDIO_ACERTOS",
    ]

    for coluna in colunas_arredondar:
        df_resultado[coluna] = df_resultado[coluna].round(2)

    return df_resultado