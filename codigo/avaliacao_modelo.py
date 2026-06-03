import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from codigo.configuracoes import (COLUNA_DISCIPLINA, COLUNA_NOTA_REAL, NOMES_DISCIPLINAS)



def calcular_metricas(df_comparacao):
    df = df_comparacao.dropna(
        subset=[COLUNA_NOTA_REAL, "NOTA_ESTIMADA"]
    ).copy()

    y_real = df[COLUNA_NOTA_REAL].to_numpy()
    y_pred = df["NOTA_ESTIMADA"].to_numpy()

    correlacao_nota_estim = np.corrcoef(y_real, y_pred)[0, 1]

    if "N_ACERTOS" in df.columns:
        correlacao_acertos = np.corrcoef(
            df[COLUNA_NOTA_REAL],
            df["N_ACERTOS"],
        )[0, 1]
    else:
        correlacao_acertos = np.nan

    if "THETA_EAP" in df.columns:
        correlacao_theta = np.corrcoef(
            df[COLUNA_NOTA_REAL],
            df["THETA_EAP"],
        )[0, 1]
    else:
        correlacao_theta = np.nan

    mae = mean_absolute_error(y_real, y_pred)
    rmse = np.sqrt(mean_squared_error(y_real, y_pred))
    r2 = r2_score(y_real, y_pred)

    return {
        "ID_DISCIPLINA": "GERAL",
        "DISCIPLINA": "Geral",
        "N_ALUNOS": len(df),
        "CORRELACAO_NOTA_REAL_X_ACERTOS": correlacao_acertos,
        "CORRELACAO_NOTA_REAL_X_THETA": correlacao_theta,
        "CORRELACAO_NOTA_REAL_X_NOTA_ESTIMADA": correlacao_nota_estim,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "ERRO_ABSOLUTO_MEDIO": df["ERRO_ABSOLUTO"].mean(),
        "ERRO_ABSOLUTO_MEDIANO": df["ERRO_ABSOLUTO"].median(),
    }



def calcular_metricas_por_disciplina(df_comparacao):
    resultados = []

    for id_disciplina, df_disc in df_comparacao.groupby(COLUNA_DISCIPLINA):
        df_disc = df_disc.dropna(
            subset=[COLUNA_NOTA_REAL, "NOTA_ESTIMADA"]
        ).copy()

        if len(df_disc) < 2:
            continue

        y_real = df_disc[COLUNA_NOTA_REAL].to_numpy()
        y_pred = df_disc["NOTA_ESTIMADA"].to_numpy()

        correlacao_nota_estim = np.corrcoef(y_real, y_pred)[0, 1]

        if "N_ACERTOS" in df_disc.columns:
            correlacao_acertos = np.corrcoef(
                df_disc[COLUNA_NOTA_REAL],
                df_disc["N_ACERTOS"],
            )[0, 1]
        else:
            correlacao_acertos = np.nan

        if "THETA_EAP" in df_disc.columns:
            correlacao_theta = np.corrcoef(
                df_disc[COLUNA_NOTA_REAL],
                df_disc["THETA_EAP"],
            )[0, 1]
        else:
            correlacao_theta = np.nan

        mae = mean_absolute_error(y_real, y_pred)
        rmse = np.sqrt(mean_squared_error(y_real, y_pred))
        r2 = r2_score(y_real, y_pred)

        resultados.append(
            {
                "ID_DISCIPLINA": id_disciplina,
                "DISCIPLINA": NOMES_DISCIPLINAS.get(
                    id_disciplina, str(id_disciplina)
                ),
                "N_ALUNOS": len(df_disc),
                "CORRELACAO_NOTA_REAL_X_ACERTOS": correlacao_acertos,
                "CORRELACAO_NOTA_REAL_X_THETA": correlacao_theta,
                "CORRELACAO_NOTA_REAL_X_NOTA_ESTIMADA": correlacao_nota_estim,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
                "ERRO_ABSOLUTO_MEDIO": df_disc["ERRO_ABSOLUTO"].mean(),
                "ERRO_ABSOLUTO_MEDIANO": df_disc["ERRO_ABSOLUTO"].median(),
            }
        )

    return pd.DataFrame(resultados)



def gerar_tabela_metricas(df_comparacao):
    """
    Gera uma tabela final com métricas por disciplina e métricas gerais.
    """

    metricas_disciplinas = calcular_metricas_por_disciplina(df_comparacao)

    metricas_gerais = pd.DataFrame(
        [calcular_metricas(df_comparacao)]
    )

    tabela_metricas = pd.concat(
        [metricas_disciplinas, metricas_gerais],
        ignore_index=True,
    )

    return tabela_metricas