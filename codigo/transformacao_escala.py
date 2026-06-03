# codigo/transformacao_escala.py

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from codigo.configuracoes import (COLUNA_ID_ALUNO, COLUNA_DISCIPLINA, COLUNA_NOTA_ID_ALUNO, COLUNA_NOTA_DISCIPLINA, COLUNA_NOTA_REAL)



def juntar_proficiencias_com_notas(df_proficiencias, df_notas_reais):
    """
    Junta as proficiências estimadas com as notas reais.

    Chaves:
        INSC
        ID_DISCIPLINA
    """

    df = df_proficiencias.merge(
        df_notas_reais,
        left_on=[COLUNA_ID_ALUNO, COLUNA_DISCIPLINA],
        right_on=[COLUNA_NOTA_ID_ALUNO, COLUNA_NOTA_DISCIPLINA],
        how="inner",
    )

    return df


def ajustar_escala_linear(df_comparacao):
    """
    Ajusta a escala theta para a escala das notas reais.

    Modelo:
        NOTA_REAL = INTERCEPTO + INCLINACAO * THETA_EAP
    """

    df = df_comparacao.copy()

    df = df.dropna(subset=["THETA_EAP", COLUNA_NOTA_REAL]).copy()

    if df.empty:
        raise ValueError(
            "Não há dados válidos para ajustar a escala linear."
        )

    x = df[["THETA_EAP"]].to_numpy()
    y = df[COLUNA_NOTA_REAL].to_numpy()

    modelo = LinearRegression()
    modelo.fit(x, y)

    intercepto = float(modelo.intercept_)
    inclinacao = float(modelo.coef_[0])

    df["NOTA_ESTIMADA"] = modelo.predict(x)

    coeficientes = {
        "INTERCEPTO": intercepto,
        "INCLINACAO": inclinacao,
    }

    return df, coeficientes


def aplicar_escala_linear(df_proficiencias, intercepto, inclinacao):
    """
    Aplica uma escala linear já conhecida.

    Útil quando os coeficientes foram ajustados em uma base de treino
    e depois aplicados em outra base.
    """

    df = df_proficiencias.copy()

    df["NOTA_ESTIMADA"] = (
        intercepto + inclinacao * df["THETA_EAP"]
    )

    return df


def ajustar_escala_por_disciplina(df_proficiencias, df_notas_reais):
    """
    Ajusta a escala separadamente para cada disciplina.

    Retorna:
        df_comparacao_final
        df_coeficientes
    """

    resultados = []
    coeficientes = []

    disciplinas = sorted(
        df_proficiencias[COLUNA_DISCIPLINA]
        .dropna()
        .unique()
    )

    for id_disciplina in disciplinas:

        df_prof_disc = df_proficiencias[
            df_proficiencias[COLUNA_DISCIPLINA] == id_disciplina
        ].copy()

        df_notas_disc = df_notas_reais[
            df_notas_reais[COLUNA_NOTA_DISCIPLINA] == id_disciplina
        ].copy()

        df_junto = juntar_proficiencias_com_notas(
            df_proficiencias=df_prof_disc,
            df_notas_reais=df_notas_disc,
        )

        if df_junto.empty:
            print(
                f"Aviso: não há notas reais para a disciplina "
                f"{id_disciplina}."
            )
            continue

        try:
            df_ajustado, coef = ajustar_escala_linear(df_junto)
        except ValueError as erro:
            print(
                f"Aviso: não foi possível ajustar a escala da disciplina "
                f"{id_disciplina}: {erro}"
            )
            continue

        coef["ID_DISCIPLINA"] = id_disciplina
        coef["N_ALUNOS"] = len(df_ajustado)

        resultados.append(df_ajustado)
        coeficientes.append(coef)

    if resultados:
        df_comparacao_final = pd.concat(
            resultados,
            ignore_index=True,
        )
    else:
        df_comparacao_final = pd.DataFrame()

    df_coeficientes = pd.DataFrame(coeficientes)

    return df_comparacao_final, df_coeficientes


def ajustar_escala_por_acertos(df_comparacao):
    """
    Estima a nota usando apenas o número de acertos.
    """

    df = df_comparacao.copy()

    x = df[["N_ACERTOS_TOTAL"]].to_numpy()
    y = df[COLUNA_NOTA_REAL].to_numpy()

    modelo = LinearRegression()
    modelo.fit(x, y)

    df["NOTA_ESTIMADA_ACERTOS"] = modelo.predict(x)

    print("\nModelo por acertos:")
    print(
        f"Nota = {modelo.intercept_:.4f} + "
        f"{modelo.coef_[0]:.4f} * Acertos"
    )

    return df



def calcular_erro(df_comparacao):
    """
    Calcula erro e erro absoluto.

    ERRO = NOTA_ESTIMADA - NOTA_REAL
    """

    df = df_comparacao.copy()

    if df.empty:
        return df

    df["ERRO"] = df["NOTA_ESTIMADA"] - df[COLUNA_NOTA_REAL]
    df["ERRO_ABSOLUTO"] = np.abs(df["ERRO"])

    return df