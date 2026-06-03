# codigo/estimacao_eap.py

import time
import numpy as np
import pandas as pd

from scipy.stats import norm

from codigo.configuracoes import (
    N_ITENS,
    THETA_MIN,
    THETA_MAX,
    N_PONTOS_QUADRATURA,
    MEDIA_PRIOR,
    DESVIO_PRIOR,
    TAMANHO_BLOCO_EAP,
    COLUNA_ID_ALUNO,
    COLUNA_NOME,
    COLUNA_DISCIPLINA,
    COLUNA_PARAM_POSICAO,
    COLUNA_PARAM_A,
    COLUNA_PARAM_B,
    COLUNA_PARAM_C,
)


def filtrar_parametros_disciplina(df_parametros, id_disciplina):
    mapa = {
        1: "CH",
        2: "CN",
        3: "LC",
        4: "MT",
    }

    sigla = mapa[id_disciplina]

    df = df_parametros.copy()
    df["GRANDE_AREA"] = df["GRANDE_AREA"].astype(str).str.upper().str.strip()

    if sigla == "LC":
        df = df[
            (df["GRANDE_AREA"] == "LP")
            | (df["GRANDE_AREA"].str.contains("LE", na=False))
        ].copy()
    else:
        df = df[df["GRANDE_AREA"] == sigla].copy()

    df = df.sort_values(COLUNA_PARAM_POSICAO).copy()

    return df


def matriz_probabilidades_3pl(grade_theta, a, b, c):
    theta = grade_theta[:, None]

    expoente = -a[None, :] * (theta - b[None, :])
    expoente = np.clip(expoente, -30, 30)

    p = c[None, :] + (1 - c[None, :]) / (1 + np.exp(expoente))
    p = np.clip(p, 1e-9, 1 - 1e-9)

    return p


def estimar_theta_eap_vetorizado(
    matriz_respostas,
    parametros,
    grade_theta,
    pesos_prior,
    tamanho_bloco=TAMANHO_BLOCO_EAP,
):
    a = parametros[COLUNA_PARAM_A].to_numpy(dtype=float)
    b = parametros[COLUNA_PARAM_B].to_numpy(dtype=float)
    c = parametros[COLUNA_PARAM_C].to_numpy(dtype=float)

    p = matriz_probabilidades_3pl(
        grade_theta=grade_theta,
        a=a,
        b=b,
        c=c,
    )

    log_p = np.log(p)
    log_1mp = np.log(1 - p)

    n_alunos = matriz_respostas.shape[0]
    thetas_estimados = np.full(n_alunos, np.nan)

    inicio = time.time()

    for inicio_bloco in range(0, n_alunos, tamanho_bloco):
        fim_bloco = min(inicio_bloco + tamanho_bloco, n_alunos)

        bloco = matriz_respostas[inicio_bloco:fim_bloco, :]
        mascara_validas = ~np.isnan(bloco)
        bloco_zero = np.nan_to_num(bloco, nan=0.0)

        log_lik = (
            bloco_zero @ log_p.T
            + (mascara_validas.astype(float) - bloco_zero) @ log_1mp.T
        )

        tem_resposta = mascara_validas.any(axis=1)

        log_posterior = log_lik + np.log(pesos_prior)[None, :]
        log_posterior = log_posterior - np.max(
            log_posterior,
            axis=1,
            keepdims=True,
        )

        posterior = np.exp(log_posterior)
        posterior = posterior / posterior.sum(axis=1, keepdims=True)

        theta_eap = posterior @ grade_theta
        theta_eap[~tem_resposta] = np.nan

        thetas_estimados[inicio_bloco:fim_bloco] = theta_eap

        processados = fim_bloco
        tempo_decorrido = time.time() - inicio
        tempo_por_aluno = tempo_decorrido / processados
        tempo_restante = tempo_por_aluno * (n_alunos - processados)

        print(
            f"Processados {processados:,}/{n_alunos:,} alunos "
            f"({processados / n_alunos * 100:.2f}%) | "
            f"Tempo: {tempo_decorrido / 60:.1f} min | "
            f"Restante: {tempo_restante / 60:.1f} min"
        )

    return thetas_estimados


def estimar_proficiencias_eap(df_matriz, df_parametros, id_disciplina):
    parametros = filtrar_parametros_disciplina(
        df_parametros=df_parametros,
        id_disciplina=id_disciplina,
    )

    parametros = parametros.sort_values(COLUNA_PARAM_POSICAO).copy()

    print("\nDiagnóstico dos parâmetros usados:")
    print(f"ID_DISCIPLINA: {id_disciplina}")
    print(f"Total de linhas filtradas: {len(parametros)}")

    if "GRANDE_AREA" in parametros.columns:
        print(parametros["GRANDE_AREA"].value_counts())

    if "GAB" in parametros.columns:
        print(
            parametros[
                ["POSICAO_PROVA", "GRANDE_AREA", "GAB",
                 COLUNA_PARAM_A, COLUNA_PARAM_B, COLUNA_PARAM_C]
            ].head(50)
        )

    colunas_todas = [f"Q{i}" for i in range(1, N_ITENS + 1)]
    colunas_todas = [col for col in colunas_todas if col in df_matriz.columns]

    matriz_total = df_matriz[colunas_todas].to_numpy(dtype=float)

    n_validas_total = np.sum(~np.isnan(matriz_total), axis=1)
    n_acertos_total = np.nansum(matriz_total, axis=1)

    parametros_validos = parametros.dropna(
        subset=[
            COLUNA_PARAM_A,
            COLUNA_PARAM_B,
            COLUNA_PARAM_C,
        ]
    ).copy()

    parametros_validos = parametros_validos.sort_values(COLUNA_PARAM_POSICAO).copy()
    parametros_validos = parametros_validos.reset_index(drop=True)

    parametros_validos["POSICAO_RELATIVA"] = (
        parametros_validos[COLUNA_PARAM_POSICAO]
        - parametros[COLUNA_PARAM_POSICAO].min()
        + 1
    )

    parametros_validos["COLUNA_Q"] = parametros_validos["POSICAO_RELATIVA"].apply(
        lambda x: f"Q{int(x)}"
    )

    parametros_validos = parametros_validos[
        parametros_validos["COLUNA_Q"].isin(df_matriz.columns)
    ].copy()

    colunas_tri = parametros_validos["COLUNA_Q"].tolist()

    print(f"\nItens da prova: {N_ITENS}")
    print(f"Itens da disciplina no arquivo de parâmetros: {len(parametros)}")
    print(f"Itens com parâmetros válidos usados no EAP: {len(colunas_tri)}")
    print(f"Colunas usadas no EAP: {colunas_tri}")

    if len(colunas_tri) == 0:
        raise ValueError(
            f"Nenhum item com parâmetro válido foi encontrado "
            f"para a disciplina {id_disciplina}."
        )

    matriz_tri = df_matriz[colunas_tri].to_numpy(dtype=float)

    grade_theta = np.linspace(
        THETA_MIN,
        THETA_MAX,
        N_PONTOS_QUADRATURA,
    )

    pesos_prior = norm.pdf(
        grade_theta,
        loc=MEDIA_PRIOR,
        scale=DESVIO_PRIOR,
    )
    pesos_prior = pesos_prior / pesos_prior.sum()

    theta_eap = estimar_theta_eap_vetorizado(
        matriz_respostas=matriz_tri,
        parametros=parametros_validos,
        grade_theta=grade_theta,
        pesos_prior=pesos_prior,
    )

    n_validas_tri = np.sum(~np.isnan(matriz_tri), axis=1)
    n_acertos_tri = np.nansum(matriz_tri, axis=1)

    colunas_identificacao = [
        coluna
        for coluna in [
            COLUNA_ID_ALUNO,
            COLUNA_NOME,
            COLUNA_DISCIPLINA,
        ]
        if coluna in df_matriz.columns
    ]

    df_resultados = df_matriz[colunas_identificacao].copy()

    df_resultados["THETA_EAP"] = theta_eap

    df_resultados["N_RESPOSTAS_VALIDAS_TRI"] = n_validas_tri.astype(int)
    df_resultados["N_ACERTOS_TRI"] = n_acertos_tri.astype(int)

    df_resultados["N_RESPOSTAS_VALIDAS_TOTAL"] = n_validas_total.astype(int)
    df_resultados["N_ACERTOS_TOTAL"] = n_acertos_total.astype(int)

    df_resultados["N_RESPOSTAS_VALIDAS"] = df_resultados[
        "N_RESPOSTAS_VALIDAS_TOTAL"
    ]
    df_resultados["N_ACERTOS"] = df_resultados["N_ACERTOS_TOTAL"]

    df_resultados["N_ITENS_COM_PARAMETROS"] = len(colunas_tri)

    print("\nCorrelação interna N_ACERTOS_TOTAL x THETA_EAP:")
    print(df_resultados[["N_ACERTOS_TOTAL", "N_ACERTOS_TRI", "THETA_EAP"]].corr())

    return df_resultados