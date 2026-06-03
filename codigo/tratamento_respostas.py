# codigo/tratamento_respostas.py

import numpy as np
import pandas as pd

from codigo.configuracoes import (
    N_ITENS,
    VALORES_AUSENTES,
    COLUNA_ANO,
    COLUNA_ID_ALUNO,
    COLUNA_NOME,
    COLUNA_CD_UNIDADE_EDUCACAO,
    COLUNA_TIPO_ESCOLA,
    COLUNA_NOME_ESCOLA,
    COLUNA_CD_TURMA,
    COLUNA_CD_TURNO,
    COLUNA_DESC_TURNO,
    COLUNA_CD_SERIE,
    COLUNA_DESC_SERIE,
    COLUNA_NOME_TURMA,
    COLUNA_POSSUI_NEE,
    COLUNA_DESC_TP_PROVA,
    COLUNA_IN_PRESENCA,
    COLUNA_ID_CADERNO,
    COLUNA_RESPOSTA,
    COLUNA_GABARITO,
    COLUNA_DISCIPLINA,
)

from codigo.utilidades import normalizar_texto


def quebrar_string_em_itens(texto, n_itens=N_ITENS):
    if pd.isna(texto):
        return [np.nan] * n_itens

    texto = str(texto).strip()
    itens = list(texto)

    if len(itens) < n_itens:
        itens = itens + [np.nan] * (n_itens - len(itens))

    if len(itens) > n_itens:
        itens = itens[:n_itens]

    return itens


def resposta_ausente(resposta):
    if pd.isna(resposta):
        return True

    resposta = normalizar_texto(resposta)

    return resposta in VALORES_AUSENTES


def corrigir_resposta_individual(resposta_aluno, resposta_gabarito):
    if resposta_ausente(resposta_aluno):
        return np.nan

    resposta_aluno = normalizar_texto(resposta_aluno)
    resposta_gabarito = normalizar_texto(resposta_gabarito)

    if pd.isna(resposta_gabarito):
        return np.nan

    return 1 if resposta_aluno == resposta_gabarito else 0


def corrigir_linha_respostas(tx_resposta, gabarito, n_itens=N_ITENS):
    respostas = quebrar_string_em_itens(tx_resposta, n_itens=n_itens)
    gabaritos = quebrar_string_em_itens(gabarito, n_itens=n_itens)

    corrigidas = [
        corrigir_resposta_individual(resp, gab)
        for resp, gab in zip(respostas, gabaritos)
    ]

    return corrigidas


def criar_matriz_01_na(df_respostas, id_disciplina=None):
    df = df_respostas.copy()

    if id_disciplina is not None:
        df = df[df[COLUNA_DISCIPLINA] == id_disciplina].copy()

    if df.empty:
        return pd.DataFrame()

    colunas_itens = [f"Q{i}" for i in range(1, N_ITENS + 1)]

    matriz = df.apply(
        lambda linha: corrigir_linha_respostas(
            linha[COLUNA_RESPOSTA],
            linha[COLUNA_GABARITO],
            n_itens=N_ITENS,
        ),
        axis=1,
        result_type="expand",
    )

    matriz.columns = colunas_itens

    colunas_identificacao = [
        COLUNA_ANO,
        COLUNA_ID_ALUNO,
        COLUNA_NOME,
        COLUNA_CD_UNIDADE_EDUCACAO,
        COLUNA_TIPO_ESCOLA,
        COLUNA_NOME_ESCOLA,
        COLUNA_CD_TURMA,
        COLUNA_CD_TURNO,
        COLUNA_DESC_TURNO,
        COLUNA_CD_SERIE,
        COLUNA_DESC_SERIE,
        COLUNA_NOME_TURMA,
        COLUNA_POSSUI_NEE,
        COLUNA_DESC_TP_PROVA,
        COLUNA_IN_PRESENCA,
        COLUNA_ID_CADERNO,
        COLUNA_GABARITO,
        COLUNA_RESPOSTA,
        COLUNA_DISCIPLINA,
    ]

    colunas_identificacao = [
        coluna for coluna in colunas_identificacao if coluna in df.columns
    ]

    df_matriz = pd.concat(
        [
            df[colunas_identificacao].reset_index(drop=True),
            matriz.reset_index(drop=True),
        ],
        axis=1,
    )

    return df_matriz


def remover_alunos_sem_respostas_validas(df_matriz):
    if df_matriz.empty:
        return df_matriz.copy(), df_matriz.copy()

    colunas_itens = [f"Q{i}" for i in range(1, N_ITENS + 1)]

    mascara_valido = df_matriz[colunas_itens].notna().any(axis=1)

    df_validos = df_matriz[mascara_valido].copy()
    df_removidos = df_matriz[~mascara_valido].copy()

    return df_validos, df_removidos


def preparar_matriz_por_disciplina(df_respostas, id_disciplina):
    df_matriz = criar_matriz_01_na(
        df_respostas=df_respostas,
        id_disciplina=id_disciplina,
    )

    df_validos, df_removidos = remover_alunos_sem_respostas_validas(df_matriz)

    if not df_validos.empty:
        exemplo = df_validos.iloc[0]

        print("\nDiagnóstico da matriz de respostas:")
        print(f"ID_DISCIPLINA usado: {id_disciplina}")
        print(f"Quantidade de linhas válidas: {len(df_validos):,}")
        print(f"ID_CADERNO exemplo: {exemplo.get(COLUNA_ID_CADERNO, 'N/A')}")
        print(f"Gabarito exemplo: {exemplo.get(COLUNA_GABARITO, 'N/A')}")
        print(f"Resposta exemplo: {exemplo.get(COLUNA_RESPOSTA, 'N/A')}")
        print(
            "Primeiras 10 questões corrigidas:",
            exemplo[[f"Q{i}" for i in range(1, 11)]].tolist(),
        )

    return df_validos, df_removidos