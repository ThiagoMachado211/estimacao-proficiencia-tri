# codigo/leitura_enem2009.py

import pandas as pd
import numpy as np

from codigo.configuracoes import (
    PASTA_RAIZ,
    COLUNA_ID_ALUNO,
    COLUNA_DISCIPLINA,
    COLUNA_NOTA_REAL,
    COLUNA_PARAM_POSICAO,
    COLUNA_PARAM_A,
    COLUNA_PARAM_B,
    COLUNA_PARAM_C,
    N_ITENS,
)


PASTA_ENEM2009 = PASTA_RAIZ / "dados" / "enem2009"

ARQUIVO_MICRODADOS_ENEM2009 = PASTA_ENEM2009 / "MICRODADOS_ENEM_2009.csv"
ARQUIVO_ITENS_ENEM2009 = PASTA_ENEM2009 / "ITENS_PROVA_2009.csv"


MAPA_AREAS = {
    1: {
        "sigla": "CH",
        "col_respostas": "TX_RESPOSTAS_CH",
        "col_gabarito": "TX_GABARITO_CH",
        "col_nota": "NU_NOTA_CH",
        "col_prova": "CO_PROVA_CH",
        "col_presenca": "TP_PRESENCA_CH",
    },
    2: {
        "sigla": "CN",
        "col_respostas": "TX_RESPOSTAS_CN",
        "col_gabarito": "TX_GABARITO_CN",
        "col_nota": "NU_NOTA_CN",
        "col_prova": "CO_PROVA_CN",
        "col_presenca": "TP_PRESENCA_CN",
    },
    3: {
        "sigla": "LC",
        "col_respostas": "TX_RESPOSTAS_LC",
        "col_gabarito": "TX_GABARITO_LC",
        "col_nota": "NU_NOTA_LC",
        "col_prova": "CO_PROVA_LC",
        "col_presenca": "TP_PRESENCA_LC",
    },
    4: {
        "sigla": "MT",
        "col_respostas": "TX_RESPOSTAS_MT",
        "col_gabarito": "TX_GABARITO_MT",
        "col_nota": "NU_NOTA_MT",
        "col_prova": "CO_PROVA_MT",
        "col_presenca": "TP_PRESENCA_MT",
    },
}


def ler_csv_auto(caminho, dtype=str):
    for sep in [";", ",", "\t"]:
        try:
            df = pd.read_csv(
                caminho,
                sep=sep,
                dtype=dtype,
                encoding="latin1",
                low_memory=False,
            )

            if df.shape[1] > 1:
                return df

        except Exception:
            pass

    return pd.read_csv(
        caminho,
        dtype=dtype,
        encoding="latin1",
        low_memory=False,
    )


def normalizar_numero(serie):
    return pd.to_numeric(
        serie.astype(str)
        .str.strip()
        .str.replace(",", ".", regex=False),
        errors="coerce",
    )


def quebrar_respostas(texto, n_itens=N_ITENS):
    if pd.isna(texto):
        return [np.nan] * n_itens

    texto = str(texto).strip()
    itens = list(texto)

    if len(itens) < n_itens:
        itens = itens + [np.nan] * (n_itens - len(itens))

    if len(itens) > n_itens:
        itens = itens[:n_itens]

    return itens


def resposta_ausente(valor):
    if pd.isna(valor):
        return True

    valor = str(valor).strip().upper()

    return valor in ["", ".", "*", " "]


def corrigir_respostas_enem2009(tx_respostas, tx_gabarito):
    respostas = quebrar_respostas(tx_respostas)
    gabarito = quebrar_respostas(tx_gabarito)

    corrigidas = []

    for r, g in zip(respostas, gabarito):
        if resposta_ausente(r):
            corrigidas.append(np.nan)
        else:
            corrigidas.append(
                1 if str(r).upper() == str(g).upper() else 0
            )

    return corrigidas


def ler_microdados_enem2009():
    df = ler_csv_auto(ARQUIVO_MICRODADOS_ENEM2009)
    df.columns = df.columns.astype(str).str.strip()
    return df


def ler_itens_enem2009():
    df = ler_csv_auto(ARQUIVO_ITENS_ENEM2009)
    df.columns = df.columns.astype(str).str.strip()

    df["SG_AREA"] = df["SG_AREA"].astype(str).str.upper().str.strip()

    df["CO_POSICAO"] = pd.to_numeric(
        df["CO_POSICAO"],
        errors="coerce",
    )

    for coluna in ["NU_PARAM_A", "NU_PARAM_B", "NU_PARAM_C"]:
        df[coluna] = normalizar_numero(df[coluna])

    return df


def gerar_frequencia_codigos_prova(df_microdados):
    configuracoes = [
        ("CH", "CO_PROVA_CH"),
        ("CN", "CO_PROVA_CN"),
        ("LC", "CO_PROVA_LC"),
        ("MT", "CO_PROVA_MT"),
    ]

    resultados = []

    for area, coluna in configuracoes:
        if coluna not in df_microdados.columns:
            continue

        freq = (
            df_microdados[coluna]
            .dropna()
            .astype(str)
            .value_counts()
            .reset_index()
        )

        freq.columns = ["CO_PROVA", "N_ALUNOS"]
        freq["AREA"] = area

        resultados.append(freq)

    if not resultados:
        return pd.DataFrame(
            columns=["AREA", "CO_PROVA", "N_ALUNOS"]
        )

    df_freq = pd.concat(resultados, ignore_index=True)

    df_freq = df_freq[
        ["AREA", "CO_PROVA", "N_ALUNOS"]
    ].sort_values(
        ["AREA", "N_ALUNOS"],
        ascending=[True, False],
    )

    return df_freq


def preparar_matriz_enem2009_por_area(df_microdados, id_disciplina):
    info = MAPA_AREAS[id_disciplina]

    col_respostas = info["col_respostas"]
    col_gabarito = info["col_gabarito"]
    col_nota = info["col_nota"]
    col_prova = info["col_prova"]
    col_presenca = info["col_presenca"]

    colunas_obrigatorias = [
        "NU_INSCRICAO",
        col_respostas,
        col_gabarito,
        col_nota,
        col_prova,
        col_presenca,
    ]

    faltantes = [
        col for col in colunas_obrigatorias
        if col not in df_microdados.columns
    ]

    if faltantes:
        raise ValueError(
            f"Colunas ausentes nos microdados ENEM 2009: {faltantes}"
        )

    df = df_microdados.copy()

    df[col_presenca] = pd.to_numeric(
        df[col_presenca],
        errors="coerce",
    )

    df = df[df[col_presenca] == 1].copy()

    df[col_nota] = normalizar_numero(df[col_nota])

    df = df.dropna(subset=[col_nota]).copy()

    colunas_itens = [f"Q{i}" for i in range(1, N_ITENS + 1)]

    matriz = df.apply(
        lambda linha: corrigir_respostas_enem2009(
            linha[col_respostas],
            linha[col_gabarito],
        ),
        axis=1,
        result_type="expand",
    )

    matriz.columns = colunas_itens

    df_saida = pd.concat(
        [
            df[
                [
                    "NU_INSCRICAO",
                    col_prova,
                    col_nota,
                ]
            ].reset_index(drop=True),
            matriz.reset_index(drop=True),
        ],
        axis=1,
    )

    df_saida = df_saida.rename(
        columns={
            "NU_INSCRICAO": COLUNA_ID_ALUNO,
            col_nota: COLUNA_NOTA_REAL,
            col_prova: "CO_PROVA",
        }
    )

    df_saida[COLUNA_DISCIPLINA] = id_disciplina

    colunas_ordenadas = [
        COLUNA_ID_ALUNO,
        COLUNA_DISCIPLINA,
        "CO_PROVA",
        COLUNA_NOTA_REAL,
    ] + colunas_itens

    return df_saida[colunas_ordenadas]


def preparar_parametros_enem2009_por_area(
    df_itens,
    id_disciplina,
    co_prova=None,
):
    sigla = MAPA_AREAS[id_disciplina]["sigla"]

    df = df_itens[df_itens["SG_AREA"] == sigla].copy()

    if co_prova is not None:
        df = df[
            df["CO_PROVA"].astype(str) == str(co_prova)
        ].copy()

    df = df.sort_values("CO_POSICAO").copy()

    df = df.rename(
        columns={
            "SG_AREA": "GRANDE_AREA",
            "CO_POSICAO": COLUNA_PARAM_POSICAO,
            "TX_GABARITO": "GAB",
            "NU_PARAM_A": COLUNA_PARAM_A,
            "NU_PARAM_B": COLUNA_PARAM_B,
            "NU_PARAM_C": COLUNA_PARAM_C,
        }
    )

    colunas = [
        "GRANDE_AREA",
        "CO_PROVA",
        COLUNA_PARAM_POSICAO,
        "GAB",
        COLUNA_PARAM_A,
        COLUNA_PARAM_B,
        COLUNA_PARAM_C,
    ]

    colunas = [col for col in colunas if col in df.columns]

    return df[colunas].copy()


def preparar_notas_reais_enem2009(df_matriz):
    return df_matriz[
        [
            COLUNA_ID_ALUNO,
            COLUNA_DISCIPLINA,
            COLUNA_NOTA_REAL,
        ]
    ].copy()