import pandas as pd
from codigo.utilidades import verificar_colunas
from codigo.configuracoes import (
    ARQUIVO_RESPOSTAS_DIA1,
    ARQUIVO_RESPOSTAS_DIA2,
    ARQUIVO_PARAMETROS,
    ARQUIVO_NOTAS_REAIS,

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

    COLUNA_PARAM_POSICAO,
    COLUNA_PARAM_A,
    COLUNA_PARAM_B,
    COLUNA_PARAM_C,

    COLUNA_NOTA_ID_ALUNO,
    COLUNA_NOTA_DISCIPLINA,
    COLUNA_NOTA_REAL,
)





def converter_parametro_numerico(serie):
    return pd.to_numeric(
        serie.astype(str)
        .str.strip()
        .str.replace(",", ".", regex=False),
        errors="coerce"
    )


def ler_respostas():
    """
    Lê os arquivos de respostas do Dia 1 e Dia 2 e junta tudo em uma única base.

    Colunas esperadas:
        ANO, INSC, NOME, CD_UNIDADE_EDUCACAO, TIPO_ESCOLA,
        NOME_ESCOLA, CD_TURMA, CD_TURNO, DESC_TURNO,
        CD_SERIE, DESC_SERIE, NOME_TURMA, POSSUI_NEE,
        DESC_TP_PROVA, IN_PRESENCA, ID_CADERNO,
        GABARITO, TX_RESPOSTA, ID_DISCIPLINA
    """

    df_dia1 = pd.read_csv(ARQUIVO_RESPOSTAS_DIA1, sep=",", dtype=str)
    df_dia2 = pd.read_csv(ARQUIVO_RESPOSTAS_DIA2, sep=",", dtype=str)

    df_dia1["DIA_PROVA"] = 1
    df_dia2["DIA_PROVA"] = 2

    df = pd.concat([df_dia1, df_dia2], ignore_index=True)

    colunas_obrigatorias = [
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

    verificar_colunas(
        df,
        colunas_obrigatorias,
        "arquivos de respostas",
    )

    df[COLUNA_DISCIPLINA] = df[COLUNA_DISCIPLINA].astype(int)
    df[COLUNA_ANO] = df[COLUNA_ANO].astype(int)

    return df


def ler_parametros():
    """
    Lê o arquivo com os parâmetros dos itens.
    """

    df = pd.read_excel(ARQUIVO_PARAMETROS, sheet_name="Planilha1")

    df.columns = df.columns.astype(str).str.strip()

    verificar_colunas(
        df,
        [
            COLUNA_PARAM_POSICAO,
            COLUNA_PARAM_A,
            COLUNA_PARAM_B,
            COLUNA_PARAM_C,
        ],
        "arquivo de parâmetros dos itens",
    )

    df[COLUNA_PARAM_POSICAO] = pd.to_numeric(
        df[COLUNA_PARAM_POSICAO],
        errors="coerce",
    )

    for coluna in [COLUNA_PARAM_A, COLUNA_PARAM_B, COLUNA_PARAM_C]:
        df[coluna] = converter_parametro_numerico(df[coluna])

#    df = df.dropna(
#        subset=[
#            COLUNA_PARAM_POSICAO,
#            COLUNA_PARAM_A,
#            COLUNA_PARAM_B,
#            COLUNA_PARAM_C,
#        ]
#    ).copy()

    df[COLUNA_PARAM_POSICAO] = df[COLUNA_PARAM_POSICAO].astype(int)

    return df


def ler_notas_reais():
    """
    Lê o arquivo com as notas reais dos estudantes.
    """

    df = pd.read_csv(ARQUIVO_NOTAS_REAIS, sep=";", dtype=str)

    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
        .str.replace("Padrão ", "", regex=False)
        .str.replace("Padrao ", "", regex=False)
    )

    verificar_colunas(
        df,
        [
            COLUNA_NOTA_ID_ALUNO,
            COLUNA_NOTA_DISCIPLINA,
            COLUNA_NOTA_REAL,
        ],
        "arquivo de notas reais",
    )

    df[COLUNA_NOTA_DISCIPLINA] = pd.to_numeric(
        df[COLUNA_NOTA_DISCIPLINA],
        errors="coerce",
    )

    df[COLUNA_NOTA_REAL] = (
        df[COLUNA_NOTA_REAL]
        .astype(str)
        .str.strip()
        .str.replace(",", ".", regex=False)
    )

    df[COLUNA_NOTA_REAL] = pd.to_numeric(
        df[COLUNA_NOTA_REAL],
        errors="coerce",
    )

    df = df.dropna(
        subset=[
            COLUNA_NOTA_ID_ALUNO,
            COLUNA_NOTA_DISCIPLINA,
            COLUNA_NOTA_REAL,
        ]
    ).copy()

    df[COLUNA_NOTA_DISCIPLINA] = df[COLUNA_NOTA_DISCIPLINA].astype(int)

    return df