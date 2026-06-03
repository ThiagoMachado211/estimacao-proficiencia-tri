# listar_codigos_prova_enem.py

import pandas as pd
from pathlib import Path


# ============================================================
# CONFIGURAÇÕES
# ============================================================

PASTA_RAIZ = Path(__file__).resolve().parent

ARQUIVO_MICRODADOS = (
    PASTA_RAIZ
    / "dados"
    / "enem2009"
    / "MICRODADOS_ENEM_2009.csv"
)

ARQUIVO_SAIDA = (
    PASTA_RAIZ
    / "resultados"
    / "tabelas"
    / "frequencia_codigos_prova_enem2009.csv"
)


COLUNAS_PROVA = {
    "CN": "CO_PROVA_CN",
    "CH": "CO_PROVA_CH",
    "LC": "CO_PROVA_LC",
    "MT": "CO_PROVA_MT",
}


def ler_csv_auto(caminho):
    """
    Lê o CSV testando separadores comuns.
    """

    for sep in [";", ",", "\t"]:
        try:
            df = pd.read_csv(
                caminho,
                sep=sep,
                dtype=str,
                encoding="latin1",
                low_memory=False,
            )

            if df.shape[1] > 1:
                return df

        except Exception:
            pass

    raise ValueError(
        "Não foi possível ler o arquivo. Verifique separador e codificação."
    )


def gerar_frequencia_codigos(df):
    """
    Gera uma tabela com:
        AREA
        CO_PROVA
        N_ALUNOS
        PERCENTUAL
    """

    resultados = []

    for area, coluna in COLUNAS_PROVA.items():

        if coluna not in df.columns:
            print(f"Aviso: coluna ausente no arquivo: {coluna}")
            continue

        freq = (
            df[coluna]
            .dropna()
            .astype(str)
            .str.strip()
            .value_counts()
            .reset_index()
        )

        freq.columns = ["CO_PROVA", "N_ALUNOS"]

        freq["AREA"] = area

        total_area = freq["N_ALUNOS"].sum()

        freq["PERCENTUAL"] = (
            100 * freq["N_ALUNOS"] / total_area
        ).round(2)

        resultados.append(freq)

    if not resultados:
        return pd.DataFrame(
            columns=["AREA", "CO_PROVA", "N_ALUNOS", "PERCENTUAL"]
        )

    df_freq = pd.concat(resultados, ignore_index=True)

    df_freq = df_freq[
        ["AREA", "CO_PROVA", "N_ALUNOS", "PERCENTUAL"]
    ].sort_values(
        ["AREA", "N_ALUNOS"],
        ascending=[True, False],
    )

    return df_freq


def main():

    print("=" * 70)
    print("FREQUÊNCIA DOS CÓDIGOS DE PROVA - ENEM")
    print("=" * 70)

    print(f"\nLendo arquivo:")
    print(ARQUIVO_MICRODADOS)

    df = ler_csv_auto(ARQUIVO_MICRODADOS)

    df.columns = df.columns.astype(str).str.strip()

    print(f"\nTotal de linhas lidas: {len(df):,}")

    df_freq = gerar_frequencia_codigos(df)

    print("\nFrequência dos códigos de prova:")
    print(df_freq.to_string(index=False))

    print("\nTop 5 códigos por área:")
    print(
        df_freq
        .groupby("AREA", group_keys=False)
        .head(5)
        .to_string(index=False)
    )

    ARQUIVO_SAIDA.parent.mkdir(parents=True, exist_ok=True)

    df_freq.to_csv(
        ARQUIVO_SAIDA,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\nArquivo salvo em:")
    print(ARQUIVO_SAIDA)


if __name__ == "__main__":
    main()