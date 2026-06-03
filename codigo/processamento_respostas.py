import numpy as np
import pandas as pd

AUSENTES = {"", " ", "P", "R", "NA", "N/A", "NAN", "*", ".", "-", None}



def quebrar_string_respostas(serie: pd.Series, n_itens: int | None = None, prefixo: str = "Q") -> pd.DataFrame:
    """Transforma uma string ABCDEP... em colunas Q1, Q2, ..."""
    s = serie.fillna("").astype(str).str.strip()
    if n_itens is None:
        n_itens = int(s.str.len().max())
    dados = {f"{prefixo}{i+1}": s.str[i].fillna("") for i in range(n_itens)}
    return pd.DataFrame(dados, index=serie.index)


def obter_gabarito_por_linha(df_respostas: pd.DataFrame, coluna_gabarito="GABARITO", n_itens: int | None = None) -> pd.DataFrame:
    """Quebra a coluna GABARITO em G1, G2, ... preservando um gabarito por aluno/caderno."""
    gab = quebrar_string_respostas(df_respostas[coluna_gabarito], n_itens=n_itens, prefixo="G")
    return gab


def matriz_01_na(df_respostas_quebradas: pd.DataFrame, df_gabarito_quebrado: pd.DataFrame) -> pd.DataFrame:
    """Converte respostas em 1=acerto, 0=erro, NaN=ausente/anulada/não apresentada."""
    resp = df_respostas_quebradas.astype(str).apply(lambda col: col.str.strip().str.upper())
    gab = df_gabarito_quebrado.astype(str).apply(lambda col: col.str.strip().str.upper())

    # Alinha nomes Q1..Qn e G1..Gn por posição
    out = pd.DataFrame(index=resp.index)
    for i, col_resp in enumerate(resp.columns):
        col_gab = gab.columns[i]
        r = resp[col_resp]
        g = gab[col_gab]
        aus = r.isin(AUSENTES) | g.isin(AUSENTES)
        out[col_resp] = np.where(aus, np.nan, np.where(r == g, 1.0, 0.0))
    return out


def remover_alunos_tudo_na(df_base: pd.DataFrame, colunas_itens: list[str]) -> pd.DataFrame:
    """Remove estudantes sem nenhuma resposta válida nos itens selecionados."""
    return df_base.loc[~df_base[colunas_itens].isna().all(axis=1)].reset_index(drop=True)


def preparar_respostas(df_respostas: pd.DataFrame, coluna_respostas="TX_RESPOSTA", coluna_gabarito="GABARITO", n_itens=None):
    resp = quebrar_string_respostas(df_respostas[coluna_respostas], n_itens=n_itens, prefixo="Q")
    gab = obter_gabarito_por_linha(df_respostas, coluna_gabarito=coluna_gabarito, n_itens=resp.shape[1])
    mat = matriz_01_na(resp, gab)
    return resp, gab, mat
