# codigo/utilidades.py

import unicodedata
import pandas as pd


def criar_pastas(*pastas):
    """
    Cria as pastas informadas, caso ainda não existam.
    """
    for pasta in pastas:
        pasta.mkdir(parents=True, exist_ok=True)


def normalizar_texto(valor):
    """
    Padroniza textos removendo espaços, acentos e colocando em maiúsculas.
    """
    if pd.isna(valor):
        return valor

    texto = str(valor).strip().upper()

    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(c for c in texto if not unicodedata.combining(c))

    return texto


def salvar_csv(df, caminho, indice=False):
    """
    Salva um DataFrame em CSV com codificação UTF-8.
    """
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=indice, encoding="utf-8-sig")


def verificar_colunas(df, colunas_obrigatorias, nome_arquivo="arquivo"):
    """
    Verifica se todas as colunas obrigatórias existem no DataFrame.
    """
    colunas_faltantes = [
        coluna for coluna in colunas_obrigatorias if coluna not in df.columns
    ]

    if colunas_faltantes:
        raise ValueError(
            f"As seguintes colunas estão ausentes em {nome_arquivo}: "
            f"{colunas_faltantes}"
        )
