# executar_pipeline_enem2009.py

import pandas as pd

from codigo.configuracoes import (
    PASTA_TABELAS,
    PASTA_GRAFICOS,
    PASTA_DADOS_PROCESSADOS,
    NOMES_DISCIPLINAS,
)

from codigo.utilidades import criar_pastas, salvar_csv

from codigo.leitura_enem2009 import (
    ler_microdados_enem2009,
    ler_itens_enem2009,
    preparar_matriz_enem2009_por_area,
    preparar_parametros_enem2009_por_area,
    preparar_notas_reais_enem2009,
)

from codigo.estimacao_eap import estimar_proficiencias_eap

from codigo.transformacao_escala import (
    ajustar_escala_por_disciplina,
    ajustar_escala_por_acertos,
    calcular_erro,
)

from codigo.avaliacao_modelo import gerar_tabela_metricas
from codigo.analise_faixas import analisar_erros_por_faixa


# ============================================================
# CONFIGURAÇÕES DO TESTE ENEM 2009
# ============================================================

# Escolha apenas uma área por execução:
# 1 = CH
# 2 = CN
# 3 = LC
# 4 = MT
ID_DISCIPLINA_EXECUTAR = 4

# Informe aqui os códigos de prova que deseja usar.
# Exemplo:
# CODIGOS_PROVA_EXECUTAR = [109]
# CODIGOS_PROVA_EXECUTAR = [109, 110]
CODIGOS_PROVA_EXECUTAR = [109]

USAR_AMOSTRA_ENEM = True
TAMANHO_AMOSTRA_ENEM = 20000
SEMENTE_ENEM = 42


def aplicar_amostra(df, tamanho, semente):
    if len(df) <= tamanho:
        return df.copy()

    return df.sample(
        n=tamanho,
        random_state=semente,
    ).copy()


def montar_sufixo_saida(id_disciplina, codigos_prova):
    nome_area = NOMES_DISCIPLINAS[id_disciplina]
    nome_area = (
        nome_area.lower()
        .replace(" ", "_")
        .replace("ê", "e")
        .replace("é", "e")
        .replace("á", "a")
        .replace("ã", "a")
        .replace("ç", "c")
        .replace("ó", "o")
        .replace("í", "i")
    )

    codigos = "_".join(str(c) for c in codigos_prova)

    return f"{nome_area}_provas_{codigos}"


def main():

    print("=" * 70)
    print("TESTE TRI - ENEM 2009")
    print("=" * 70)

    print(
        f"\nÁrea selecionada: {ID_DISCIPLINA_EXECUTAR} - "
        f"{NOMES_DISCIPLINAS[ID_DISCIPLINA_EXECUTAR]}"
    )

    print(f"Códigos de prova selecionados: {CODIGOS_PROVA_EXECUTAR}")

    criar_pastas(
        PASTA_DADOS_PROCESSADOS,
        PASTA_TABELAS,
        PASTA_GRAFICOS,
    )

    print("\nLendo microdados e itens do ENEM 2009...")

    df_microdados = ler_microdados_enem2009()
    df_itens = ler_itens_enem2009()

    print(f"Microdados: {len(df_microdados):,}")
    print(f"Itens: {len(df_itens):,}")

    id_disciplina = ID_DISCIPLINA_EXECUTAR

    print("\nPreparando matriz de respostas da área...")

    df_matriz_area = preparar_matriz_enem2009_por_area(
        df_microdados=df_microdados,
        id_disciplina=id_disciplina,
    )

    print(f"Alunos presentes com nota na área: {len(df_matriz_area):,}")

    provas_disponiveis = sorted(
        df_matriz_area["CO_PROVA"]
        .dropna()
        .astype(str)
        .unique()
    )

    print(f"Códigos de prova disponíveis na área: {provas_disponiveis}")

    codigos_usuario = [str(c) for c in CODIGOS_PROVA_EXECUTAR]

    codigos_invalidos = [
        c for c in codigos_usuario
        if c not in provas_disponiveis
    ]

    if codigos_invalidos:
        raise ValueError(
            f"Os seguintes códigos não existem para a área selecionada: "
            f"{codigos_invalidos}. "
            f"Códigos disponíveis: {provas_disponiveis}"
        )

    proficiencias_todas = []
    notas_todas = []

    for co_prova in codigos_usuario:

        print("\n" + "." * 70)
        print(f"Processando CO_PROVA = {co_prova}")
        print("." * 70)

        df_matriz_prova = df_matriz_area[
            df_matriz_area["CO_PROVA"].astype(str) == str(co_prova)
        ].copy()

        df_parametros_prova = preparar_parametros_enem2009_por_area(
            df_itens=df_itens,
            id_disciplina=id_disciplina,
            co_prova=co_prova,
        )

        print(
            f"Alunos nesta prova antes da amostragem: "
            f"{len(df_matriz_prova):,}"
        )

        print(
            f"Itens parametrizados nesta prova: "
            f"{len(df_parametros_prova):,}"
        )

        if df_matriz_prova.empty:
            print("Nenhum aluno encontrado para esta prova. Pulando.")
            continue

        if df_parametros_prova.empty:
            print("Nenhum parâmetro encontrado para esta prova. Pulando.")
            continue

        if USAR_AMOSTRA_ENEM:
            df_matriz_prova = aplicar_amostra(
                df=df_matriz_prova,
                tamanho=TAMANHO_AMOSTRA_ENEM,
                semente=SEMENTE_ENEM,
            )

            print(
                f"Amostra utilizada nesta prova: "
                f"{len(df_matriz_prova):,} alunos"
            )

        print("Estimando proficiências...")

        df_theta = estimar_proficiencias_eap(
            df_matriz=df_matriz_prova,
            df_parametros=df_parametros_prova,
            id_disciplina=id_disciplina,
        )

        df_theta["CO_PROVA"] = co_prova

        proficiencias_todas.append(df_theta)

        df_notas_prova = preparar_notas_reais_enem2009(
            df_matriz_prova
        )

        df_notas_prova["CO_PROVA"] = co_prova

        notas_todas.append(df_notas_prova)

    if not proficiencias_todas:
        raise ValueError(
            "Nenhuma proficiência foi estimada. "
            "Verifique os códigos de prova e os parâmetros."
        )

    df_proficiencias = pd.concat(
        proficiencias_todas,
        ignore_index=True,
    )

    df_notas = pd.concat(
        notas_todas,
        ignore_index=True,
    )

    sufixo = montar_sufixo_saida(
        id_disciplina=id_disciplina,
        codigos_prova=codigos_usuario,
    )

    salvar_csv(
        df_proficiencias,
        PASTA_TABELAS / f"proficiencias_enem2009_{sufixo}.csv",
    )

    salvar_csv(
        df_notas,
        PASTA_TABELAS / f"notas_reais_enem2009_{sufixo}.csv",
    )

    print("\nAjustando escala e comparando com notas oficiais...")

    df_comparacao, df_coeficientes = ajustar_escala_por_disciplina(
        df_proficiencias=df_proficiencias,
        df_notas_reais=df_notas,
    )

    if df_comparacao.empty:
        raise ValueError(
            "A comparação ficou vazia. Verifique INSC, ID_DISCIPLINA "
            "e os códigos de prova utilizados."
        )

    df_comparacao = calcular_erro(df_comparacao)
    df_comparacao = ajustar_escala_por_acertos(df_comparacao)

    df_metricas = gerar_tabela_metricas(df_comparacao)
    df_faixas = analisar_erros_por_faixa(df_comparacao)

    salvar_csv(
        df_comparacao,
        PASTA_TABELAS / f"comparacao_enem2009_{sufixo}.csv",
    )

    salvar_csv(
        df_coeficientes,
        PASTA_TABELAS / f"coeficientes_escala_enem2009_{sufixo}.csv",
    )

    salvar_csv(
        df_metricas,
        PASTA_TABELAS / f"metricas_enem2009_{sufixo}.csv",
    )

    salvar_csv(
        df_faixas,
        PASTA_TABELAS / f"erros_por_faixa_enem2009_{sufixo}.csv",
    )

    print("\nMétricas ENEM 2009:")
    print(df_metricas)

    print("\nErros por faixa:")
    print(df_faixas)

    print("\nArquivos gerados:")
    print(f"- {PASTA_TABELAS / f'proficiencias_enem2009_{sufixo}.csv'}")
    print(f"- {PASTA_TABELAS / f'notas_reais_enem2009_{sufixo}.csv'}")
    print(f"- {PASTA_TABELAS / f'comparacao_enem2009_{sufixo}.csv'}")
    print(f"- {PASTA_TABELAS / f'metricas_enem2009_{sufixo}.csv'}")
    print(f"- {PASTA_TABELAS / f'erros_por_faixa_enem2009_{sufixo}.csv'}")

    print("\nFinalizado com sucesso!")


if __name__ == "__main__":
    main()