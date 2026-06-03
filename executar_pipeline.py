# executar_pipeline.py

import numpy as np
import pandas as pd

from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score)

from codigo.analise_faixas import analisar_erros_por_faixa
from codigo.avaliacao_modelo import gerar_tabela_metricas
from codigo.configuracoes import *
from codigo.estimacao_eap import estimar_proficiencias_eap
from codigo.graficos import (salvar_histograma_erro_absoluto, salvar_dispersao_real_vs_estimado, salvar_histograma_theta, salvar_histograma_notas, salvar_graficos_por_disciplina)
from codigo.leitura_dados import (ler_respostas, ler_parametros, ler_notas_reais)
from codigo.transformacao_escala import (ajustar_escala_por_disciplina, ajustar_escala_por_acertos, calcular_erro)
from codigo.tratamento_respostas import preparar_matriz_por_disciplina
from codigo.utilidades import criar_pastas, salvar_csv






def somente_ausentes(tx):
    if pd.isna(tx):
        return True

    tx = str(tx).strip().upper()

    return all(
        caractere in ["P", "R", "*", " ", ""]
        for caractere in tx
    )


def diagnosticar_respostas_e_notas(df_respostas, df_notas, id_disciplina):
    print("\n" + "=" * 70)
    print("DIAGNÓSTICOS INICIAIS")
    print("=" * 70)

    df_resp_disc = df_respostas[
        df_respostas[COLUNA_DISCIPLINA] == id_disciplina
    ].copy()

    df_notas_disc = df_notas[
        df_notas[COLUNA_NOTA_DISCIPLINA] == id_disciplina
    ].copy()

    qtd_sem_respostas = (
        df_resp_disc[COLUNA_RESPOSTA]
        .apply(somente_ausentes)
        .sum()
    )

    qtd_zero = (
        df_notas_disc[COLUNA_NOTA_REAL] == 0
    ).sum()

    inscritos_sem_resposta = set(
        df_resp_disc.loc[
            df_resp_disc[COLUNA_RESPOSTA].apply(somente_ausentes),
            COLUNA_ID_ALUNO,
        ]
    )

    inscritos_nota_zero = set(
        df_notas_disc.loc[
            df_notas_disc[COLUNA_NOTA_REAL] == 0,
            COLUNA_NOTA_ID_ALUNO,
        ]
    )

    intersecao = inscritos_sem_resposta.intersection(
        inscritos_nota_zero
    )

    print(f"Disciplina: {id_disciplina} - {NOMES_DISCIPLINAS[id_disciplina]}")
    print(f"Total de respostas: {len(df_resp_disc):,}")
    print(f"Total de notas: {len(df_notas_disc):,}")

    print(
        f"Alunos com todas as respostas ausentes: "
        f"{qtd_sem_respostas:,}"
    )

    if len(df_resp_disc) > 0:
        print(
            f"Percentual sem respostas: "
            f"{100 * qtd_sem_respostas / len(df_resp_disc):.2f}%"
        )

    print(
        f"Notas reais iguais a zero: "
        f"{qtd_zero:,}"
    )

    if len(df_notas_disc) > 0:
        print(
            f"Percentual nota zero: "
            f"{100 * qtd_zero / len(df_notas_disc):.2f}%"
        )

    print(
        f"Sem respostas E nota zero: "
        f"{len(intersecao):,}"
    )


def diagnosticar_comparacao(df_comparacao):
    print("\n" + "=" * 70)
    print("DIAGNÓSTICO DA COMPARAÇÃO")
    print("=" * 70)

    print(
        "Notas iguais a zero após merge:",
        (df_comparacao[COLUNA_NOTA_REAL] == 0).sum(),
    )

    print(
        "Theta ausente após merge:",
        df_comparacao["THETA_EAP"].isna().sum(),
    )

    print(
        "Quantidade de linhas da comparação:",
        len(df_comparacao),
    )


def imprimir_metricas_acertos(df_comparacao):
    print("\n" + "=" * 70)
    print("MODELO BASEADO EM ACERTOS")
    print("=" * 70)

    df = df_comparacao.dropna(
        subset=[COLUNA_NOTA_REAL, "NOTA_ESTIMADA_ACERTOS"]
    ).copy()

    y_real = df[COLUNA_NOTA_REAL]
    y_pred = df["NOTA_ESTIMADA_ACERTOS"]

    corr = np.corrcoef(y_real, y_pred)[0, 1]
    mae = mean_absolute_error(y_real, y_pred)
    rmse = np.sqrt(mean_squared_error(y_real, y_pred))
    r2 = r2_score(y_real, y_pred)

    print(f"Correlação: {corr:.6f}")
    print(f"MAE:        {mae:.4f}")
    print(f"RMSE:       {rmse:.4f}")
    print(f"R²:         {r2:.6f}")


def imprimir_comparacao_tri_acertos(df_comparacao):
    print("\n" + "=" * 70)
    print("COMPARAÇÃO TRI X ACERTOS")
    print("=" * 70)

    corr_acertos = np.corrcoef(
        df_comparacao[COLUNA_NOTA_REAL],
        df_comparacao["N_ACERTOS_TOTAL"],
    )[0, 1]

    corr_theta = np.corrcoef(
        df_comparacao[COLUNA_NOTA_REAL],
        df_comparacao["THETA_EAP"],
    )[0, 1]

    corr_nota_tri = np.corrcoef(
        df_comparacao[COLUNA_NOTA_REAL],
        df_comparacao["NOTA_ESTIMADA"],
    )[0, 1]

    corr_nota_acertos = np.corrcoef(
        df_comparacao[COLUNA_NOTA_REAL],
        df_comparacao["NOTA_ESTIMADA_ACERTOS"],
    )[0, 1]

    print(f"Nota real x Acertos totais:       {corr_acertos:.6f}")
    print(f"Nota real x Theta EAP:            {corr_theta:.6f}")
    print(f"Nota real x Nota estimada TRI:    {corr_nota_tri:.6f}")
    print(f"Nota real x Nota estimada acerto: {corr_nota_acertos:.6f}")


def main():

    print("=" * 70)
    print("ESTIMAÇÃO TRI - SIMULADOS")
    print("=" * 70)

    criar_pastas(
        PASTA_DADOS_PROCESSADOS,
        PASTA_TABELAS,
        PASTA_GRAFICOS,
    )

    print("\nLendo arquivos...")

    df_respostas = ler_respostas()
    df_parametros = ler_parametros()
    df_notas = ler_notas_reais()

    print(f"Respostas: {len(df_respostas):,}")
    print(f"Parâmetros: {len(df_parametros):,}")
    print(f"Notas reais: {len(df_notas):,}")

    print("\nDiagnóstico dos parâmetros:")
    print(df_parametros.groupby("GRANDE_AREA").size())

    proficiencias_todas = []

    disciplinas_executar = [1,2,4]
    # Para rodar tudo:
    # disciplinas_executar = [1, 2, 3, 4]

    for id_disciplina in disciplinas_executar:

        print("\n" + "-" * 70)
        print(
            f"Disciplina {id_disciplina} - "
            f"{NOMES_DISCIPLINAS[id_disciplina]}"
        )
        print("-" * 70)

        diagnosticar_respostas_e_notas(
            df_respostas=df_respostas,
            df_notas=df_notas,
            id_disciplina=id_disciplina,
        )

        df_validos, df_removidos = preparar_matriz_por_disciplina(
            df_respostas=df_respostas,
            id_disciplina=id_disciplina,
        )

        print(f"Alunos válidos antes da amostragem: {len(df_validos):,}")
        print(f"Alunos removidos: {len(df_removidos):,}")

        if len(df_validos) == 0:
            print("Nenhum aluno válido encontrado. Pulando disciplina.")
            continue

        if USAR_AMOSTRA and len(df_validos) > TAMANHO_AMOSTRA_POR_DISCIPLINA:
            df_validos = df_validos.sample(
                n=TAMANHO_AMOSTRA_POR_DISCIPLINA,
                random_state=SEMENTE_ALEATORIA,
            ).copy()

            print(
                f"Amostra utilizada: {len(df_validos):,} alunos "
                f"de {NOMES_DISCIPLINAS[id_disciplina]}"
            )
        else:
            print(f"Usando todos os alunos válidos: {len(df_validos):,}")

        print("Estimando proficiências...")

        df_theta = estimar_proficiencias_eap(
            df_matriz=df_validos,
            df_parametros=df_parametros,
            id_disciplina=id_disciplina,
        )

        proficiencias_todas.append(df_theta)

    if not proficiencias_todas:
        raise ValueError("Nenhuma proficiência foi estimada.")

    print("\nConsolidando proficiências...")

    df_proficiencias = pd.concat(
        proficiencias_todas,
        ignore_index=True,
    )

    salvar_csv(df_proficiencias, ARQUIVO_PROFICIENCIAS)

    print(f"Proficiências salvas em: {ARQUIVO_PROFICIENCIAS}")

    print("\nAjustando escala das notas pela TRI...")

    df_comparacao, df_coeficientes = ajustar_escala_por_disciplina(
        df_proficiencias=df_proficiencias,
        df_notas_reais=df_notas,
    )

    if df_comparacao.empty:
        raise ValueError(
            "A comparação ficou vazia. Verifique se INSC e ID_DISCIPLINA "
            "batem entre proficiências estimadas e notas reais."
        )

    diagnosticar_comparacao(df_comparacao)

    df_comparacao = calcular_erro(df_comparacao)

    print("\nAjustando escala das notas por número de acertos...")

    df_comparacao = ajustar_escala_por_acertos(df_comparacao)

    imprimir_metricas_acertos(df_comparacao)
    imprimir_comparacao_tri_acertos(df_comparacao)

    df_faixas = analisar_erros_por_faixa(df_comparacao)

    print("\n" + "=" * 70)
    print("ERROS POR FAIXA DE NOTA")
    print("=" * 70)
    print(df_faixas)

    salvar_csv(
        df_faixas,
        PASTA_TABELAS / "erros_por_faixa.csv",
    )

    print("\n" + "=" * 70)
    print("DISTRIBUIÇÃO DE RESPOSTAS VÁLIDAS")
    print("=" * 70)

    print(
        df_proficiencias["N_RESPOSTAS_VALIDAS_TOTAL"]
        .value_counts()
        .sort_index()
    )

    salvar_csv(df_comparacao, ARQUIVO_COMPARACAO)

    salvar_csv(
        df_coeficientes,
        PASTA_TABELAS / "coeficientes_escala.csv",
    )

    print(f"\nComparação salva em: {ARQUIVO_COMPARACAO}")
    print(f"Coeficientes salvos em: {PASTA_TABELAS / 'coeficientes_escala.csv'}")

    print("\nCalculando métricas da TRI...")

    df_metricas = gerar_tabela_metricas(df_comparacao)

    salvar_csv(df_metricas, ARQUIVO_METRICAS)

    print("\nResumo das métricas TRI:")
    print(df_metricas)

    print("\nGerando gráficos...")

    salvar_histograma_erro_absoluto(
        df_comparacao=df_comparacao,
        caminho_saida=GRAFICO_HISTOGRAMA_ERRO,
    )

    salvar_dispersao_real_vs_estimado(
        df_comparacao=df_comparacao,
        caminho_saida=GRAFICO_DISPERSAO,
    )

    salvar_histograma_theta(
        df_proficiencias=df_proficiencias,
        caminho_saida=PASTA_GRAFICOS / "histograma_theta.png",
    )

    salvar_histograma_notas(
        df_comparacao=df_comparacao,
        caminho_saida=PASTA_GRAFICOS / "histograma_notas.png",
    )

    salvar_graficos_por_disciplina(
        df_comparacao=df_comparacao,
        pasta_saida=PASTA_GRAFICOS,
    )

    print("\nFinalizado com sucesso!")

    print("\nArquivos gerados:")
    print(f"- {ARQUIVO_PROFICIENCIAS}")
    print(f"- {ARQUIVO_COMPARACAO}")
    print(f"- {ARQUIVO_METRICAS}")
    print(f"- {PASTA_TABELAS / 'coeficientes_escala.csv'}")
    print(f"- {PASTA_TABELAS / 'erros_por_faixa.csv'}")
    print(f"- {PASTA_GRAFICOS}")


if __name__ == "__main__":
    main()