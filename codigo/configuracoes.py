from pathlib import Path



# ============================================================
# PASTAS DO PROJETO
# ============================================================

PASTA_RAIZ = Path(__file__).resolve().parents[1]

PASTA_DADOS = PASTA_RAIZ / "dados"
PASTA_DADOS_BRUTOS = PASTA_DADOS / "brutos"
PASTA_DADOS_PROCESSADOS = PASTA_DADOS / "processados"

PASTA_RESULTADOS = PASTA_RAIZ / "resultados"
PASTA_TABELAS = PASTA_RESULTADOS / "tabelas"
PASTA_GRAFICOS = PASTA_RESULTADOS / "graficos"


# ============================================================
# ARQUIVOS DE ENTRADA
# ============================================================

ARQUIVO_RESPOSTAS_DIA1 = PASTA_DADOS_BRUTOS / "respostas_dia1.csv"
ARQUIVO_RESPOSTAS_DIA2 = PASTA_DADOS_BRUTOS / "respostas_dia2.csv"

ARQUIVO_PARAMETROS = PASTA_DADOS_BRUTOS / "parametros_itens.xlsx"
ARQUIVO_NOTAS_REAIS = PASTA_DADOS_BRUTOS / "notas_reais.csv"


# ============================================================
# COLUNAS DOS ARQUIVOS DE RESPOSTAS
# ============================================================

COLUNA_ANO = "ANO"
COLUNA_ID_ALUNO = "INSC"
COLUNA_NOME = "NOME"
COLUNA_CD_UNIDADE_EDUCACAO = "CD_UNIDADE_EDUCACAO"
COLUNA_TIPO_ESCOLA = "TIPO_ESCOLA"
COLUNA_NOME_ESCOLA = "NOME_ESCOLA"
COLUNA_CD_TURMA = "CD_TURMA"
COLUNA_CD_TURNO = "CD_TURNO"
COLUNA_DESC_TURNO = "DESC_TURNO"
COLUNA_CD_SERIE = "CD_SERIE"
COLUNA_DESC_SERIE = "DESC_SERIE"
COLUNA_NOME_TURMA = "NOME_TURMA"
COLUNA_POSSUI_NEE = "POSSUI_NEE"
COLUNA_DESC_TP_PROVA = "DESC_TP_PROVA"
COLUNA_IN_PRESENCA = "IN_PRESENCA"
COLUNA_ID_CADERNO = "ID_CADERNO"
COLUNA_GABARITO = "GABARITO"
COLUNA_RESPOSTA = "TX_RESPOSTA"
COLUNA_DISCIPLINA = "ID_DISCIPLINA"


# ============================================================
# COLUNAS DO ARQUIVO DE PARÂMETROS DOS ITENS
# ============================================================

COLUNA_PARAM_DISCIPLINA = "GRANDE_AREA"
COLUNA_PARAM_POSICAO = "POSICAO_PROVA"
COLUNA_PARAM_GABARITO = "GAB"
COLUNA_PARAM_A = "NU_PARAM_A"
COLUNA_PARAM_B = "NU_PARAM_B"
COLUNA_PARAM_C = "NU_PARAM_C"


# ============================================================
# COLUNAS DO ARQUIVO DE NOTAS REAIS
# ============================================================

COLUNA_NOTA_ID_ALUNO = "INSC"
COLUNA_NOTA_DISCIPLINA = "ID_DISCIPLINA"
COLUNA_NOTA_REAL = "NOTA_TRI"


# ============================================================
# DISCIPLINAS DOS SIMULADOS
# ============================================================

DISCIPLINAS = {
    1: "CH",  # Ciências Humanas
    2: "CN",  # Ciências da Natureza
    3: "LC",  # Linguagens e Códigos
    4: "MT",  # Matemática
}

NOMES_DISCIPLINAS = {
    1: "Ciências Humanas",
    2: "Ciências da Natureza",
    3: "Linguagens e Códigos",
    4: "Matemática",
}


# ============================================================
# CONFIGURAÇÕES DA TRI
# ============================================================

N_ITENS = 45

THETA_MIN = -4
THETA_MAX = 4
N_PONTOS_QUADRATURA = 41

MEDIA_PRIOR = 0
DESVIO_PRIOR = 1


# ============================================================
# RESPOSTAS AUSENTES
# ============================================================

VALORES_AUSENTES = ["", " ", "P", "R", "*", "NA", "N/A", None]


# ============================================================
# CONFIGURAÇÕES DE SAÍDA
# ============================================================

ARQUIVO_MATRIZ_01_NA = PASTA_DADOS_PROCESSADOS / "matriz_respostas_01_na.csv"
ARQUIVO_PROFICIENCIAS = PASTA_TABELAS / "proficiencias_estimadas.csv"
ARQUIVO_COMPARACAO = PASTA_TABELAS / "comparacao_notas.csv"
ARQUIVO_METRICAS = PASTA_TABELAS / "metricas_avaliacao.csv"

GRAFICO_HISTOGRAMA_ERRO = PASTA_GRAFICOS / "histograma_erro_absoluto.png"
GRAFICO_DISPERSAO = PASTA_GRAFICOS / "dispersao_nota_real_vs_estimada.png"



# ============================================================
# CONFIGURAÇÕES DE DESEMPENHO
# ============================================================

USAR_AMOSTRA = True
TAMANHO_AMOSTRA_POR_DISCIPLINA = 50000
SEMENTE_ALEATORIA = 42
TAMANHO_BLOCO_EAP = 5000