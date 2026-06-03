# Pipeline TRI 3PL/EAP

## Estrutura esperada

```text
tri_pipeline/
├── dados/
│   ├── respostas.csv
│   ├── parametros_itens.xlsx
│   └── notas.csv
├── tri_pipeline/
│   ├── config.py
│   ├── leitura.py
│   ├── preprocessamento.py
│   ├── tri_eap.py
│   ├── avaliacao.py
│   └── pipeline.py
└── executar.py
```

## Como usar

1. Crie a pasta `dados/`.
2. Coloque nela:
   - `respostas.csv`: arquivo com `INSC`, `TX_RESPOSTA`, `GABARITO`, etc.
   - `parametros_itens.xlsx`: arquivo com `POSICAO_PROVA`, `NU_PARAM_A`, `NU_PARAM_B`, `NU_PARAM_C`.
   - `notas.csv`: arquivo com `INSC`, `NOTA_TRI`, `ID_DISCIPLINA`, etc.
3. Ajuste `executar.py` se os nomes dos arquivos ou colunas forem diferentes.
4. Execute:

```bash
pip install pandas numpy scipy scikit-learn matplotlib openpyxl
python executar.py
```

## Saídas

A pasta `resultados/` conterá:

- `proficiencias_estimadas.csv`
- `metricas.csv`
- `metricas.json`
- `hist_erro_absoluto.png`

## Observação importante

O ajuste de escala é feito por regressão linear:

`nota_real ≈ alpha + beta * theta_eap`

Se você quiser avaliar capacidade preditiva real, o ideal é ajustar `alpha` e `beta` em uma amostra de treino e avaliar em uma amostra de teste.
