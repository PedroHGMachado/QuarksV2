# QuarksV2

Estudos quantitativos sobre o mercado financeiro brasileiro. Cada estudo fica em sua própria pasta
dentro de `estudos/`, com código, dependências e README próprios.

## Estudos

| Estudo | Tema |
|---|---|
| [`curva_juros`](estudos/curva_juros/README.md) | Previsão das curvas de DI, cupom cambial limpo e juro real (DI x IPCA) em 1, 6 e 12 meses |

## Curva de juros

Réplica de Lorençoni Jr. (USP, 2024), estendida para cupom cambial e juro real. Compara os modelos com
o passeio aleatório em um teste fora da amostra de 2012 a 2026, usando dados públicos da B3, do Banco
Central (Focus e PTAX) e do FRED.

Principais resultados, com dados até 21/12/2026:

- Sem o Focus, nenhum modelo supera o passeio aleatório com significância.
- No DI até 24 meses, a média entre o forward da curva e o Focus erra 5%, 14% e 13% menos que o passeio
  aleatório em 1, 6 e 12 meses (p = 0,005, 0,07 e 0,17).
- O ganho da árvore de decisão em 12 meses, publicado na tese, não foi reproduzido.

O [README do estudo](estudos/curva_juros/README.md) traz as conclusões completas e as limitações.

### Como rodar

O `dados.zip` já inclui os dados e os resultados dos testes, então dá para gerar a projeção sem baixar
nada da B3:

```bash
git clone https://github.com/PedroHGMachado/QuarksV2.git
cd QuarksV2/estudos/curva_juros
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
unzip dados.zip
python prever.py
```

Para atualizar os dados antes de projetar:

```bash
python baixar_dados.py && python focus.py && python externo.py --baixar && python prever.py
```

### Arquivos

| Arquivo | Função |
|---|---|
| `baixar_dados.py` | Baixa as curvas da B3 (TaxaSwap); só busca o que falta |
| `focus.py` | Baixa Focus e PTAX e monta as trajetórias esperadas |
| `externo.py` | Juros dos EUA, VIX, dólar e petróleo: download e modelos |
| `curvas.py` | Curvas em prazos fixos e fatores Nelson-Siegel |
| `comparativo.py`, `comparativo_focus.py` | Teste dos modelos, sem e com o Focus |
| `longo.py` | Teste e projeção em horizontes de 2 a 5 anos |
| `comparar.py` | Forward contra os modelos e risco histórico da posição, de 1 a 5 anos |
| `backtest.py` | Backtest do sinal forward x modelo no DI, com posse de 1 e 3 meses |
| `paises.py` | A regra do backtest, sem alterações, no México e na Colômbia |
| `premio.py` | Prêmio de prazo variável (Focus e ACM) |
| `avaliar.py` | RMSE, Diebold-Mariano e Model Confidence Set |
| `prever.py` | Projeção atual, com o erro histórico de cada previsão |
| `copom.py`, `cenarios.py` | Selic por reunião e cenários para DI e juro real |
| `reproduzir.py`, `diebold_li.py`, `wp146.py` | Réplicas da tese e de dois artigos |

## Aviso

Material de estudo. Não é recomendação de investimento.
