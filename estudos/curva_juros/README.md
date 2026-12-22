# Previsão das curvas de juros (DI, cupom cambial, juro real)

Réplica de Lorençoni Jr. (USP, 2024, doi 10.11606/D.12.2024.tde-06122024-133442) e
extensão para cupom cambial limpo e DI x IPCA. Fonte: arquivo TaxaSwap da B3.

    pip install -r requirements.txt
    python baixar_dados.py   # ~1h30 na 1ª vez (a B3 limita o ritmo); depois só o que falta
    python reproduzir.py     # réplica da tese
    python externo.py --baixar   # juros dos EUA, VIX, dólar e petróleo (FRED)
    python focus.py          # expectativas Focus e PTAX (BCB), alguns segundos
    python comparativo.py && python comparativo_focus.py && python premio.py && python externo.py && python avaliar.py   # teste 2012-2026
    python longo.py          # teste e projeção de 2 a 5 anos
    python comparar.py       # forward x modelos e risco da posição, 1 a 5 anos
    python backtest.py       # o sinal forward x modelo ganha dinheiro no DI?
    python paises.py         # a mesma regra no México e na Colômbia
    python prever.py         # projeção de hoje (rotina: baixar_dados, focus, externo --baixar, prever)

## Conclusões (dados até 21/12/2026)
- O RMSE publicado para o passeio aleatório é ~10x menor que o calculado (razão 9,5 a 12).
- O ganho da árvore em 12 meses não foi reproduzido, nem iterando nem prevendo direto.
- Sem o Focus, no teste de 2012-2026, nenhum modelo supera o passeio aleatório com significância (MCS 90%).
- Melhor resultado médio no DI até 24 meses: forward embutido na curva (-14% em 6m, -13% em
  12m), mas em 12m o ganho vem de 2020-26; em 2012-19 ele perde do passeio aleatório.
- Com o Focus (defasado 7 dias, pela data de divulgação):
  - DI até 24m: média forward+Focus erra 5%/14%/13% menos que o passeio aleatório em 1/6/12
    meses e ganha nos dois subperíodos (p = 0,005 / 0,07 / 0,17).
  - Juro real em 12 meses: Focus + prêmio histórico erra 16% menos até 24m (p = 0,04) e 10%
    menos de 30 a 84m (p = 0,14).
  - Cupom cambial: a trajetória do Focus (Selic - desvalorização) piora muito; usar o forward.

## Prêmio de prazo variável (`premio.py`)
- Dois métodos: taxa menos trajetória do Focus, e modelo afim ACM (2013) só com a curva. Correlação de 0,7
  a 0,8 em 60-84m e perto de zero em 12m: o prêmio curto é mal identificado.
- DI até 24m: não melhora a média forward+Focus. DI de 30 a 84m em 12 meses: a média dos três (forward,
  Focus com prêmio AR e ACM) erra 8,5% menos que o passeio aleatório, sem significância (p = 0,33).
- Juro real: Focus + prêmio AR erra 10% menos em 6m e 14% em 12m até 24m (p = 0,12 e 0,07), e 4% e 9% de
  30 a 84m. Ganha nos dois subperíodos nesses casos; passou a ser a regra única em `prever.py`.

## Variáveis externas (`externo.py`)
- Cinco modelos fixados antes de ver os resultados. Só um foi adotado: cupom cambial = forward dos Treasuries +
  spread de hoje, sem parâmetro estimado. Até 24m erra 9% menos que o passeio aleatório em 6 e 12 meses
  (p = 0,25 e 0,21); de 30 a 84m, 2% e 4%. Contra o forward do próprio cupom, p = 0,04 e 0,02 em 6 meses.
- Ridge com variáveis externas e prêmio do DI/juro real com spread, VIX e Treasury: não melhoram.
- Juro americano e câmbio explicam 9% a 25% das variações mensais de cupom e prêmios, no mesmo mês. Explicar não é prever.
- O spread cupom-EUA é uma medida fraca de risco-Brasil (correlação de 0,3 com o EMBI, encerrado em 2024).

## Horizontes de 2 a 5 anos (`longo.py`)
- Vencimentos de 12 a 48 meses, modelos fixados antes de ver os resultados. Erro contra o passeio aleatório (vencimentos
  de 12-24m / 30-48m):

  | Curva e modelo | 2 anos | 3 anos | 4 anos | 5 anos |
  |---|---|---|---|---|
  | DI: Diebold-Li AR | -19% / -17% | -24% / -24% | -32% / -31% | -36% / -35% |
  | DI: média forward+Focus | -14% / -10% | -16% / -13% | -24% / -19% | -24% / -20% |
  | Cupom: média histórica | -15% / -14% | -24% / -25% | -20% / -24% | -22% / -26% |
  | Cupom: EUA forward + spread | -8% / -6% | -4% / -3% | 0% / 0% | -4% / 0% |
  | Juro real: Focus + prêmio médio | -20% / -23% | -18% / -23% | -22% / -21% | -23% / -21% |

- Quanto maior o horizonte, mais pesa a volta à média: nesses prazos o Diebold-Li AR é quase a média histórica.
- Quase nada é significativo: o teste de 5 anos tem 117 origens, mas só ~3 janelas independentes. O mais firme é o juro
  real com Focus + prêmio médio (30-48m, p = 0,05 em 3 anos e 0,04 em 4), entre cerca de 150 comparações.
- O erro segue enorme: no DI em 5 anos, o melhor modelo erra 3,5 a 4,1 p.p. (RMSE). É referência de longo prazo, não projeção.
- No cupom, o Focus piora muito em todos os horizontes, como já ocorria até 12 meses.
- O Focus cobre 4 a 5 anos à frente; depois disso repete o último valor. `prever.py` segue só até 12 meses.

## Preço, modelos e risco (`comparar.py`)
- Para horizontes de 1 a 5 anos e vencimentos de 12, 24 e 48 meses: forward (preço) contra cada modelo, resultado em %
  se o modelo acertar, histórico da mesma posição desde 2006 (inclusive a pior marcação no caminho) e acerto do sinal
  desde 2012. Salva `dados/comparar.csv`. Sem custos, margem ou ajuste diário.
- No DI, o Focus ficou abaixo do forward em 98% a 100% das origens: seguir o Focus foi igual a estar sempre aplicado.
  Diferença positiva, sozinha, não é sinal; o percentil mostra se ela está grande para o padrão desde 2012.
- O Diebold-Li AR alternou de lado e acertou 64% a 70% no DI em 3 a 5 anos, mas são só 3 a 5 janelas independentes desde 2012.
- Ignorar o juro real de 12 meses também aqui, sobretudo no horizonte de 1 ano.

## Backtest do sinal no DI (`backtest.py`)
- Posse de 1 e 3 meses, DI de 12, 24 e 48 meses com o mesmo DV01, 1 bp por ponta, 2012-2026 (~176 meses). Regras fixadas
  antes: aplicado se a diferença forward - modelo está no percentil 70 ou acima, tomado se no 30 ou abaixo.
- **Não há evidência suficiente para operar.** Sharpe da regra principal (1 mês): Focus 0,41, Focus + prêmio médio 0,10,
  Diebold-Li -0,09, contra 0,11 de estar sempre aplicado. O erro-padrão é 0,26.
- Focus é o único candidato (0,51 com 3 meses; p = 0,04 isolado e 0,09 corrigido pelos 18 casos), mas todo o ganho vem de
  2012-18: de 2019 a 2026 o Sharpe é -0,04 (1 mês) e -0,08 (3 meses).
- O acerto do Diebold-Li em 3 a 5 anos (`comparar.py`) não aparece em posições curtas.
- Não inclui margem, liquidez nem custo de rolar para manter o prazo. CDI aproximado pelo vértice de 1 dia da curva.

## A mesma regra no México e na Colômbia (`paises.py`)
- Critério fixado antes: ganhar além de "sempre aplicado" nos dois países, inclusive de 2019 em diante. **Reprovada.**

  | País (posse de 1 mês) | Período | Sharpe | 2019-26 | Alfa, bps/ano (t) | Sempre aplicado |
  |---|---|---|---|---|---|
  | Brasil (Focus) | 2012-26 | 0,41 | -0,04 | 45 (1,5) | 0,11 |
  | México (Banxico) | 2012-26 | 0,64 | 0,63 | 45 (2,5) | 0,05 |
  | Colômbia (BanRep) | 2016-26 | -0,26 | -0,26 | -30 (-1,2) | -0,02 |

- México: resiste a 16 pregões de atraso na execução e ao uso de preços dos próprios títulos. Um país em três não basta.
- Colômbia: com 3 meses de posse é pior (Sharpe -0,52). O forward ficou acima da pesquisa em 100% dos dias, então o
  percentil só mede se a diferença está maior que antes, e ela seguiu aumentando em 2021-22.
- Não reajustar percentis, prazos ou países para fazer a regra passar.
- As pesquisas vão menos longe que o Focus: 8 trimestres no México e 11 a 24 meses na Colômbia. `dados_paises.zip` traz as
  séries já tratadas; a limpeza dos arquivos brutos (cupons e Cetes com taxa zero no México) não está no repositório.

## Copom e cenários
- `copom.py`: Selic embutida no DI após cada reunião contra a mediana do Focus. O embutido inclui prêmio
  de risco. As datas de 2027 são oficiais; as de 2028 são aproximadas até o BCB divulgar o calendário.
- `cenarios.py`: base (Focus + prêmio de hoje), corte mais rápido e estresse, em 6 e 12 meses. Os choques são
  a média dos terços extremos das surpresas da Selic contra o Focus desde 2006, e valem para as duas curvas.
- São poucos ciclos independentes. Ignorar o juro real de 12 meses: a inflação implícita dele não é plausível.
- Atualizar as datas em `REUNIOES` quando sair o calendário de cada ano.

## Réplicas adicionais
- `diebold_li.py` (Diebold e Li, 2006, EUA; exige dados/FBFITTED.txt baixado pelo navegador): 1 mês e
  passeio aleatório batem com o artigo; em 12 meses o modelo ganha como publicado, com erro um pouco
  maior (dif. média 0,05 p.p. na forma iterada). Em 1981-1993 ele perde do passeio aleatório.
- `wp146.py` (Almeida et al., 2007, DI; antes: `python baixar_dados.py --inicio 2004-11-04`): confirma que
  escolher lambda pelo erro de previsão melhora 1 semana e 1 mês. Mas o passeio aleatório, que o artigo
  não reporta, erra menos na mesma janela e na média de 37 janelas até 2026. Dois lambdas pararam no
  limite da busca (0,3 e 40), e os prazos são fixos, não os vencimentos líquidos do artigo.

## Limitações
- Foram comparados cerca de 20 modelos por curva: p-valores perto de 5% podem ser acaso, e a
  escolha do modelo por curva em `prever.py` foi feita olhando este mesmo teste.
- A tese não informa se a previsão em h é iterada ou direta, nem o formato exato da interpolação.
- DI x IPCA tem picos espúrios na origem; há filtro causal em `curvas.py`, e o trecho curto segue ruidoso.
- No cupom cambial o lambda estimado (0,011) fica quase no limite da busca: Nelson-Siegel ajusta mal ali.
