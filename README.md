# VeloGrid vs MetroMove no Porto (Projeto 2, Grupo G)

Simulação multiagente do mercado de trotinetes partilhadas no Porto:
rede urbana (NetworkX), mercado e passageiros (Mesa), agentes LLM (CrewAI)
e um regulador com uma métrica ODS.

Unidade curricular: Agentic AI. Apresentação a 18/12/2026, entrega a 23/12/2026.

## Estrutura do repositório

```
.
├── pyproject.toml          # dependências (geridas com uv)
├── uv.lock                 # versões exatas (criado pelo uv, também vai para o Git)
├── .env.example            # modelo das variáveis do LLM (copiar para .env)
├── src/velogrid/
│   ├── market.py           # contas do mercado: Cournot, melhor resposta, HHI, limite de frota, desconto
│   ├── audit.py            # regulador: HHI por hub, preços predatórios, rácio de equidade (ODS)
│   ├── tools.py            # ferramentas @tool do CrewAI (o LLM chama-as, nunca faz contas)
│   ├── schemas.py          # contratos Pydantic entre agentes
│   ├── network.py          # rede urbana do Porto (Parte 1, pessoa 1), copiada do notebook
│   └── simulation.py       # simulação Mesa (Parte 2, pessoa 2), copiada do notebook
├── tests/                  # testes pytest
├── notebooks/
│   ├── Project2_GroupG_code_part1.ipynb   # rede urbana (pessoa 1)
│   ├── Project2_GroupG_code_part2.ipynb   # simulação Mesa (pessoa 2)
│   └── Project2_GroupG_code_part3.ipynb   # ferramentas, schemas e testes explicados (pessoa 3)
└── results/                # CSVs e figuras das experiências
```

## Como correr

1. Instalar o [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Na pasta do repositório:

```bash
uv sync                 # cria o .venv e instala tudo (pyproject.toml + uv.lock)
cp .env.example .env    # e preencher a chave/modelo do LLM
uv run pytest           # corre todos os testes
uv run jupyter lab      # abre os notebooks (escolher o kernel do .venv)
```

Para acrescentar uma biblioteca: `uv add nome` (ou `uv add --dev nome` para
ferramentas só de desenvolvimento).

## Ferramentas determinísticas (`velogrid.tools`)

| Ferramenta | O que faz | Quem a usa |
|---|---|---|
| `cournot_hub_solver` | Nash-Cournot num mercado/hub, com limite de frota (1400) e desconto de 15% acima de 750 | Quant |
| `cournot_network_solver` | Nash em todos os hubs, limite de frota na cidade, desconto pela frota total | Quant |
| `hhi_by_hub` | HHI (0 a 10 000) por hub, com alerta se uma empresa tem mais de 70% da frota do hub | Regulador |
| `predatory_pricing_detector` | Preço efetivo abaixo do custo marginal com 50%+ da frota num hub central | Regulador |
| `sdg_equity_ratio` | (frota/procura na periferia) ÷ (frota/procura no centro); guardrail abaixo de 0,6 | Regulador, Managing Partner |

Exemplo num agente CrewAI:

```python
from crewai import Agent, Task
from velogrid.tools import cournot_network_solver
from velogrid.schemas import FleetAllocation

quant = Agent(role="Quant", goal="...", backstory="...", tools=[cournot_network_solver], llm=llm)
task = Task(description="...", expected_output="...", agent=quant, output_pydantic=FleetAllocation)
```

## Rede e simulação

`network.py` e `simulation.py` são o código dos notebooks da Parte 1 e da Parte 2
reorganizado em módulos (sem alterar o modelo), para o `pytest`, os agentes e as
experiências o poderem importar: `from velogrid.simulation import MobilityModel, Params`.
As fórmulas de mercado (Cournot, HHI, limite de frota) estão só em `market.py` e a
simulação importa-as de lá. Verificado: 24 execuções (3 topologias × com/sem choque ×
2 sementes × 2 regras) dão resultados idênticos aos do notebook original.

## Contratos Pydantic (`velogrid.schemas`)

simulação → `MarketObservation` → Quant → `FleetAllocation` → Regulador →
`RegulatoryAudit` → Managing Partner → `ExecutiveBrief` → simulação.

`MarketObservation` tem os mesmos campos que `model.observation(firm)` da simulação.

## Pressupostos das ferramentas

- **Preço predatório**: o enunciado não dá um limiar. Critério proposto pela
  pessoa 3 (a confirmar pelo grupo), baseado no teste de Areeda-Turner (1975):
  preço efetivo abaixo do custo marginal e quota da frota do hub de pelo menos
  50%, só nos hubs centrais.
- **Alerta de dominância (quota > 70% da frota do hub)**: os limiares habituais
  de HHI (DOJ/FTC 2010: 1500/2500; 2023: 1800) não distinguem hubs num duopólio,
  onde o HHI é sempre ≥ 5000. Num duopólio, 70% corresponde a HHI > 5 800.
  Valor proposto pela pessoa 3, a confirmar pelo grupo.
- **Procura no rácio de equidade**: usa-se o `a_v` de cada hub.
- **Desconto social**: no guia da aula aplica-se a todas as viagens
  (`discounted_share = 1`); na simulação aplica-se só à parte das viagens de
  clientes de baixo rendimento.

## Testes

`uv run pytest` verifica, entre outros:

- Cournot com os dados da aula: 766,67 / 566,67; no choque (c2 = 22): 613,33 / 873,33;
- o equilíbrio é uma melhor resposta mútua; 10 zonas com b = 0,5 somam o caso da aula;
- limite de frota e desconto de 15% (lucro maior ficando nas 750 trotinetes);
- HHI sempre entre 0 e 10 000;
- schemas aceitam o JSON da simulação e recusam dados inválidos;
- simulação reprodutível com a mesma semente (`tests/test_reproducibility.py`);
- as observações da simulação (3 topologias, vários ticks) são aceites pelo schema
  `MarketObservation` (`tests/test_simulation.py`).

## Referências

- Areeda, P., & Turner, D. F. (1975). Predatory pricing and related practices under Section 2 of the Sherman Act. *Harvard Law Review*, 88(4), 697–733. https://doi.org/10.2307/1340237
- U.S. Department of Justice & Federal Trade Commission (2010). *Horizontal Merger Guidelines*, secção 5.3.
- U.S. Department of Justice & Federal Trade Commission (2023). *Merger Guidelines*.
- Matos, J. (2026). *Orchestrating Multi-Agent AI Systems* (guia da aula).
