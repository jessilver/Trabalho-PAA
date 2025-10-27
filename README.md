# Simulação de Divisão e Conquista (D\&C) com Filtro Grey-Box para Análise de Imagem

Este script é uma implementação conceitual e didática que demonstra como um algoritmo de Divisão e Conquista (D\&C) pode ser aplicado de forma segura à análise de imagens.

O objetivo é simular um workflow de análise (inspirado no artigo sobre Ki67-Analysis) onde um "Grey-Box Filter" atua como uma trava de segurança para prevenir que anomalias (como áreas de baixa textura) corrompam o resultado final.

## Visão Geral

O script calcula um "score" médio para uma imagem inteira. Ele faz isso da seguinte forma:

1.  **Dividir (Divide):** A imagem principal é quebrada em uma grade de "tiles" (subproblemas).
2.  **Conquistar (Conquer):** Um processo recursivo é chamado para processar a lista de tiles.
3.  **Filtrar (Grey-Box):** No caso base da recursão (quando chegamos em um único tile), o `GreyBoxFilter` o analisa.
	* **Tiles Estáveis (Verdes):** Se o tile for "confiável" (tiver textura e for estável a ruído), seu score é retornado.
	* **Tiles Instáveis (Vermelhos):** Se o tile for uma anomalia (esparso, como o céu, ou ruidoso), seu score é **ignorado** (retorna 0).
4.  **Combinar (Combine):** O resultado final é a média dos scores de apenas os tiles estáveis.

O script gera uma "narrativa visual" em 6 etapas, salvando cada passo do processo em uma pasta para facilitar o entendimento.

## Como a Simulação Funciona

Como não temos um modelo de IA de análise (Ki67), simulamos as métricas de cada tile usando estatísticas da biblioteca `Pillow`:

1.  **`num_celulas` (Densidade/Textura):** Simulado usando o **Desvio Padrão (`stats.stddev`)** dos pixels em escala de cinza.

	* **Textura Alta (grama, montanhas)** = Desvio Padrão Alto = "Denso" (Estável).
	* **Textura Baixa (céu, água lisa)** = Desvio Padrão Baixo = "Esparso" (Instável).

2.  **`score_verdadeiro` (Score):** Simulado usando a **Luminosidade Média (`stats.mean`)** dos pixels em escala de cinza.

	* **Tile Claro** = Média Alta = Score Alto (perto de 1.0).
	* **Tile Escuro** = Média Baixa = Score Baixo (perto de 0.0).

## Requisitos

  * Python 3.x
  * Pillow (a biblioteca de manipulação de imagem)

Instale a dependência com:

```bash
pip install Pillow
```

## Como Executar

1.  Salve o script como `simular_dc.py`.
2.  Encontre uma imagem de teste (ex: uma paisagem em `.jpg` ou `.png`).
3.  Renomeie sua imagem para `sua_imagem.jpg` e coloque-a no mesmo diretório do script.
	* (Alternativamente, mude a variável `NOME_IMAGEM_ENTRADA` no código).
4.  Execute o script no seu terminal:
    ```bash
    python simular_dc.py
    ```

## Entendendo o Output

O script irá criar uma pasta chamada `simulacao_didatica_etapas/` com 6 imagens que contam a história da análise:

1.  **`01_original.png`**: A imagem de entrada.
2.  **`02_divisao_grid.png`**: A **Fase de Divisão** (Divide) do D\&C. Mostra o problema dividido em subproblemas (tiles).
3.  **`03a_heatmap_celulas.png`**: (Análise) O mapa de "densidade". Verde brilhante = alta textura ("denso"); Escuro = baixa textura ("esparso").
4.  **`03b_heatmap_score.png`**: (Análise) O mapa de "score". Azul brilhante = alta luminosidade (score alto); Escuro = baixa luminosidade (score baixo).
5.  **`04_filtro_ruido.png`**: (Filtro) Mostra em vermelho os tiles aleatórios que falharam no teste de ruído.
6.  **`05_filtro_divisao.png`**: (Filtro) Mostra em magenta os tiles que falharam no teste de divisão. Note como ele corresponde perfeitamente às áreas escuras do heatmap `03a` (céu, água).
7.  **`06_resultado_final.png`**: O resultado da **Fase de Combinação** (Combine). Mostra o mapa final de decisão:
	* **Verde (Estáveis):** Tiles que passaram em ambos os filtros. Seus scores são usados no cálculo final.
	* **Vermelho (Instáveis):** Tiles que falharam em pelo menos um filtro. Seus scores são ignorados.

### O Resultado no Console

O console exibirá um resumo da análise:

```
--- RESULTADO FINAL DA ANÁLISE D&C ---
Score Final da Imagem (Média): 0.4198
Tiles Estáveis (Processados):   98
Tiles Instáveis (Ignorados):  46
------------------------------------------
```

  * **Score Final da Imagem (Média):** Este é o resultado principal. É a **luminosidade média** de apenas os 98 tiles verdes (estáveis).
  * **Tiles Instáveis (Ignorados):** Os 46 tiles vermelhos (céu, áreas lisas, etc.) foram removidos do cálculo, impedindo que suas leituras anômalas (muito claras) distorcessem o resultado.

## Onde está o D\&C no Código?

  * **Fase 1: Dividir (Divide):** A função `criar_tiles_de_imagem` quebra a imagem-mãe em uma lista de `ImageTile` (subproblemas).
  * **Fase 2: Conquistar (Conquer):** A função recursiva `conquistar_tiles_recursivo` implementa a lógica D\&C.
	* **Caso Recursivo:** Divide a lista de tiles ao meio e chama a si mesma para cada metade (simulando paralelismo).
	* **Caso Base:** Quando a lista tem apenas 1 tile, ele aplica o `GreyBoxFilter.is_tile_stable()`. Se o tile for instável, ele retorna `(score=0, contagem=0)`, efetivamente o removendo do resultado final.
  * **Fase 3: Combinar (Combine):** A função `main` recebe os resultados da recursão (`score_total_estavel`, `contagem_estavel`) e calcula a média final, nos dando o "Score Final da Imagem".

## Licença

Este projeto é um script conceitual e didático, licenciado sob a Licença MIT.
