# Comparativo de 15 modelos no gabarito de 59 perguntas (GPU nova)

Execução de 11/12/2026 no servidor crpi-work2, com a GPU AMD RX 9060 XT 16 GB (Ollama, backend Vulkan), pipeline atual do IF Turing (edital nº 15/2026, campus Ibirubá, `RERANKER_ATIVO=0`) e `teste_modelos.py --todas`. Cada modelo respondeu às mesmas 59 perguntas do gabarito (32 do grupo "legado" e 27 do grupo "novas"), e o avaliador automático classifica cada resposta como OK, REVISAR ou FALHOU.

Ordenado por número de respostas OK.

| # | Modelo | Tamanho em disco | OK | REVISAR | FALHOU | % OK | Tempo médio (s) |
|---|---|---|---|---|---|---|---|
| 1 | granite3.3:8b | 4,9 GB | 46 | 10 | 3 | 78% | 2,7 |
| 2 | gemma3:4b (produção) | 3,4 GB | 45 | 9 | 5 | 76% | 1,3 |
| 3 | gemma3:12b | 8,2 GB | 44 | 8 | 7 | 75% | 3,5 |
| 4 | qwen2.5:14b | 9,0 GB | 44 | 10 | 5 | 75% | 3,0 |
| 5 | mistral | 4,4 GB | 43 | 11 | 5 | 73% | 2,0 |
| 6 | qwen3:8b | 5,2 GB | 42 | 7 | 10 | 71% | 2,1 |
| 7 | llama3.1:8b | 4,9 GB | 41 | 9 | 9 | 69% | 0,9 |
| 8 | llama3.2:3b | 2,0 GB | 40 | 13 | 6 | 68% | 0,3 |
| 9 | qwen2.5:7b | 4,7 GB | 39 | 13 | 7 | 66% | 13,9 † |
| 10 | llama3 | 4,7 GB | 36 | 10 | 13 | 61% | 1,2 |
| 11 | phi3:mini | 2,2 GB | 34 | 15 | 10 | 58% | 15,9 † |
| 12 | phi4-mini | 2,5 GB | 34 | 11 | 14 | 58% | 0,3 † |
| 13 | smollm2:1.7b | 1,8 GB | 29 | 15 | 15 | 49% | 1,7 |
| 14 | qwen3:4b | 2,5 GB | 23 | 35 | 1 | 39% | 10,7 † |
| 15 | qwen3:0.6b | 0,5 GB | 23 | 8 | 28 | 39% | 0,1 † |

## Observações

- **Reprodutibilidade.** O gemma3:4b deu 45/9/5, contra 44/10/5 na rodada anterior. O gemma3:12b e o qwen2.5:14b repetiram o resultado de antes (44 OK). A variação entre execuções é de cerca de 1 pergunta.
- **Os 5 primeiros estão empatados na prática.** A diferença entre 46 e 43 respostas OK está dentro da variação entre execuções e do tamanho da amostra (59 perguntas). O gemma3:4b tem metade do tamanho do granite3.3:8b e é mais rápido.
- **Mais parâmetros não garantem mais acertos.** Os modelos de 12 e 14 B (44 OK) não superaram o gemma3:4b (45 OK), mas são mais lentos e ocupam mais memória.
- **Tempo médio** é a média do tempo total por pergunta (busca + geração) medida no teste. Os valores marcados com † não são confiáveis para comparação: podem refletir respostas muito longas ou muito curtas, ou execução parcial na CPU. Não foram investigados.
- **qwen3:4b** teve só 1 FALHOU, mas 35 REVISAR, que indicam respostas truncadas ou prolixas (provavelmente o modo de raciocínio do modelo).
- **Limitações.** Execução única, 59 perguntas, avaliador automático por palavras-chave. Os 11 primeiros modelos rodaram com o driver NVIDIA com erro (NVML) e o embedder possivelmente na CPU, o que não afeta a qualidade e altera pouco o tempo (a busca leva menos de 0,15 s). O gemma2:27b (15 GB) não foi testado por quase encher a placa de 16 GB.
- **Comparação com o RAGAS.** Estes resultados usam o pipeline atual e outro avaliador. Eles não substituem a avaliação RAGAS de ago./set. de 2026 (pipeline anterior, CPU e T1000) e não devem ser misturados com ela na mesma tabela.
