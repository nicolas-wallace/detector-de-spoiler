# Detector de spoiler em comentários sobre anime (português)

Trabalho Final de Inteligência Artificial (UFC). Um classificador de texto, treinado com **BERTimbau**, que diz se um comentário de YouTube sobre um anime **revela a história (spoiler)** ou **não**.

> Exemplos
> - "O Tokito morreu 😢😢" → **spoiler**
> - "Que animação absurda, melhor episódio da temporada" → **não spoiler**

## 1. Problema

Quem assiste a um anime e abre os comentários corre o risco de ler a morte de um personagem, uma traição ou o final. Plataformas permitem marcar spoilers, mas quase ninguém marca, e comentários em português sobre anime não têm esse tipo de marcação.

- **Tarefa:** classificação binária de texto (1 = spoiler, 0 = não spoiler).
- **Métrica principal:** F1 macro, porque os spoilers são a minoria (cerca de 12%) e a acurácia sozinha esconderia isso. Também reportamos acurácia, matriz de confusão e F1 por classe.
- **Por que um dataset próprio:** não encontramos um dataset público de spoilers de anime em português (busca no Kaggle, Hugging Face e UCI; ver a seção de pendências).

## 2. Dataset

Coletado com a **YouTube Data API v3** (`1_coleta.ipynb`): para cada um dos 14 animes, buscamos vídeos de reação e análise e coletamos os comentários mais relevantes.

| Item | Valor |
|---|---|
| Fonte | Comentários públicos de vídeos do YouTube |
| Animes | 14 (Attack on Titan, Bleach, Chainsaw Man, Clannad, Death Note, Demon Slayer, Frieren, Fullmetal Alchemist Brotherhood, Hunter x Hunter, Jujutsu Kaisen, My Hero Academia, Naruto Shippuden, One Piece, Steins;Gate) |
| Comentários coletados | 4.760 |
| Válidos após rotulagem | 3.613 (3.171 não spoiler, 442 spoiler) |
| Descartados (`x`) | 1.147 (outro idioma, propaganda, sem sentido) |
| Filtro | 25 a 400 caracteres; sem duplicados; links e menções removidos |
| Arquivo | `dataset.csv` (colunas `id, anime, video_id, texto, rotulo`) |

### Rotulagem

Regras:

- **1 (spoiler):** revela acontecimento da história que estragaria a surpresa: morte, traição, identidade secreta, quem vence, final, transformação nova.
- **0 (não spoiler):** opinião, elogio, piada, pergunta, ou fato da premissa (sinopse, primeiro episódio).
- **x (descartar):** outro idioma, propaganda, sem sentido.
- Dúvida: "alguém que não assistiu ficaria chateado de ler?" Se sim, é 1.

**Quem rotulou:** os rótulos de `dataset.csv` foram atribuídos por uma IA (Claude), seguindo as regras acima. Comentários longos foram lidos apenas até o começo (cerca de 300 caracteres), e na segunda coleta comentários em outro idioma foram descartados por um filtro automático com revisão. Isso pode introduzir erros de rótulo. O arquivo `revisao_humana.csv` traz 150 comentários sorteados, sem rótulo, para revisão humana e cálculo da concordância; o `2_treino.ipynb` usa esse arquivo automaticamente se ele estiver preenchido.

### Divisão (sem vazamento)

A divisão é **por anime**, e não aleatória, para que o modelo seja testado em histórias que nunca viu. Textos repetidos entre conjuntos são removidos.

| Conjunto | Animes | Comentários | Spoilers |
|---|---|---|---|
| Treino | os outros 11 | 2.753 | 297 |
| Validação | Hunter x Hunter | 325 | 38 |
| Teste | Death Note, Naruto Shippuden | 535 | 107 |

O teste foi escolhido para ter spoilers suficientes para medir o F1.

### Ética e LGPD

Usamos só o texto público dos comentários. **Não salvamos nomes, perfis ou identificadores de quem comentou**, e links e menções (`@usuario`) são removidos na coleta. A chave da API não faz parte do repositório.

## 3. Modelo

- **Referência (baseline):** TF-IDF (unigramas e bigramas) + `MLPClassifier` (1 camada oculta de 64 neurônios). **F1 macro no teste: 0,631.**
- **Modelo principal:** fine-tuning do [`neuralmind/bert-base-portuguese-cased`](https://huggingface.co/neuralmind/bert-base-portuguese-cased) (BERTimbau), um Transformer com atenção, pré-treinado em português. Escolhido porque os comentários são texto livre, com gírias e contexto, e a atenção captura relações entre palavras que o TF-IDF perde.

| Hiperparâmetro | Valor |
|---|---|
| Comprimento máximo | 128 tokens |
| Lote | 16 |
| Épocas | 4 |
| Taxa de aprendizado | 2e-5 (com *warmup* linear) |
| Perda | entropia cruzada com **peso por classe** (compensa o desbalanceamento) |
| Seleção | melhor época pelo F1 na validação |
| Semente | 42 |

## 4. Resultados

| Modelo | F1 macro (teste) | Acurácia (teste) |
|---|---|---|
| TF-IDF + MLP (referência) | 0,631 | — |
| **BERTimbau** | _preencher após o treino_ | _preencher_ |

_Adicionar aqui: curva de perda, matriz de confusão e os erros mais graves (`2_treino.ipynb` gera tudo)._

### Limitações

- Poucos spoilers no total (442), e o conjunto de validação tem só 38.
- Rótulos feitos por IA, sem revisão humana completa.
- Spoiler depende de contexto que o comentário nem sempre traz (ex.: "ele finalmente morreu" sem dizer quem).
- Só comentários em português, de vídeos de reação e análise; pode não generalizar para outras plataformas.

## 5. Como reproduzir

1. **Coleta (opcional):** abra `1_coleta.ipynb` no Google Colab, cole sua chave da YouTube Data API v3 quando pedir (ela não é salva) e execute. Gera um `dataset.csv` **com `rotulo` vazio**, que precisa ser rotulado. Cuidado: isso sobrescreve o `dataset.csv` rotulado; salve o outro com um nome diferente.
2. **Treino:** abra `2_treino.ipynb` no Colab, ative a GPU (*Ambiente de execução → Alterar o tipo → GPU*), envie `dataset.csv` (e, se houver, o `revisao_humana.csv` preenchido) e escolha *Executar tudo*.

## 6. Arquivos

| Arquivo | Conteúdo |
|---|---|
| `1_coleta.ipynb` | Coleta via YouTube Data API e geração do `dataset.csv` |
| `2_treino.ipynb` | Rotulagem final, divisão, baseline, fine-tuning do BERTimbau e avaliação |
| `dataset.csv` | Comentários rotulados |
| `revisao_humana.csv` | Amostra de 150 comentários para revisão humana |

## 7. Pendências antes da entrega

- [ ] Validar o tema com o professor (exigido para temas fora dos exemplos).
- [ ] Guardar prints da busca por datasets públicos (Kaggle, Hugging Face, UCI) para o vídeo.
- [ ] Preencher a tabela de resultados e incluir as figuras.
- [ ] Informar o período da coleta e os integrantes com a contribuição de cada um.
