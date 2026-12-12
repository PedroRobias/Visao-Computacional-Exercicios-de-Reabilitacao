# Avaliação de exercícios de reabilitação com visão computacional (REHAB26)

Projeto da disciplina **Aprendizado Profundo** (UFRN). O projeto avalia, a partir de vídeos gravados, a execução de
exercícios de reabilitação: indica se cada repetição está **correta ou incorreta** e **qual erro** ocorreu. Estuda
também o efeito do **ângulo da câmera** e compara três formas de extrair informação do vídeo: esqueleto do MediaPipe,
esqueleto do YOLO-pose e imagem processada por um YOLO de classificação.

O dataset é o **REHAB26-ViewAngles** (Zenodo, registro 23018128, CC BY-NC 4.0). O projeto partiu de uma primeira
tentativa com o dataset KERAAL (dor lombar). O pacote `keraal/` foi mantido como base de código, mas os dados e os
scripts do KERAAL não são necessários para rodar o REHAB26.

## Dataset

- 5 pessoas, 3 exercícios e 1.665 repetições (832 corretas e 833 incorretas).
- Exercícios: abdução do braço (ABD), agachamento (SQT) e extensão do ombro (EXT), com 5 erros anotados por exercício.
- 3 câmeras sincronizadas e orientações da pessoa de 0° a 90°. Cada repetição vista por uma câmera é uma amostra:
  4.995 amostras no total. Vídeos em retrato (1080×1920, 30 quadros por segundo).
- Esqueletos MediaPipe em `.npy` (33 pontos por quadro) e `Segmentation.csv` com o primeiro e o último quadro de cada
  repetição, a nota (1 = correta, 5 = incorreta) e o erro pretendido.

| Exercício | Erros anotados |
|---|---|
| ABD | braço fora da linha do corpo, ombro elevado, cabeça inclinada, abdução insuficiente, braço dobrado |
| SQT | joelhos para dentro, tronco inclinado para o lado, agachamento raso, joelhos à frente dos pés, calcanhares levantados |
| EXT | tronco inclinado à frente, ombro elevado, rotação do tronco, braço dobrado, braço para o lado |

## Como funciona

1. **Esqueleto:** MediaPipe (33 pontos). São usados 19 pontos: nariz, orelhas, ombros, cotovelos, punhos, quadris,
   joelhos, tornozelos, calcanhares e pontas dos pés.
2. **Repetição:** recorte pelo `Segmentation.csv` e normalização pelo comprimento mediano do tronco.
3. **Características:** 59 por quadro (posições relativas ao quadril e ângulos do tronco, braços e pernas, joelho além
   do pé, calcanhar levantado). A rede recebe 62 canais, com o exercício em one-hot.
4. **Modelos:**
   - **CNN 1D** treinada do zero, sobre a repetição reamostrada para 64 quadros, com duas saídas (repetição
     incorreta? e qual erro).
   - **Regressão logística:** 16 pontos no tempo mais mínimo, máximo e média de cada característica, um classificador
     por exercício e por erro.
   - **YOLO11 (Ultralytics) pré-treinado e congelado**, usado só como extrator: YOLO-pose (17 pontos COCO por quadro)
     ou YOLO de classificação (vetor de 256 números do quadro de pico), sempre seguido de regressão logística.
   - **Referência pessoal (opcional):** subtrai a mediana das primeiras repetições corretas da própria pessoa, no
     mesmo exercício, câmera e ângulo.
5. **Avaliação:** sempre deixando uma pessoa de fora (5 rodadas). As 3 câmeras de uma mesma repetição ficam no mesmo
   conjunto. Limiar de decisão fixo em 0,5.

## Instalação (Windows)

Python 3.10 ou mais novo.
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Para a trilha do YOLO: `pip install ultralytics`. O treino roda na CPU; o `--device` aceita GPU.

## Dados (não estão no repositório)

Do registro 23018128 do Zenodo: `jointSequences-mediapipe.zip`, `Segmentation.csv`, `Error_types.csv`,
`Segmentation.txt` e `joint_names.txt`. Extraia na pasta `REHAB26_DATA/` (os scripts encontram os `.npy` em qualquer
subpasta). O `videos.zip` (8,4 GB) só é necessário para a trilha do YOLO. Os vídeos mostram rostos e a licença é
CC BY-NC 4.0: nem os dados nem os vídeos devem ser publicados.

## Passo a passo

**Esqueleto (CNN e regressão logística)**
```
python scripts/rehab26_inspect.py --root REHAB26_DATA                          # confere colunas, contagens e formato
python scripts/rehab26_train.py --root REHAB26_DATA --run-name cnn_5folds      # CNN 1D, 5 rodadas
python scripts/rehab26_train.py --root REHAB26_DATA --model logreg --run-name logreg
```

| Opção do `rehab26_train.py` | O que faz |
|---|---|
| `--model cnn1d` (padrão), `lstm`, `mlp`, `logreg` | modelo |
| `--mode seq` (padrão) ou `frame` | repetição inteira ou só o quadro de pico |
| `--source 2d` ou `3d` | conjunto de esqueletos |
| `--aspect 0.5625` | largura/altura do vídeo (retrato 1080×1920) |
| `--cams 1 2 3`, `--exercises ABD SQT EXT` | restringe câmeras e exercícios |
| `--max-view-angle 20` | só amostras com ângulo de vista até 20° |
| `--folds all` ou `--test-person NOME` | validação cruzada por pessoa ou um único fold |
| `--thr-mode fixed` (padrão), `exercise`, `global` | limiar 0,5 fixo ou escolhido na validação |

**YOLO** (YOLO-pose, controles com MediaPipe e avaliação com referência pessoal, em uma única rotina)
```
python scripts/rehab26_yolo_rotina.py --cams 3 --stride 4
```
A rotina roda o YOLO-pose nos vídeos, monta as tabelas de características e avalia com 1 e 3 repetições de referência
e sem referência, incluindo o controle com os mesmos 17 pontos vindos do MediaPipe. O resultado fica em
`runs/yolo/rotina_<câmeras>_s<stride>.txt`. Com `--skip-pose`, a rotina reaproveita o YOLO-pose já calculado.

Embedding do YOLO de classificação:
```
python scripts/rehab26_yolo_crops.py --root REHAB26_DATA --videos REHAB26_DATA/videos --aspect 0.5625 --out REHAB26_DATA/crops
python scripts/rehab26_yolo_embed.py --crops REHAB26_DATA/crops --model yolo11n-cls.pt --out runs/yolo/emb.npz
python scripts/rehab26_yolo_tables.py --kind yolo-embed --root REHAB26_DATA --emb runs/yolo/emb.npz --out runs/yolo/t_embed.npz
python scripts/rehab26_yolo_eval.py --table runs/yolo/t_embed.npz --K 1 3
```
O `rehab26_yolo_tables.py` também monta as tabelas `coco-mediapipe` e `peak-mediapipe` (`--kind`). Para comparar
tabelas no mesmo conjunto de amostras, use `--only-keys-of outra_tabela.npz`.

## Métricas e saídas

- **Detecção:** AUC, acurácia balanceada, *detectados* (proporção dos erros que foram marcados como erro) e *boas
  intactas* (proporção das repetições corretas que não foram acusadas). As duas taxas devem ser lidas juntas: um
  modelo sensível demais acerta os erros e acusa muitas repetições corretas.
- **Nomear o erro:** entre as repetições realmente incorretas, o erro de maior probabilidade (só entre os 5 códigos do
  exercício) é o pretendido? O acaso é 20%. O AUC por código de erro fica em `metrics.json`.
- **Saídas:** em `runs/rehab26_<nome>/` (a pasta `runs/` é ignorada pelo Git): `metrics.json`, `predictions.npz` (previsões de
  todas as amostras de teste) e `model_last_fold.pt` (pesos do último fold, só para inspeção; as métricas vêm de todos os folds).
  O relatório agrupa o resultado geral, por exercício, por ângulo de vista, por câmera e por pessoa, e com as 3 câmeras
  fundidas (média das probabilidades).

## Resultados

Todos os valores são de **pessoas não vistas** (uma pessoa de fora por vez), limiar 0,5 e uma única semente.

### CNN 1D e regressão logística (3 câmeras, 4.995 amostras)

| Modelo | AUC geral | AUC médio por exercício | Acurácia balanceada | Nome do erro (acaso 20%) | AUC, 3 câmeras fundidas |
|---|---|---|---|---|---|
| CNN 1D | 0,719 | 0,727 | 0,670 | 31% | 0,754 |
| Regressão logística | 0,790 | 0,793 | 0,696 | 67% | 0,818 |

| AUC | ABD | EXT | SQT | P1 | P2 | P3 | P4 | P5 |
|---|---|---|---|---|---|---|---|---|
| CNN 1D | 0,696 | 0,815 | 0,670 | 0,780 | 0,837 | 0,717 | 0,683 | 0,627 |
| Regressão logística | 0,769 | 0,843 | 0,768 | 0,764 | 0,883 | 0,815 | 0,861 | 0,702 |

(P1 a P5 são as cinco pessoas em ordem alfabética.)

| AUC por ângulo de vista | 0° a 15° | 15° a 30° | 30° a 60° | 60° a 90° |
|---|---|---|---|---|
| CNN 1D | 0,658 | 0,680 | 0,755 | 0,761 |
| Regressão logística | 0,770 | 0,786 | 0,829 | 0,757 |

- Com 3 pessoas no treino de cada rodada, o modelo simples superou a CNN treinada do zero. Em 3 das 5 rodadas o melhor ponto da
  CNN foi entre as épocas 1 e 4, e a validação de uma única pessoa é pouco confiável.
- Erros mais fáceis para a regressão logística (AUC): tronco à frente na extensão (0,99), calcanhares levantados
  (0,96) e agachamento raso (0,96). Mais difíceis: braço fora da linha do corpo na abdução (0,72) e tronco inclinado
  para o lado no agachamento (0,73).
- Escolher o limiar por exercício na validação piorou o resultado (acurácia balanceada 0,625 contra 0,670 com 0,5
  fixo), por isso o padrão é 0,5.

### Referência pessoal e YOLO (regressão logística multiclasse)

AUC com as 3 câmeras:

| Entrada | Sem referência | 1 repetição | 3 repetições |
|---|---|---|---|
| MediaPipe, sequência de 17 pontos | 0,811 | 0,921 | 0,929 |
| MediaPipe, 1 quadro (59 características) | 0,748 | 0,906 | 0,908 |
| YOLO, imagem do quadro de pico | 0,657 | 0,765 | 0,754 |

Câmera 3, mesmas 1.665 amostras (YOLO-pose rodado em 1 a cada 4 quadros):

| Entrada | Referência | n (% erros) | AUC | Detectados | Boas intactas | F1 (erro) | F1 (50% de erros) | F1 macro | Nome rígido | Nome brando |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLO-pose | nenhuma | 1665 (50%) | 0,811 | 88% | 51% | 0,743 | 0,743 | 0,686 | 54% | 61% |
| YOLO-pose | 1 repetição | 1500 (56%) | 0,950 | 89% | 91% | 0,909 | 0,901 | 0,901 | 64% | 72% |
| YOLO-pose | 3 repetições | 1170 (71%) | 0,952 | 90% | 88% | 0,926 | 0,894 | 0,879 | 66% | 73% |
| MediaPipe | nenhuma | 1665 (50%) | 0,864 | 88% | 61% | 0,778 | 0,778 | 0,744 | 63% | 69% |
| MediaPipe | 1 repetição | 1500 (56%) | 0,949 | 88% | 92% | 0,907 | 0,900 | 0,900 | 68% | 77% |
| MediaPipe | 3 repetições | 1170 (71%) | 0,954 | 90% | 87% | 0,922 | 0,887 | 0,872 | 70% | 77% |

- **F1 macro:** média do F1 da classe "erro" e do F1 da classe "correta".
- **Nome rígido:** a repetição incorreta precisa ser detectada e o erro de maior probabilidade precisa ser o
  pretendido. **Nome brando:** o erro de maior probabilidade é qualquer um dos erros anotados na repetição, sem exigir
  detecção. O acaso é 20%.
- As repetições usadas como referência saem do teste, então o n e a proporção de erros mudam. Só o AUC é comparável
  entre as linhas com e sem referência.

Conclusões:
- Uma ou mais repetições corretas da própria pessoa são o maior ganho (de 0,81 para 0,92 de AUC). Passar de 1 para 3
  repetições muda pouco.
- O esqueleto supera a imagem do YOLO sem ajuste fino (0,81 contra 0,66 sem referência).
- Com referência, YOLO-pose e MediaPipe empatam (0,95). Sem referência, o MediaPipe é melhor (0,86 contra 0,81).
- A sequência de quadros supera um único quadro.

## Limitações

- Apenas 5 pessoas, com erros encenados (não são pacientes). A média muda com uma pessoa a mais ou a menos.
- Cada modelo foi treinado com uma única semente.
- Os resultados da câmera 3 (a melhor câmera) não são comparáveis aos de 3 câmeras. O YOLO-pose foi rodado só nela
  e em 1 a cada 4 quadros; diferenças pequenas (da ordem de 0,01) não são conclusivas com uma única semente.
- A referência pessoal exige repetições corretas da mesma pessoa, câmera e ângulo.
- Vídeo e esqueleto diferem em até 6,9% no número de quadros em alguns arquivos.
- A avaliação é offline, sobre vídeos gravados. Não há teste com webcam.
- LSTM e MLP existem no código, mas não foram avaliados.
- O YOLO-pose (COCO-17) não tem pés nem mãos, então perde calcanhar e ponta do pé. Na CPU, o YOLO-pose na câmera 3, com 1 a cada 4 quadros, levou cerca de 50 minutos.
- Não é dispositivo médico.

## Estrutura

```
rehab26/config.py       constantes (exercícios, câmeras, pontos do MediaPipe)
rehab26/data.py         CSV, vocabulário de erros, amostras por repetição e câmera, divisões, Dataset
rehab26/features.py     59 características por quadro
rehab26/models.py       CNN 1D e LSTM com cabeça de erros nova, e MLP para o quadro de pico
rehab26/training.py     treino, regressão logística, validação cruzada por pessoa
rehab26/evaluation.py   métricas e relatório
rehab26_yolo/           17 pontos COCO, leitura dos vídeos e tabelas de características
scripts/rehab26_inspect.py      confere colunas, contagens e formato dos dados
scripts/rehab26_train.py        treino e avaliação (CNN 1D, LSTM, MLP e regressão logística)
scripts/rehab26_yolo_crops.py   recorta o quadro de pico (escolhido pelo esqueleto) de cada repetição e câmera
scripts/rehab26_yolo_embed.py   embeddings dos recortes com um YOLO de classificação, sem ajuste fino
scripts/rehab26_yolo_pose.py    YOLO-pose nos vídeos, esqueleto COCO-17 por vídeo
scripts/rehab26_yolo_tables.py  tabelas de características (coco-mediapipe, peak-mediapipe, coco-yolo, yolo-embed)
scripts/rehab26_yolo_eval.py    avaliação com referência pessoal (AUC, detectados, boas intactas, F1, nome certo)
scripts/rehab26_yolo_rotina.py  roda YOLO-pose, tabelas e avaliações em sequência
keraal/                 código reaproveitado do pipeline anterior (leitura de keypoints, redes, métricas)
```

O REHAB26 usa o código do pacote `keraal/`, mas não precisa do `KERAAL_DATA/`, do `manifest.csv`, dos exemplos nem dos
scripts do KERAAL (`train.py`, `live.py` e outros).

## Créditos e referências

- Dados: REHAB26-ViewAngles, Zenodo, registro 23018128 (CC BY-NC 4.0).
- Base de código reaproveitada: S. M. Nguyen et al., *A Medical Low-Back Pain Physical Rehabilitation Dataset for
  Human Body Movement Analysis*, IJCNN 2024 (KERAAL, BSD-2-Clause).
- Extração de esqueleto: MediaPipe. Modelos YOLO11: Ultralytics (AGPL-3.0).
- Disciplina: Aprendizado Profundo, UFRN.
