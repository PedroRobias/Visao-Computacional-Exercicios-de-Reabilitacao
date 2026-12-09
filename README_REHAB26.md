# Pipeline REHAB26-ViewAngles

Pipeline **separado** do KERAAL (pacote `rehab26/` e scripts `scripts/rehab26_*.py`). Nada do pipeline do KERAAL foi alterado: o pacote `keraal/` continua igual, e o `rehab26/` reaproveita dele a leitura/interpolação de keypoints, o recorte e a reamostragem de janelas, as redes CNN 1D e LSTM (trocando a cabeça de erro), o limiar escolhido na validação e as métricas de detecção.

## O que o dataset tem (conforme `Segmentation.txt` do Zenodo)

- Registro: https://zenodo.org/records/23018128 (CC BY-NC 4.0: uso acadêmico/não comercial; cite o artigo).
- 3 exercícios: abdução do braço (`exercise_id` 1), agachamento (6) e extensão do ombro (7), com 5 erros definidos por exercício.
- 5 pessoas, 3 câmeras sincronizadas, orientações de 0 a 90 graus (de 10 em 10, mais 45).
- Esqueletos MediaPipe: `mediapipe/<exercício>/<video_id>_cam<1|2|3>_<2d|3d>.npy`.
- `Segmentation.csv` (separador `;`): uma linha por repetição, com `first_frame`/`last_frame`, `person_orientation`, `correctness_score` (1 correta, 5 incorreta), `error_description` (erro pretendido) e `additional_errors`.
- Ângulo de vista de cada câmera: cam1 = −orientação, cam2 = 45 − orientação, cam3 = 90 − orientação.

## O que baixar

Do registro 23018128: `jointSequences-mediapipe.zip` (686 MB), `Segmentation.csv`, `Error_types.csv`, `Segmentation.txt` e `joint_names.txt`. **Não** é preciso o `videos.zip` (8,4 GB). Extraia o zip e ponha o CSV na mesma pasta (por exemplo `REHAB26_DATA/`); os scripts acham os `.npy` em qualquer subpasta.

## Passo a passo

```
python scripts/rehab26_smoke_test.py                    # dados sintéticos; deve terminar com "TUDO OK (REHAB26)"
python scripts/rehab26_inspect.py --root REHAB26_DATA   # confere colunas, contagens, forma e faixa dos .npy
python scripts/rehab26_train.py --root REHAB26_DATA --run-name cnn
```

**Antes de treinar, rode o `rehab26_inspect.py`.** Não pude ver os `.npy` reais: o formato de `x,y` (normalizado ou em pixels) não está confirmado. Se vierem normalizados (0 a 1), informe `--aspect largura/altura` do vídeo (retrato 1080x1920 = 0.5625; paisagem 1920x1080 = 1.778) ou use `--source 3d`, que não depende do aspecto.

## Modos e opções

| Opção | O que faz |
|---|---|
| `--model cnn1d` (padrão), `lstm` | rede sobre a repetição inteira reamostrada para 64 quadros |
| `--model logreg` | baseline clássico: regressão logística (16 pontos no tempo + mín/máx/média por canal), um classificador por exercício |
| `--mode frame --model mlp` (ou `logreg`) | a "foto": só o quadro de maior afastamento da pose inicial |
| `--source 2d` ou `3d` | qual conjunto de esqueletos usar |
| `--cams 1 2 3` | quais câmeras entram |
| `--max-view-angle 20` | só amostras com \|ângulo de vista\| ≤ 20 graus (quase de frente) |
| `--exercises ABD SQT EXT` | restringe os exercícios |
| `--folds all` / `--test-person P2` | validação cruzada deixando uma pessoa fora, ou um único fold |

## Como a avaliação evita vazamento

- A divisão é **sempre por pessoa**. Em cada fold, uma pessoa fica no teste, a seguinte (em ordem) na validação e as outras treinam. As 3 câmeras de uma mesma repetição ficam no mesmo conjunto.
- O limiar de decisão é escolhido na **validação**, nunca no teste.
- As previsões de todos os folds são agrupadas, e o relatório mostra o resultado geral, por exercício, por ângulo de vista, por câmera, por pessoa e com as 3 câmeras fundidas (média das probabilidades).

## Métricas

- **Detecção:** AUC, acurácia balanceada, `detectou` (recall dos erros), `boas intactas` (especificidade) e a acurácia ao lado da linha de base "classe mais comum". Reporte sempre as duas taxas: um modelo sensível demais acerta os erros e acusa muitas repetições boas.
- **Nomear o erro:** entre as repetições realmente incorretas, o erro de maior probabilidade (só entre os 5 códigos do exercício) é o pretendido? O acaso é 20%. Também sai o AUC por código em `metrics.json`.

## O que foi e o que não foi testado

- Testado: leitura do CSV e dos `.npy`, divisão por pessoa, treino e avaliação (CNN 1D, LSTM, MLP, regressão logística) com **dados sintéticos** no formato descrito. As métricas desses dados não significam nada.
- **Não testado com os dados reais** do REHAB26: nomes de colunas e formato dos `.npy` vêm da descrição do Zenodo. Se algo não casar, o `rehab26_inspect.py` mostra o que foi lido, e o ajuste cabe em `rehab26/data.py`.
- Cada pessoa executa os mesmos erros várias vezes e são só 5 pessoas: os números variam muito entre folds. Use o resultado agrupado e olhe os intervalos por pessoa.

## Saídas

Em `runs/rehab26_<nome>/` (a pasta `runs/` já é ignorada pelo Git): `metrics.json`, `predictions.npz` (previsões de todas as amostras de teste) e `model_last_fold.pt` (pesos do último fold, só para inspeção).

## Estrutura

```
rehab26/config.py       constantes (exercícios, câmeras, pontos do MediaPipe)
rehab26/data.py         CSV, vocabulário de erros, amostras por repetição e câmera, divisões, Dataset
rehab26/features.py     59 características por quadro (corpo inteiro, joelho além do pé, calcanhar, etc.)
rehab26/models.py       CNN 1D / LSTM do keraal com cabeça de erros nova, e MLP para a "foto"
rehab26/training.py     treino, baseline de regressão logística, validação cruzada por pessoa
rehab26/evaluation.py   métricas e relatório
scripts/rehab26_*.py    inspect, train, make_demo_data, smoke_test
```

Dados do REHAB26 sob CC BY-NC 4.0: não os publique no repositório.
