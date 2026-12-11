# BepiPred3_Custom

Versão otimizada do **BepiPred-3.0** (DTU Health Tech) usada pelo
[EpiBuilder](https://github.com/labioinfoufsc/EpiBuilder), empacotada em Docker.

Mesmas predições do original — **mesma interface de linha de comando**, com
quatro flags novas e opcionais. No proteoma de referência de *Borrelia
burgdorferi* (1273 proteínas, 374.142 resíduos) a versão otimizada ficou
**2,19x mais rápida**, usou **3,7x menos RAM** e **deixou de escrever 39 GB em
disco**, com desvio numérico na ordem de 10⁻⁶ e **zero** mudança de
classificação de epítopo.

> ⚠️ Esta versão **não foi medida em GPU**. Veja [Estado da GPU](#estado-da-gpu).

---

## Sumário

- [O que mudou](#o-que-mudou)
- [Compatibilidade](#compatibilidade)
- [Build da imagem Docker](#build-da-imagem-docker)
- [Uso](#uso)
- [Parâmetros](#parâmetros)
- [Resultados medidos](#resultados-medidos)
- [Estado da GPU](#estado-da-gpu)
- [Reproduzir o benchmark](#reproduzir-o-benchmark)
- [Limitações conhecidas](#limitações-conhecidas)
- [Procedência do código](#procedência-do-código)
- [Licença e citação](#licença-e-citação)

---

## O que mudou

### 1. O encoder ESM-2 nunca ia para a GPU — o bug central

No original, o modelo `esm2_t33_650M_UR50D` era carregado e colocado em
`eval()`, mas **nunca recebia `.to(device)`**, e os `batch_tokens` ficavam na
CPU. O transformer de 650 M de parâmetros rodava na CPU **mesmo com
`--gpus all`**. A única coisa que ia para a GPU era o classificador FFNN, que
é a parte trivial do custo.

```python
# antes
model.eval()                                    # e nada mais

# agora
model = model.to(device=self.device, dtype=self.dtype)
self.encoder_device = self.device
self.encoder_dtype  = self.dtype
```

### 2. Lotes por orçamento de tokens em vez de número fixo de sequências

O original agrupava 10 sequências por lote, na ordem do FASTA. Como a atenção
é O(L²) sobre o comprimento **do padding**, misturar uma proteína de 1800 aa
com nove de 150 aa faz o lote inteiro custar como se fossem dez de 1800.

Agora as sequências são ordenadas por comprimento e agrupadas por um teto de
tokens. O desperdício de padding medido caiu de **2,30x para 1,10x**.

### 3. Os embeddings não vão mais para o disco

O original escrevia um `.pt` por proteína em `/esm_encodings` e os relia em
seguida. Pior: salvava uma **view** do tensor —

```python
esm_representation = token_representations[i, 1 : tokens_len - 1]  # view
torch.save(esm_representation, enc_path)   # serializa o STORAGE INTEIRO
```

`torch.save` grava o storage subjacente completo, não a fatia. Cada arquivo
carregava o tensor do lote todo, com padding. Resultado: **39,42 GB** escritos
onde os embeddings reais ocupariam 1,92 GB — amplificação de 20x, e a causa do
pico de 22 GB de RAM (page cache). Agora os embeddings são consumidos em
memória e descartados; nada é escrito a menos que se peça `-keep_encodings`.

Isso importa em escala: para um proteoma como o de *Leishmania* (8045
proteínas, 5,1 M aa) o caminho antigo escreveria da ordem de **500 GB** — e em
`/esm_encodings`, que é a camada de escrita do container, não um volume
montado.

### 4. Os 5 modelos do ensemble são carregados uma vez

Os cinco folds eram desserializados do disco **dentro do laço por sequência**:
1273 proteínas × 5 modelos = 6365 `torch.load`. Agora são carregados uma vez.

### 5. Plano de execução em duas fases, com fallback para OOM

Sequências acima de um limite derivado da VRAM disponível são separadas e
rodadas na CPU depois que a GPU termina as demais; o encoder é movido para a
CPU **uma única vez**. Se um lote estourar a VRAM, ele é refeito sequência por
sequência, e as que ainda não couberem são adiadas para a fase de CPU. O
objetivo é nunca abortar por OOM num cartão pequeno.

### 6. Precisão mista e TF32

`-precision auto` usa bf16 quando a placa suporta, senão fp16. **O
classificador BepiPred sempre roda em fp32** — só o encoder muda de precisão.
TF32 é habilitado para matmul e cuDNN.

### 7. Escrita do CSV e seleção do top-N

A geração do CSV passou a ser por streaming, com um `.cpu().numpy()` por
proteína em vez de uma indexação CUDA por resíduo. A seleção dos candidatos do
top-20% virou `argsort` + `set`, no lugar de uma busca O(L²) em lista.

### 8. Ajustes de leitura do FASTA

`seq += line` em laço (O(L²) por realocação) virou acumulação em lista +
`"".join`. A validação de aminoácidos virou uma operação de conjuntos.

---

## Compatibilidade

**Nenhum parâmetro existente mudou de nome, de `dest` ou de default.** Toda
linha de comando que funcionava antes continua funcionando, e o comando que o
EpiBuilder já emite hoje roda sem nenhuma alteração do lado Java.

Duas mudanças de comportamento observáveis, para registro:

| | antes | agora |
|---|---|---|
| `-batch_size` | agrupava N sequências por lote | **aceito mas inerte** — o agrupamento é por `-token_budget`. Mantido para não quebrar chamadores |
| `-esm_dir` | sempre populado com os `.pt` | aceito e respeitado, mas só é escrito com `-keep_encodings` |

Nada no EpiBuilder lê os `.pt` de volta — eles eram escritos e nunca
consumidos externamente.

---

## Build da imagem Docker

```bash
git clone https://github.com/biosteamifsc/BepiPred3_Custom.git
cd BepiPred3_Custom
docker build -t bepipred3-custom:latest .
```

A imagem parte de `nvidia/cuda:12.3.2-runtime-ubuntu22.04`, instala
`torch==2.2.2` e `fair-esm==1.0.3`, e baixa os pesos do ESM-2
(`esm2_t33_650M_UR50D`, ~2,5 GB) para `/models` em tempo de build — o
container não precisa de rede em execução. Espere ~2,6 GB de download e vários
minutos de build.

**Para usar dentro do EpiBuilder:** o Java tem o nome da imagem fixo em
`bioinfoufsc/bepipred3` (veja `BepiPred3Docker.java`). Retagueie:

```bash
docker tag bepipred3-custom:latest bioinfoufsc/bepipred3:latest
```

---

## Uso

```bash
docker run --rm \
  -v "$PWD":/data \
  bepipred3-custom:latest \
  python3 -u /bepipred3_custom.py -i /data/example.fasta -o /data/results
```

Com GPU:

```bash
docker run --rm --gpus all \
  -v "$PWD":/data \
  bepipred3-custom:latest \
  python3 -u /bepipred3_custom.py -i /data/example.fasta -o /data/results
```

O `ENTRYPOINT` é vazio de propósito, então o comando precisa ser explícito —
é assim que o EpiBuilder invoca.

A saída é `raw_output.csv` em `-o`: uma linha por resíduo, com o score do
ensemble, a média móvel e a marcação dos candidatos do top-N%.

---

## Parâmetros

### Originais (inalterados)

| flag | default | descrição |
|---|---|---|
| `-i` | obrigatório | FASTA de entrada |
| `-o` | obrigatório | diretório de saída |
| `-add_seq_len` | false | usa o modelo que inclui o comprimento da sequência |
| `-esm_dir` | `./esm_encodings` | destino dos embeddings (só com `-keep_encodings`) |
| `-top` | 0.2 | fração de resíduos marcados como candidatos |
| `-rolling_window_size` | 9 | janela da média móvel sobre os scores |
| `-batch_size` | 10 | **inerte**; mantido por compatibilidade |

### Novos

| flag | default | descrição |
|---|---|---|
| `-token_budget N` | derivado da VRAM | máximo de resíduos por lote do ESM-2 |
| `-precision {auto,fp32,fp16,bf16}` | `auto` | precisão do encoder (só GPU). O classificador é sempre fp32 |
| `-cpu` | off | força CPU mesmo com GPU visível |
| `-keep_encodings` | off | também grava os embeddings em `-esm_dir` |

O default de `-token_budget` é escolhido a partir da VRAM total:

| VRAM | token_budget | comprimento máx. na GPU |
|---|---|---|
| < 4 GB | 1024 | 768 |
| 4–10 GB | 4096 | 2048 |
| 10–24 GB | 8192 | 4096 |
| ≥ 24 GB | 16384 | 8192 |

Se a VRAM livre não couber os pesos, a execução cai inteiramente para a CPU.

---

## Resultados medidos

Proteoma de referência de *Borrelia burgdorferi* (UniProt UP000001807),
1273 proteínas / 374.142 aa. **Ambas as rodadas em CPU fp32**, mesmo host
(16 núcleos), containers idênticos, só os dois `.py` trocados por bind mount.

| métrica | original | otimizado | ganho |
|---|---|---|---|
| tempo de parede | 5645 s (1 h 34) | **2572 s (43 min)** | **2,19x** |
| tempo de CPU | 54.723 s | 29.007 s | 1,89x |
| núcleos em média | 9,7 | 11,3 | melhor paralelismo |
| pico de RAM | **22,23 GB** | **5,96 GB** | 3,7x menos |
| pico em `/esm_encodings` | **39,42 GB** | **0** | eliminado |
| resíduos na saída | 374.141 | 374.141 | idêntico |

### Equivalência numérica — todos os 374.142 resíduos

```
score         max|Δ| = 3,65e-06   média|Δ| = 3,79e-08   r = 1,00000000
linear score  max|Δ| = 1,81e-06   média|Δ| = 1,98e-08   r = 1,00000000

resíduos que trocam de classe no limiar 0,1512:   0  (0,0000%)
Jaccard do top-20% por proteína:  média 1,0000   mín 1,0000   1273/1273 idênticas
```

O desvio está no nível do ruído de ponto flutuante (ordem de soma nos lotes),
nenhum resíduo muda de classificação e a seleção do top-20% é idêntica em
todas as proteínas.

O ganho se manteve em três escalas: **2,30x** (100 proteínas), **2,31x**
(300) e **2,19x** (1273).

Dados brutos em [`benchmark/results/`](benchmark/results/).

---

## Estado da GPU

**Não há nenhuma medição em GPU.** O ganho de 2,19x acima é **inteiramente
algorítmico, em CPU**.

O que foi observado durante o desenvolvimento, numa NVIDIA MX570 (2 GB,
limite de 30 W): o encoder em fp16 na GPU ficou cerca de **3x** mais rápido
que na CPU, de forma reprodutível. Esse número é de uma placa de notebook
pequena, com a maioria das sequências longas caindo na fase de CPU por falta
de VRAM — não é indicativo do que uma placa de datacenter faria.

O caso em GPU do benchmark completo não executou: o driver CUDA do host ficou
em estado inválido (`CUDA unknown error`) e o script registrou isso em vez de
produzir um número ruim.

Em consequência, **o plano de duas fases e o fallback de OOM descritos no item
5 não foram validados em hardware com GPU.** É a única parte das mudanças sem
validação end-to-end. Quem for rodar em GPU deve tratá-los como não testados.

---

## Reproduzir o benchmark

```bash
docker build -t bepipred3-custom:latest .
./benchmark/scripts/run_full_proteome.sh
```

O script roda os dois casos em sequência, no mesmo container base, trocando
apenas os dois `.py` por bind mount — então a imagem, os pesos e as versões de
biblioteca são bit-a-bit as mesmas nas duas rodadas. A versão nova vem da raiz
do repositório; a antiga, de `benchmark/scripts/old/`. Ele:

- amostra memória e CPU a cada 5 s lendo o **cgroup do host**, sem custo para
  o container;
- mede `/esm_encodings` com `docker exec du` só a cada 60 s, para não penalizar
  injustamente a rodada antiga;
- testa a GPU antes de tentar o caso opcional em GPU;
- roda a comparação numérica no fim.

Variáveis de ambiente: `BP3_IMAGE`, `BP3_FASTA`, `BP3_BENCH_OUT`.

Saída por caso: `raw_output.csv`, `run.log`, `metrics.txt`, `stats.tsv`
(série temporal), `container_id`.

O FASTA usado está em [`benchmark/input/`](benchmark/input/). São 1273 das
1291 proteínas do proteoma: 18 foram excluídas por conterem aminoácidos não
padrão (17 com `X`, 1 com `B`) — a lista e o motivo estão em
`excluded_sequences.txt`. Essa exclusão foi necessária porque
`check_accepted_AAs` chama `sys.exit`, então **nenhuma** das duas versões
processa o arquivo cru do UniProt.

Os `raw_output.csv` completos (24 MB cada) não estão no repositório; rode o
script para regerá-los.

---

## Limitações conhecidas

Coisas identificadas e **não** corrigidas aqui, porque estão fora deste
repositório ou não pôde ser validadas:

1. **Aminoácidos não padrão abortam a execução.** `check_accepted_AAs` chama
   `sys.exit` ao ver um `X` ou `B`. Qualquer proteoma real do UniProt tem
   alguns. Isso é comportamento do original, preservado aqui — mas significa
   que o pipeline falha em entradas legítimas se não houver filtragem a
   montante.

2. **Um container por lote, no lado Java do EpiBuilder.** `Bepipred3.java`
   divide o FASTA em lotes de `-s` e sobe **um container por lote**. O
   overhead fixo medido é de ~14 s por invocação (9,9 s só para carregar os
   pesos do ESM-2). Com `-s 5` neste proteoma seriam 255 containers, ~1 h só
   de reinicialização, somada aos 43 min de trabalho útil. Nada disso está
   neste repositório.

3. **`--use-gpu` tem default `false`** no EpiBuilder, e `epitope.nf` nunca
   passa a flag. Então mesmo com o bug da GPU corrigido, o pipeline continua
   indo para a CPU até que isso mude.

4. **A fase de GPU não foi testada** — veja [Estado da GPU](#estado-da-gpu).

---

## Procedência do código

```
bepipred3.zip  (DTU Health Tech, BepiPred-3.0)
      │          bundle original: bp3/, BP3Models/ (5 folds × 2 arquiteturas)
      ▼
EpiBuilder HEAD  — acrescenta o parâmetro batch_size
      │          (é a linha de base "antiga" do benchmark,
      │           em benchmark/scripts/old/)
      ▼
este repositório — as 8 mudanças descritas acima
                 (bepipred3.py, bepipred3_custom.py na raiz)
```

O `Dockerfile` descompacta o zip e **sobrescreve** `/bp3/bepipred3.py` com a
versão da raiz deste repositório; a cópia dentro do zip fica sem uso. Os pesos
do ensemble (`BP3Models/`) vêm do zip, intactos.

---

## Licença e citação

Os pesos e o código do BepiPred-3.0 são da DTU Health Tech, para **uso
acadêmico e de pesquisa**. Para uso comercial, contate a DTU Health Tech.
Veja [`LICENSE`](LICENSE).

Cite o trabalho original:

> Clifford JN, Høie MH, Deleuran S, Peters B, Nielsen M, Marcatili P.
> **BepiPred-3.0: Improved B-cell epitope prediction using protein language
> models.** *Protein Sci.* 2022 Dec;31(12):e4497. doi: 10.1002/pro.4497.
> PMID: 36366745; PMCID: PMC9679979.

Serviço original:
<https://services.healthtech.dtu.dk/services/BepiPred-3.0/>
