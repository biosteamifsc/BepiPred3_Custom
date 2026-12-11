#!/usr/bin/env bash
# BepiPred-3.0: proteoma de referencia completo de Borrelia burgdorferi (UP000001807)
# Roda a versao ORIGINAL e a OTIMIZADA, salvando resultado + metricas em diretorios separados.
set -u

# bc e printf: forca ponto decimal, senao um locale como pt_BR trunca os valores
export LC_NUMERIC=C

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # benchmark/scripts
BASE=${BP3_BENCH_OUT:-$HERE/../run-$(date +%Y%m%d-%H%M%S)}
IMG=${BP3_IMAGE:-bepipred3-custom:latest}
FASTA=${BP3_FASTA:-$HERE/../input/borrelia_reference_valid.fasta}
mkdir -p "$BASE"
BASE=$(cd "$BASE" && pwd)
DRIVER=$BASE/driver.log

log () { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$DRIVER"; }

# Amostra memoria/CPU do cgroup do container a cada 5 s e grava a serie temporal.
sample () {
    local cid="$1" out="$2" enc="$3"
    local cg="/sys/fs/cgroup/system.slice/docker-${cid}.scope"
    printf 'epoch\tmem_bytes\tcpu_usec\tesm_encodings_bytes\n' > "$out"
    local i=0 e=0
    while docker inspect -f '{{.State.Running}}' "$cid" 2>/dev/null | grep -q true; do
        local m c
        m=$(cat "$cg/memory.current" 2>/dev/null || echo 0)
        c=$(awk '/^usage_usec/{print $2}' "$cg/cpu.stat" 2>/dev/null || echo 0)
        # memory/cpu vem do cgroup no host: custo zero para o container.
        # o du precisa de docker exec, entao so a cada 60 s, para nao
        # penalizar injustamente o tempo da rodada antiga.
        if [ "$enc" = "yes" ] && [ $((i % 12)) -eq 0 ]; then
            e=$(docker exec "$cid" du -sb /esm_encodings 2>/dev/null | cut -f1 || echo "$e")
        fi
        i=$((i + 1))
        printf '%s\t%s\t%s\t%s\n' "$(date +%s)" "${m:-0}" "${c:-0}" "${e:-0}" >> "$out"
        sleep 5
    done
}

run_case () {
    local name="$1" script_dir="$2" gpu_flag="$3" enc="$4"; shift 4
    local extra="$*"
    local out="$BASE/$name"
    rm -rf "$out"; mkdir -p "$out"
    local cname="bp3bench_$name"

    log "=== INICIO $name (gpu='$gpu_flag' extra='$extra') ==="
    docker rm -f "$cname" >/dev/null 2>&1

    local t0 t1 el
    t0=$(date +%s.%N)
    # shellcheck disable=SC2086
    docker run -d --name "$cname" $gpu_flag \
        -v "$script_dir/bepipred3.py":/bp3/bepipred3.py:ro \
        -v "$script_dir/bepipred3_custom.py":/bepipred3_custom.py:ro \
        -v "$FASTA":/data/in.fasta:ro \
        -v "$out":/data/out \
        "$IMG" python3 -u /bepipred3_custom.py -i /data/in.fasta -o /data/out $extra \
        > "$out/container_id" 2>"$out/docker_err"
    local rc=$?
    if [ $rc -ne 0 ]; then
        log "FALHA ao iniciar container de $name (rc=$rc). Veja $out/docker_err"
        return 1
    fi
    local cid; cid=$(cat "$out/container_id")

    sample "$cid" "$out/stats.tsv" "$enc" &
    local spid=$!

    docker logs -f "$cid" > "$out/run.log" 2>&1
    rc=$(docker inspect -f '{{.State.ExitCode}}' "$cid")
    t1=$(date +%s.%N)
    el=$(echo "$t1 - $t0" | bc)

    wait $spid 2>/dev/null

    local cg="/sys/fs/cgroup/system.slice/docker-${cid}.scope"
    local peak_mem cpu_usec
    peak_mem=$(cat "$cg/memory.peak" 2>/dev/null || awk 'NR>1{if($2>m)m=$2}END{print m+0}' "$out/stats.tsv")
    cpu_usec=$(awk 'NR>1{if($3>c)c=$3}END{print c+0}' "$out/stats.tsv")
    local peak_enc; peak_enc=$(awk 'NR>1{if($4>e)e=$4}END{print e+0}' "$out/stats.tsv")

    {
        echo "caso:                 $name"
        echo "script:               $script_dir"
        echo "flags docker:         ${gpu_flag:-(nenhuma)}"
        echo "flags bepipred:       ${extra:-(nenhuma)}"
        echo "exit code:            $rc"
        printf 'tempo de parede:      %.1f s  (%.2f h)\n' "$el" "$(echo "$el/3600" | bc -l)"
        printf 'pico de memoria RAM:  %s bytes  (%.2f GB)\n' "$peak_mem" "$(echo "${peak_mem:-0}/1000000000" | bc -l)"
        printf 'tempo de CPU:         %.1f s  (%.2f nucleos medios)\n' \
            "$(echo "${cpu_usec:-0}/1000000" | bc -l)" "$(echo "${cpu_usec:-0}/1000000/$el" | bc -l)"
        printf 'pico /esm_encodings:  %s bytes  (%.2f GB)\n' "$peak_enc" "$(echo "${peak_enc:-0}/1000000000" | bc -l)"
        echo "residuos no csv:      $(( $(wc -l < "$out/raw_output.csv" 2>/dev/null || echo 1) - 1 ))"
        echo "serie temporal:       stats.tsv (epoch, mem_bytes, cpu_usec, esm_encodings_bytes a cada 5 s)"
    } > "$out/metrics.txt"

    docker rm -f "$cname" >/dev/null 2>&1
    log "=== FIM $name: $(printf '%.1f' "$el") s, exit=$rc ==="
    cat "$out/metrics.txt" | tee -a "$DRIVER"
}

: > "$DRIVER"
log "proteoma: $FASTA ($(grep -c '^>' "$FASTA") proteinas)"
log "host: $(nproc) nucleos, $(free -g | awk '/^Mem/{print $2}') GB RAM"

# 1) NOVA (otimizada), CPU fp32 -- comparavel diretamente com a antiga
run_case new_cpu "$HERE/../.." "" no -cpu

# 2) ANTIGA (original), CPU -- o comportamento de hoje (bepipred_gpu default = false)
run_case old_cpu "$HERE/old" "" yes

# 3) NOVA em GPU, se a placa tiver voltado a funcionar nesse meio tempo
log "verificando disponibilidade de GPU..."
if timeout 120 docker run --rm --gpus all "$IMG" \
     python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
    log "GPU disponivel: rodando caso adicional new_gpu_bf16"
    run_case new_gpu_bf16 "$HERE/../.." "--gpus all" no
else
    log "GPU indisponivel (driver CUDA ainda em estado invalido). Caso em GPU NAO executado."
fi

# 4) Comparacao numerica antiga vs nova
log "comparando saidas numericamente..."
docker run --rm -v "$BASE":/w -v "$HERE":/s "$IMG" python3 -I /s/compare.py \
    new_cpu=/w/new_cpu/raw_output.csv \
    old_cpu=/w/old_cpu/raw_output.csv \
    > "$BASE/comparison.txt" 2>&1
if [ -d "$BASE/new_gpu_bf16" ] && [ -f "$BASE/new_gpu_bf16/raw_output.csv" ]; then
    docker run --rm -v "$BASE":/w -v "$HERE":/s "$IMG" python3 -I /s/compare.py \
        new_cpu=/w/new_cpu/raw_output.csv \
        new_gpu_bf16=/w/new_gpu_bf16/raw_output.csv \
        >> "$BASE/comparison.txt" 2>&1
fi
cat "$BASE/comparison.txt" | tee -a "$DRIVER"

# os arquivos sao criados pelo root dentro do container; devolve a posse ao usuario
docker run --rm -v "$BASE":/w "$IMG" \
    chown -R "$(id -u):$(id -g)" /w/new_cpu /w/old_cpu /w/new_gpu_bf16 >/dev/null 2>&1

log "TUDO CONCLUIDO"
