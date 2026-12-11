### IMPORTS ###
import math
import os

# Must be set before the CUDA caching allocator is initialized. Repeatedly
# allocating batches of different shapes on a nearly full GPU fragments the
# allocator; expandable segments avoid that.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import subprocess
import numpy as np
import torch
import esm
import csv
import torch.nn as nn
from pathlib import Path
import sys
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

### STATIC PATHS ###
ROOT_DIR = Path( Path(__file__).parent.resolve() )
MODELS_PATH = ROOT_DIR / "BP3Models"
#ESM_SCRIPT_PATH = ROOT_DIR / "extract.py"

### SET GPU OR CPU ###
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"GPU device detected: {device}")
else:
    device = torch.device("cpu")
    print(f"GPU device not detected. Using CPU: {device}")

### PERFORMANCE DEFAULTS ###
# TF32 gives a large speedup for fp32 matmuls on Ampere+ with negligible error.
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
# Use every core available to the container for the CPU path.
try:
    torch.set_num_threads(len(os.sched_getaffinity(0)))
except (AttributeError, OSError):
    pass


def resolve_precision(precision, dev):
    """
    Map a user-facing precision name to a torch dtype for the ESM-2 encoder.
    "auto": bf16 on GPUs that support it, fp16 on older GPUs, fp32 on CPU.
    The downstream BP3 classifier always runs in fp32.
    """
    if dev.type != "cuda":
        if precision not in ("auto", "fp32"):
            print(f"Precision '{precision}' is GPU-only. Using fp32 on CPU.")
        return torch.float32

    if precision == "auto":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16

    return {"fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16}[precision]


def autotune_batching(dev, dtype):
    """
    Pick a token budget (tokens per ESM-2 batch) and a maximum sequence length
    to attempt on the GPU, from the amount of VRAM actually available.
    ESM-2 attention is O(L^2), so a long sequence needs its own, smaller batch.
    """
    if dev.type != "cuda":
        # On CPU there is no hard VRAM wall; keep batches small so that padding
        # waste stays bounded.
        return 4096, None

    total_gb = torch.cuda.get_device_properties(dev).total_memory / 1e9
    weights_gb = 2.6 if dtype == torch.float32 else 1.35

    if total_gb - weights_gb < 0.3:
        print(f"WARNING: ESM-2 needs ~{weights_gb:.1f} GB of VRAM and the device only has "
              f"{total_gb:.1f} GB. Falling back to CPU for the encoder.")
        return 4096, 0

    if total_gb < 4:
        # Deliberately conservative: on a 2 GB card the encoder alone takes
        # 1.35 GB, and running close to the wall makes the driver stall rather
        # than raise a clean out-of-memory error.
        return 1024, 768
    if total_gb < 10:
        return 4096, 2048
    if total_gb < 24:
        return 8192, 4096
    return 16384, 8192

### MODEL ###

class MyDenseNetWithSeqLen(nn.Module):
    def __init__(self,
                 esm_embedding_size = 1281,
                 fc1_size = 150,
                 fc2_size = 120,
                 fc3_size = 45,
                 fc1_dropout = 0.7,
                 fc2_dropout = 0.7,
                 fc3_dropout = 0.7,
                 num_of_classes = 2):
        super(MyDenseNetWithSeqLen, self).__init__()


        self.esm_embedding_size = esm_embedding_size
        self.fc1_size = fc1_size
        self.fc2_size = fc2_size
        self.fc3_size = fc3_size
        self.fc1_dropout = fc1_dropout
        self.fc2_dropout = fc2_dropout
        self.fc3_dropout = fc3_dropout

        self.ff_model = nn.Sequential(nn.Linear(esm_embedding_size, fc1_size),
                                      nn.ReLU(),
                                      nn.Dropout(fc1_dropout),
                                      nn.Linear(fc1_size, fc2_size),
                                      nn.ReLU(),
                                      nn.Dropout(fc2_dropout),
                                      nn.Linear(fc2_size, fc3_size),
                                      nn.ReLU(),
                                      nn.Dropout(fc3_dropout),
                                      nn.Linear(fc3_size, num_of_classes))

    def forward(self, antigen):
        batch_size = antigen.size(0)
        seq_len = antigen.size(1)
        #convert dim (N, L, esm_embedding) --> (N*L, esm_embedding)
        output = torch.reshape(antigen, (batch_size*seq_len, self.esm_embedding_size))
        output = self.ff_model(output)
        return output

class MyDenseNet(nn.Module):
    def __init__(self,
                 esm_embedding_size = 1280,
                 fc1_size = 150,
                 fc2_size = 120,
                 fc3_size = 45,
                 fc1_dropout = 0.7,
                 fc2_dropout = 0.7,
                 fc3_dropout = 0.7,
                 num_of_classes = 2):
        super(MyDenseNet, self).__init__()


        self.esm_embedding_size = esm_embedding_size
        self.fc1_size = fc1_size
        self.fc2_size = fc2_size
        self.fc3_size = fc3_size
        self.fc1_dropout = fc1_dropout
        self.fc2_dropout = fc2_dropout
        self.fc3_dropout = fc3_dropout

        self.ff_model = nn.Sequential(nn.Linear(esm_embedding_size, fc1_size),
                                      nn.ReLU(),
                                      nn.Dropout(fc1_dropout),
                                      nn.Linear(fc1_size, fc2_size),
                                      nn.ReLU(),
                                      nn.Dropout(fc2_dropout),
                                      nn.Linear(fc2_size, fc3_size),
                                      nn.ReLU(),
                                      nn.Dropout(fc3_dropout),
                                      nn.Linear(fc3_size, num_of_classes))

    def forward(self, antigen):
        batch_size = antigen.size(0)
        seq_len = antigen.size(1)
        #convert dim (N, L, esm_embedding) --> (N*L, esm_embedding)
        output = torch.reshape(antigen, (batch_size*seq_len, self.esm_embedding_size))
        output = self.ff_model(output)
        return output

### CLASSES ###

class Antigens():
    def __init__(self, fasta_file, esm_encoding_dir,
        add_seq_len=False, run_esm_model_local=None, batch_size=10,
        token_budget=None, precision="auto", keep_encodings=False, device=None):
        """
        Initialize Antigens class object
        Inputs:
            device: pytorch device to use, default is cuda if available else cpu.
            token_budget: max number of residues per ESM-2 batch. Replaces
                batch_size when set; batches are built by token count so that
                padding waste and peak memory stay bounded.
            precision: auto|fp32|fp16|bf16 for the ESM-2 encoder (GPU only).
            keep_encodings: also write the ESM-2 embeddings to esm_encoding_dir.
                Off by default: the embeddings are consumed immediately, and
                storing them costs ~2 MB per 400 residues for no benefit.
        """

        self.esm_encoding_dir = esm_encoding_dir
        self.run_esm_model_local = run_esm_model_local
        self.batch_size = batch_size
        self.keep_encodings = keep_encodings

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        self.dtype = resolve_precision(precision, self.device)
        auto_budget, auto_max_len = autotune_batching(self.device, self.dtype)
        self.token_budget = token_budget if token_budget is not None else auto_budget
        self.gpu_max_len = auto_max_len
        if auto_max_len == 0:
            # Not enough VRAM to hold the encoder at all.
            self.device = torch.device("cpu")
            self.dtype = torch.float32

        if self.keep_encodings:
            try:
                esm_encoding_dir.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                print("Directory for esm encodings already there. Saving encodings there.")
            else:
                print("Directory for esm encodings not found. Made new one.")

        self.accs, self.seqs = self.read_accs_and_sequences_from_fasta(fasta_file)
        num_of_seqs = len(self.seqs)
        self.add_seq_len = add_seq_len
        print(f"Number of sequences detected in fasta file: {num_of_seqs}")
        print(f"ESM-2 encoder: device={self.device}, dtype={str(self.dtype).replace('torch.','')}, "
              f"token budget={self.token_budget}")

        self.esm_model = None
        # Where the encoder currently lives. Tracked separately from
        # self.device so that the CPU phase does not have to move it back.
        self.encoder_device = self.device
        self.encoder_dtype = self.dtype
        self.alphabet = None
        self.batch_converter = None
        # Kept for backwards compatibility; only populated with keep_encodings.
        self.esm_encoding_paths = []
        self.ensemble_preds = None
        self.ensemble_probs = None

    def check_accepted_AAs(self, accs, sequences):
        accepted_AAs = set(["A", "R", "N", "D", "C", "Q", "E", "G", "H", "I", "L", "K", "M", "F", "P", "S", "T", "W", "Y", "V"])

        for acc, seq in zip(accs, sequences):
            # Set difference instead of a per-residue Python loop.
            bad = set(seq.upper()) - accepted_AAs
            if bad:
                sys.exit(f"Nonstandard amino acid character detected in acc: {acc}. Allowed character lower and uppercase amino acids:\n{accepted_AAs}")

    def tuple_generator(self, data, batch_size=10):
        length = len(data)
        for i in range(0, length, batch_size):
            yield data[i:i + batch_size]

    def load_esm_model(self):
        """
        Load the ESM-2 encoder once and move it to the selected device/dtype.
        """
        if self.esm_model is not None:
            return

        if self.run_esm_model_local is not None:
            print(f"Loading ESM2 from: {self.run_esm_model_local}")
            model, alphabet = esm.pretrained.load_model_and_alphabet(self.run_esm_model_local)
        else:
            model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()

        model.eval()
        # This is the change that actually puts the 650M-parameter encoder on
        # the GPU. Without it the whole transformer runs on the CPU even when
        # the container is started with --gpus all.
        model = model.to(device=self.device, dtype=self.dtype)
        self.encoder_device = self.device
        self.encoder_dtype = self.dtype

        self.esm_model = model
        self.alphabet = alphabet
        self.batch_converter = alphabet.get_batch_converter()

    def build_length_sorted_batches(self):
        """
        Group sequence indices into batches by token count, longest first.
        ESM-2 pads every sequence in a batch up to the longest one and its
        attention is O(L^2), so mixing a 2000-residue antigen with nine
        200-residue ones makes the whole batch cost 10x2000^2 instead of
        2000^2 + 9x200^2. Sorting by length removes that waste; going longest
        first makes an out-of-memory batch fail on the first batch instead of
        halfway through the run.
        """
        lengths = [len(s) for s in self.seqs]
        order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)

        batches = []
        current = []
        for idx in order:
            L = lengths[idx]
            longest = max([lengths[i] for i in current] + [L])
            # +2 for the BOS/EOS tokens ESM-2 adds.
            if current and (len(current) + 1) * (longest + 2) > self.token_budget:
                batches.append(current)
                current = [idx]
            else:
                current.append(idx)
        if current:
            batches.append(current)

        return batches

    def plan_batches(self):
        """
        Split the work into a GPU phase and a CPU phase.

        Antigens longer than gpu_max_len cannot be encoded in the available
        VRAM, so they are grouped separately and handled after the GPU phase,
        with the encoder moved to the CPU exactly once. Moving a 650M-parameter
        model back and forth per batch costs a 2.6 GB dtype conversion each way
        and fragments VRAM badly enough to stall a small GPU.
        """
        batches = self.build_length_sorted_batches()
        if self.device.type != "cuda" or not self.gpu_max_len:
            return [], batches

        gpu_batches, cpu_batches = [], []
        for b in batches:
            if max(len(self.seqs[i]) for i in b) > self.gpu_max_len:
                cpu_batches.append(b)
            else:
                gpu_batches.append(b)

        if cpu_batches:
            n = sum(len(b) for b in cpu_batches)
            print(f"{n} sequence(s) exceed the {self.gpu_max_len} aa GPU limit "
                  f"and will be encoded on the CPU after the GPU phase.")

        return gpu_batches, cpu_batches

    def move_encoder_to_cpu(self):
        """
        Move the encoder to CPU fp32 once and release its VRAM.
        """
        if self.esm_model is None or self.encoder_device.type == "cpu":
            return
        print("Moving the ESM-2 encoder to CPU fp32 for the remaining sequences.")
        self.esm_model = self.esm_model.to(device=torch.device("cpu"), dtype=torch.float32)
        self.encoder_device = torch.device("cpu")
        self.encoder_dtype = torch.float32
        torch.cuda.empty_cache()

    def forward_batch(self, indices):
        """
        Run the ESM-2 forward pass for one batch on whichever device the
        encoder currently lives on, and return the per-residue representations
        trimmed of BOS/EOS and padding.
        """
        self.load_esm_model()
        batch_data = [(self.accs[i], self.seqs[i].upper()) for i in indices]

        batch_labels, batch_strs, batch_tokens = self.batch_converter(batch_data)
        batch_lens = (batch_tokens != self.alphabet.padding_idx).sum(1)
        # Tokens must live on the same device as the model.
        batch_tokens = batch_tokens.to(self.encoder_device)

        with torch.no_grad():
            results = self.esm_model(batch_tokens, repr_layers=[33])
        token_representations = results["representations"][33]

        out = []
        for i, tokens_len in enumerate(batch_lens):
            # Cast back to fp32: the BP3 classifier compares scores against
            # thresholds as fine as 0.097, so the head stays in full precision.
            rep = token_representations[i, 1 : tokens_len - 1].float()
            out.append(rep)

        return out

    def encode_batch(self, indices):
        """
        Backwards-compatible wrapper: encode one batch on the current device.
        """
        return self.forward_batch(indices)

    def get_esm2_represention_on_accs_seqs(self):
        """
        Encode every sequence and write the embeddings to disk.
        Kept for backwards compatibility. The default pipeline no longer calls
        this: BP3EnsemblePredict consumes each batch of embeddings as soon as
        it is produced, which avoids writing ~2 MB per 400 residues to disk and
        reading it straight back.
        """
        self.esm_encoding_dir.mkdir(parents=True, exist_ok=True)
        enc_paths = [None] * len(self.seqs)
        enc_id = 0
        nr_seqs = len(self.seqs)

        gpu_batches, cpu_batches = self.plan_batches()
        def _iter():
            for b in gpu_batches:
                yield b
            if cpu_batches:
                self.move_encoder_to_cpu()
                for b in cpu_batches:
                    yield b

        for indices in _iter():
            reps = self.forward_batch(indices)
            for idx, rep in zip(indices, reps):
                if self.add_seq_len:
                    rep = self.add_seq_len_feature(rep)
                enc_path = self.esm_encoding_dir / f"{self.accs[idx]}_{idx}.pt"
                torch.save(rep.cpu(), enc_path)
                enc_paths[idx] = enc_path
                enc_id += 1
                print(f"ESM-2 encoded sequence {self.accs[idx]} {enc_id}/{nr_seqs}")

        self.esm_encoding_paths = enc_paths
        return enc_paths

    def read_accs_and_sequences_from_fasta(self, infile):
        """
        Input: readfile: Fasta file.
        Outputs: List of tuples. Containing accs and sequences, e.g. [(acc, aTHNtem..)..()].
        """

        if not infile.is_file():
            sys.exit(f"The input file was invalid: {infile}")

        accs = list()
        sequences = list()
        # Accumulate lines in a list: repeated string concatenation is O(n^2)
        # in the length of the sequence.
        seq_parts = list()

        read_acc = False
        with open(infile, "r") as fh:
            readfile = fh.readlines()

        for line in readfile:
            line = line.strip()
            if line.startswith(">"):
                acc = line.split(">")[1]
                if read_acc:
                    accs.append(acc)
                    sequences.append("".join(seq_parts))
                    #reset sequence string
                    seq_parts = list()
                #catch first accesion.
                else:
                    accs.append(acc)
            else:
                seq_parts.append(line)
                read_acc = True

        #get last sequence
        sequences.append("".join(seq_parts))

        if accs == False or sequences == False:
            sys.exit(f"No accessions or sequences found in fasta file. Please check file: {infile}")

        #check if there are characters that are not accepted by the ESM-2 transformer.
        self.check_accepted_AAs(accs, sequences)

        return accs, sequences

    def add_seq_len_feature(self, X):
        #adding sequence length to each positional ESM-2 embedding
        seq_len = X.size()[0]
        seq_len_v = torch.ones(seq_len, device=X.device, dtype=X.dtype)*seq_len
        seq_len_v = seq_len_v.unsqueeze(dim=1)
        new_X = torch.cat((X, seq_len_v), axis=1)

        return new_X

class BP3EnsemblePredict():

    def __init__(self,
                 antigens,
                 device = None,
                 rolling_window_size = 9,
                 top_pred_pct=0.3):
        """
        Inputs and initialization:
            antigens: Antigens class object
            device: pytorch device to use, default is cuda if available else cpu.

        """

        self.bp3_ensemble_run = False
        self.antigens = antigens
        self.rolling_window_size = rolling_window_size
        self.top_pred_pct = top_pred_pct

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        if antigens.add_seq_len:
            self.model_architecture = MyDenseNetWithSeqLen()
            m_path = MODELS_PATH / "BP3C50IDSeqLenFFNN"
            self.model_states = list( m_path.glob("*Fold*") )
            self.classification_thresholds = {'Fold1': 0.21326530612244898,
                                              'Fold2': 0.15510204081632653,
                                              'Fold3': 0.1163265306122449,
                                              'Fold4': 0.09693877551020408,
                                              'Fold5': 0.19387755102040816}
            self.threshold_keys = [model_state.stem for model_state in self.model_states]

        else:
            self.model_architecture = MyDenseNet()
            m_path = MODELS_PATH / "BP3C50IDFFNN"
            self.model_states = list( m_path.glob("*Fold*") )
            self.classification_thresholds = {'Fold1': 0.2326530612244898,
                                              'Fold2': 0.15510204081632653,
                                              'Fold3': 0.1163265306122449,
                                              'Fold4': 0.15510204081632653,
                                              'Fold5': 0.19387755102040816}
            self.threshold_keys = [model_state.stem for model_state in self.model_states]

        self.ensemble_models = None

        #user specified classification thresholds for each fold
#        if classification_thresholds != None:
#            self.classification_thresholds = classification_thresholds

    def load_ensemble_models(self):
        """
        Deserialize the five fold classifiers once.
        The original code did this inside the per-sequence loop, re-reading
        5 x 866 KB of state dicts and re-copying them to the GPU for every
        antigen (~24 ms per sequence, all of it avoidable).
        """
        if self.ensemble_models is not None:
            return self.ensemble_models

        models = []
        for model_state in self.model_states:
            model = type(self.model_architecture)()
            model.load_state_dict(torch.load(model_state, map_location=self.device))
            model = model.to(self.device)
            model.eval()
            models.append(model)

        self.ensemble_models = models
        return models

    def compute_rolling_mean_on_bp3_prob_outputs(self, antigen_avg_ensemble_probs):
        #same=ensures that the rolling mean output will have the same length as the number of residues for antigen.
        antigen_avg_ensemble_probs = np.asarray(antigen_avg_ensemble_probs)
        return np.convolve(antigen_avg_ensemble_probs, np.ones(self.rolling_window_size), 'same') / self.rolling_window_size

    def run_bp3_ensemble(self):
        """
        INPUTS: antigens: Antigens() class object.

        OUTPUTS:
                No outputs. Stores probabilities of ensemble models in Antigens() class object.
                Run bp3_pred_variable_threshold() or bp3_pred_majority_vote() afterwards to make predictions.

        The ESM-2 encoding pass and the ensemble pass are fused here: each batch
        of embeddings is scored and discarded, so the embeddings never reach the
        disk. The resulting probabilities are kept on the CPU, since holding
        5 x L floats per antigen in VRAM for a whole proteome is both needless
        and a cause of out-of-memory failures on small GPUs.
        """
        antigens = self.antigens
        models = self.load_ensemble_models()
        softmax_function = nn.Softmax(dim=1)

        nr_seqs = len(antigens.seqs)
        self.ensemble_probs_buffer = [None] * nr_seqs
        self.scored_count = 0
        self.nr_seqs = nr_seqs
        self.softmax_function = softmax_function

        gpu_batches, cpu_batches = antigens.plan_batches()
        deferred = []

        print("Generating BepiPred-3.0 scores")

        # --- GPU phase ---
        for indices in gpu_batches:
            try:
                reps = antigens.forward_batch(indices)
                self.score_reps(indices, reps, models)
                del reps
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"CUDA OOM on a batch of {len(indices)} sequences. Retrying one at a time.")
                for idx in indices:
                    try:
                        reps = antigens.forward_batch([idx])
                        self.score_reps([idx], reps, models)
                        del reps
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        # Do not move the encoder now: defer to the CPU phase.
                        print(f"CUDA OOM on {antigens.accs[idx]} "
                              f"({len(antigens.seqs[idx])} aa). Deferring it to the CPU phase.")
                        deferred.append(idx)

        # --- CPU phase: the encoder moves to the CPU at most once ---
        remaining = list(cpu_batches)
        if deferred:
            remaining += [[idx] for idx in deferred]

        if remaining:
            antigens.move_encoder_to_cpu()
            for indices in remaining:
                reps = antigens.forward_batch(indices)
                self.score_reps(indices, reps, models)
                del reps

        self.bp3_ensemble_run = True
        self.antigens.ensemble_probs = self.ensemble_probs_buffer

    def score_reps(self, indices, reps, models):
        """
        Run the five fold classifiers over one batch of ESM-2 embeddings and
        store the probabilities on the CPU.
        """
        antigens = self.antigens
        for idx, rep in zip(indices, reps):
            if antigens.add_seq_len:
                rep = antigens.add_seq_len_feature(rep)

            esm_encoding = torch.unsqueeze(rep, 0).to(self.device)

            ensemble_prob = list()
            with torch.no_grad():
                for model in models:
                    model_output = model(esm_encoding)
                    model_probs = self.softmax_function(model_output)[:, 1]
                    ensemble_prob.append(model_probs.detach().cpu())

            self.ensemble_probs_buffer[idx] = ensemble_prob
            self.scored_count += 1
            print(f"BepiPred-3.0 scored sequence {antigens.accs[idx]} "
                  f"{self.scored_count}/{self.nr_seqs}")


    def create_toppct_files(self, outfile_path):
        try:
            outfile_path.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            print("Directory B-cell epitope predictions already there. Saving results there.")

        if not self.bp3_ensemble_run:
            sys.exit("BP3 ensemble has not been run, so predictions cannot be made.\
                Use method run_bp3_ensemble(antigens).")
        else:
            antigens = self.antigens
            data = list( zip(self.antigens.accs, self.antigens.seqs, self.antigens.ensemble_probs) )
            epi_toppct_outfile_content = list()
            linepi_toppct_outfile_content = list()

            for acc, seq, ensemble_prob in data:
                num_residues  = len(seq)
                avg_prob = torch.mean(torch.stack(ensemble_prob, axis=1), axis=1).cpu().numpy()
                avg_prob_rolling_mean = self.compute_rolling_mean_on_bp3_prob_outputs(avg_prob)
                ensemble_pred_len = len(avg_prob)

                if ensemble_pred_len < num_residues:
                    print(f"Sequence longer than what the ESM-2 trasnformer can encode entirely, {acc}. Outputting predictions up till {ensemble_pred_len} position.")

                #get top % predictions
                nr_top_cands = round(num_residues*self.top_pred_pct)

                # argpartition + set membership: the original built a Python
                # list and tested "i in top_preds", which is O(L^2).
                for scores, sink in ((avg_prob, epi_toppct_outfile_content),
                                     (avg_prob_rolling_mean, linepi_toppct_outfile_content)):
                    k = min(nr_top_cands, ensemble_pred_len)
                    if k <= 0:
                        top_preds = set()
                    else:
                        top_preds = set(np.argsort(-scores, kind="stable")[:k].tolist())
                    epitope_preds = "".join([seq[i].upper() if i in top_preds else seq[i].lower() for i in range(ensemble_pred_len)])
                    sink.append(f">{acc}\n{epitope_preds}\n")

            #write top candidates file
            outfile_content = "".join(epi_toppct_outfile_content)[:-1]
            with open(outfile_path  / f"Bcell_epitope_top_{round(self.top_pred_pct*100)}pct_preds.fasta", "w") as outfile: outfile.write(outfile_content)
            outfile_content = "".join(linepi_toppct_outfile_content)[:-1]
            with open(outfile_path  / f"Bcell_linepitope_top_{round(self.top_pred_pct*100)}pct_preds.fasta", "w") as outfile: outfile.write(outfile_content)

    def create_csvfile(self, outfile_path):
        try:
            outfile_path.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            print("Directory B-cell epitope predictions already there. Saving results there.")

        if not self.bp3_ensemble_run:
            sys.exit("BP3 ensemble has not been run, so predictions cannot be made.\
                Use method run_bp3_ensemble(antigens).")
        else:
            antigens = self.antigens
            data = list( zip(self.antigens.accs, self.antigens.seqs, self.antigens.ensemble_probs) )
            # Stream to the file instead of building the whole CSV in memory:
            # a proteome produces hundreds of MB of text.
            with open(outfile_path  / "raw_output.csv", "w") as outfile:
                outfile.write("Accession,Residue,BepiPred-3.0 score,BepiPred-3.0 linear epitope score")

                for acc, seq, ensemble_prob in data:
                    num_residues  = len(seq)
                    # One device-to-host transfer per antigen. Indexing a CUDA
                    # tensor element by element inside the f-string below costs
                    # a full synchronization per residue (~15x slower).
                    avg_prob = torch.mean(torch.stack(ensemble_prob, axis=1), axis=1).cpu().numpy()
                    avg_prob_rolling_mean = self.compute_rolling_mean_on_bp3_prob_outputs(avg_prob)
                    ensemble_pred_len = len(avg_prob)

                    if ensemble_pred_len < num_residues:
                        print(f"Sequence longer than what the ESM-2 trasnformer can encode entirely, {acc}. Outputting predictions up till {ensemble_pred_len} position.")

                    csv_format = [f"{acc},{seq[i].upper()},{avg_prob[i]}, {avg_prob_rolling_mean[i]}" for i in range(ensemble_pred_len)]
                    outfile.write("\n" + "\n".join(csv_format))


    def bp3_pred_variable_threshold(self, outfile_path, var_threshold = 0.1512):

        try:
            outfile_path.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            print("Directory B-cell epitope predictions already there. Saving results there.")
        else:
            print("Directory B-cell epitope predictions not found. Made new one. ")

        if not self.bp3_ensemble_run:
            sys.exit("BP3 ensemble has not been run, so predictions cannot be made.\
 Use method run_bp3_ensemble(antigens).")
        else:
            data = list( zip(self.antigens.accs, self.antigens.seqs, self.antigens.ensemble_probs) )
            ensemble_preds = list()
            outfile_content = list()

            #go through each antigen
            for acc, seq, ensemble_prob in data:
                num_residues = len(seq)
                avg_prob = torch.mean(torch.stack(ensemble_prob, axis=1), axis=1).cpu().numpy()
                ensemble_pred = (avg_prob >= var_threshold).astype(int).tolist()

                ensemble_pred_len = len(ensemble_pred)
                if ensemble_pred_len < num_residues:
                    print(f"Sequence longer than what the ESM-2 trasnformer can encode entirely, {acc}. Outputting predictions up till {ensemble_pred_len} position.")

                epitope_preds = "".join([seq[i].upper() if ensemble_pred[i] == 1 else seq[i].lower() for i in range( ensemble_pred_len )])
                outfile_content.append(f">{acc}\n{epitope_preds}\n")
                ensemble_preds.append(ensemble_pred)

            self.antigens.ensemble_preds = ensemble_preds
            outfile_content = "".join(outfile_content)[:-1]
            #saving output to fasta formatted output file
            with open(outfile_path  / "Bcell_epitope_preds.fasta", "w") as outfile:
                outfile.write(outfile_content)

    def bp3_pred_majority_vote(self, outfile_path):
        """

        """
        try:
            outfile_path.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            print("Directory B-cell epitope predictions already there. Saving results there.")
        else:
            print("Directory B-cell epitope predictions not found. Made new one. ")

        if not self.bp3_ensemble_run:
            sys.exit("BP3 ensemble has not been run, so predictions cannot be made.\
 Use method run_bp3_ensemble(antigens).")
        else:
            data = list( zip(self.antigens.accs, self.antigens.seqs, self.antigens.ensemble_probs) )
            ensemble_preds = list()
            outfile_content = list()

            #go through each antigen
            for acc, seq, ensemble_prob in data:
                all_model_preds = list()
                num_residues = len(seq)

                #collect all predictions of all models in ensemble
                for i in range( len(ensemble_prob) ):
                    model_probs = ensemble_prob[i].cpu().numpy()
                    classification_threshold = self.classification_thresholds[ self.threshold_keys[i] ]
                    model_preds = (model_probs >= classification_threshold).astype(int)
                    all_model_preds.append(model_preds)

                #ensemble majority vote
                ensemble_pred = np.asarray(all_model_preds)
                ensemble_pred_len = np.shape(ensemble_pred)[1]

                if ensemble_pred_len < num_residues:
                    print(f"Sequence longer than what the ESM-2 trasnformer can encode entirely, {acc}. Outputting predictions up till {ensemble_pred_len} position.")

                ensemble_pred = [np.argmax( np.bincount(ensemble_pred[:, i]) ) for i in range(ensemble_pred_len)]
                epitope_preds = "".join([seq[i].upper() if ensemble_pred[i] == 1 else seq[i].lower() for i in range( len(ensemble_pred) )])
                outfile_content.append(f">{acc}\n{epitope_preds}\n")
                ensemble_preds.append(ensemble_pred)

            self.antigens.ensemble_preds = ensemble_preds
            outfile_content = "".join(outfile_content)[:-1]
            #saving output to fasta formatted output file
            with open(outfile_path / "Bcell_epitope_preds.fasta", "w") as outfile:
                outfile.write(outfile_content)


    def add_line_breaks(self, seq, every_x_line = 128):
        seq_len = len(seq)
        line_breaks = seq_len / every_x_line

        if line_breaks < 1:
            parsed_seq = seq
        else:
            num_line_breaks = int(math.floor(line_breaks))
            line_break_at_chars = [every_x_line*i for i in range(1, num_line_breaks + 1)]

            for i in range(len(line_break_at_chars)):
                #+4 because <br> is 4 chars
                seq = seq[:line_break_at_chars[i]+i*4]+"<br>"+seq[line_break_at_chars[i]+i*4:]

            parsed_seq = seq

        return parsed_seq

    def filter_thresholds(self, residues, thresholds, ensemble_pred_len, avg_prob):
        """
        function for filtering out thresholds, which dont change the prediction.
        This is an optimization, so that a lot fewer frames are used per plotly plot.
        """
        nr_thresholds = len(thresholds)
        prev_pred = "".join([residues[i].upper() if avg_prob[i] >= thresholds[0] else residues[i].lower() for i in range(ensemble_pred_len)])
        filtered_thresholds = list()
        filtered_thresholds.append(thresholds[0])
        for i in range(1, nr_thresholds):
            t = thresholds[i]
            current_pred = "".join([residues[i].upper() if avg_prob[i] >= t else residues[i].lower() for i in range(ensemble_pred_len)])
            if current_pred != prev_pred:
                filtered_thresholds.append(t)
                prev_pred = current_pred
            else:
                pass

        filtered_thresholds = np.asarray(filtered_thresholds)

        return filtered_thresholds

    def insert_into_html(self, pattern, html_file_content, what_to_insert):
        """
        For inserting java code into html file
        """

        search_from = 0
        idx_to_insert_at = 0
        while idx_to_insert_at != -1:

            idx_to_insert_at = html_file_content.find(pattern, search_from + 1)
            if idx_to_insert_at != -1:
                html_file_content = html_file_content[:idx_to_insert_at] + what_to_insert + html_file_content[idx_to_insert_at:]
                search_from = idx_to_insert_at+len(what_to_insert)

        return html_file_content


    def bp3_generate_plots(self, outfile_path, var_threshold=0.1512, num_interactive_figs=50, use_rolling_mean=False):
        try:
            outfile_path.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            print("Directory for saving plots already there. Saving results there.")
        else:
            print("Directory for saving plots not found. Made new one. ")

        if not self.bp3_ensemble_run:
            sys.exit("BP3 ensemble has not been run, so predictions cannot be made.\
 Use method run_bp3_ensemble(antigens).")
        else:
            #thresholds to initially test
            nr_thresholds = 400
            #line split on text box
            every_x_line = 128
            thresholds = np.round(np.linspace(0, 1, nr_thresholds), decimals=5)
            y_init = [var_threshold, var_threshold]
            interactive_figure_list = list()
            data = list( zip(self.antigens.accs, self.antigens.seqs, self.antigens.ensemble_probs) )

            print("Creating figures")
            for acc, seq, ensemble_prob in data:

                epitope_preds_at_diff_thresh = list()
                seq_len  = len(seq)
                avg_prob = torch.mean(torch.stack(ensemble_prob, axis=1), axis=1).cpu().numpy()

                if use_rolling_mean and seq_len >= self.rolling_window_size:
                    avg_prob = self.compute_rolling_mean_on_bp3_prob_outputs(avg_prob)
                    plot_title = f"BepiPred-3.0 linear epitope scores on {self.add_line_breaks(acc)}"

                else:
                    plot_title = f"BepiPred-3.0 epitope scores on {self.add_line_breaks(acc)}"

                    if use_rolling_mean:
                        plot_title += ".<br>Sequence was too short for linear epitope scoring."


                #compute rolling mean here
                ensemble_pred_len = len(avg_prob)

                if ensemble_pred_len < seq_len:
                    plot_title += f".<br>Sequence too long. Predictions are truncated to the first {ensemble_pred_len} residues."

                res_counts = [i for i in range(1, ensemble_pred_len + 1)]
                residues =  [seq[i] for i in range(ensemble_pred_len)]
                acc_col = [acc for i in range(ensemble_pred_len)]

                #quick solution for for setting some figure update height according sequence length (number of line breaks in text box)
                line_breaks = ensemble_pred_len  / every_x_line
                line_breaks_in_acc = len(acc) / every_x_line
                num_line_breaks = int(math.floor(line_breaks)) + int(math.floor(line_breaks_in_acc))
                if num_line_breaks <= 1:
                    figure_height_update = 200
                    y_coord = -0.37
                else:
                    figure_height_update = 200 + num_line_breaks*8
                    y_coord = -0.37 - 0.05*num_line_breaks

                d = {"BP3EpiProbScore": avg_prob, "Residue": residues, "SeqPos": res_counts, "Accession": acc_col}
                df = pd.DataFrame(data=d)
                df.round({"BP3EpiProbScore":5})

                # filter only useful thresholds (where prediction changes)
                filtered_thresholds = self.filter_thresholds(residues, thresholds, ensemble_pred_len, avg_prob)

                #insert default/user specified threshold
                indices_above = np.argwhere(filtered_thresholds >= var_threshold)

                if indices_above.size > 0:
                    first_indice_above = indices_above[0][0]
                    filtered_thresholds = np.insert(filtered_thresholds, first_indice_above, var_threshold)

                else:
                    first_indice_above = -1
                    np.append(filtered_thresholds, var_threshold)

                for t in filtered_thresholds:
                    epitope_preds_at_diff_thresh.append(f"{self.add_line_breaks(acc)} (A/a=Epitope/Non-epitope), Threshold: {t}<br>"+self.add_line_breaks("".join([residues[i].upper() if avg_prob[i] >= t else residues[i].lower() for i in range(ensemble_pred_len )])))


                #create initial figure
                x_data = [1, ensemble_pred_len]
                fig = go.Figure()
                bar_fig = px.bar(df, x="SeqPos", y="BP3EpiProbScore", hover_data=["Residue", "Accession"], title= plot_title, color="BP3EpiProbScore", labels={'BP3EpiProbScore':'BepiPred-3.0 epitope score', "SeqPos": "Sequence position"}, height=700)
                stored_coloraxis_info = bar_fig.layout.coloraxis
                fig.add_trace(bar_fig.data[0])
                fig.add_trace(go.Scatter(x=x_data, y=y_init, mode="lines", line_color="#2C596A", line={"dash":"dash"}, showlegend=False))
                fig.add_annotation(text=f"<b>{epitope_preds_at_diff_thresh[first_indice_above]}</b>", align='left', showarrow=False, xref='paper', yref='paper', x=0.0, y=y_coord, bgcolor="#F9C68F", font_family='Courier New, monospace', bordercolor = "#2C596A")
                fig.update_layout(margin=dict(b=figure_height_update), title=plot_title, xaxis_title="Sequence position", yaxis_title="BepiPred-3.0 epitope score", coloraxis = stored_coloraxis_info, height=700)

                #only create x number of interactive figures due file size constraints.
                thresholds_to_plot = [[t,t] for t in filtered_thresholds]
                #thresholds_to_plot = thresholds_to_plot[:first_indice_above] + [[var_threshold, var_threshold]] + thresholds_to_plot[first_indice_above:]
                if len(interactive_figure_list) < num_interactive_figs:
                    #get frames for threshold animated figure
                    frames = []
                    for i in range(len(filtered_thresholds)):
                        layout_i = go.Layout(annotations=[go.layout.Annotation(text=f"<b>{epitope_preds_at_diff_thresh[i]}</b>", align='left', showarrow=False, xref='paper', yref='paper', x=0.0, y=y_coord, bgcolor="#F9C68F", font_family='Courier New, monospace', bordercolor = "#2C596A")])
                        frames.append(go.Frame(name=str(i), data=[go.Scatter(x=x_data, y=thresholds_to_plot[i], mode="lines", line_color="#2C596A", line={"dash":"dash"}, showlegend=False), bar_fig.update_traces().data[0],], layout=layout_i))

                    #update figure with all the frames
                    figa = go.Figure(data=fig.data, frames=frames, layout=fig.layout)
                    #create threshold sliders
                    figa.update_layout(height=700, title=plot_title, xaxis_title="Sequence position", yaxis_title="BepiPred-3.0 epitope score", coloraxis = stored_coloraxis_info)
                    figa.update_layout(
                        sliders=[
                            {
                                "active": 0,
                                "currentvalue": {"xanchor":"left", "prefix": "<b>Threshold: </b>", "font": {"color":"#2C596A"}},
                                "len": 0.9,
                                "tickcolor": "#2C596A",
                                "font": {"color": "#2C596A"},
                                "steps": [
                                    {
                                        "args": [
                                            [figa.frames[j].name],
                                            {
                                                "frame": {"duration": 0, "redraw": True},
                                                "mode": "immediate",
                                                "fromcurrent": True,
                                                "font": {"color":"white"}
                                            },
                                        ],
                                        "label": filtered_thresholds[j],
                                        "method": "animate",
                                    }
                                    for j in range(len(figa.frames))
                                ],
                            }
                        ],
                    )
                    interactive_figure_list.append(figa)

            #write interactive plots
            with open(outfile_path / "output_interactive_figures.html", 'w') as f:
                for figure in interactive_figure_list:
                    f.write(figure.to_html(full_html=False, include_plotlyjs='cdn', auto_play=False))

            ## Manually insert some custom java code ##

            #download B-cell epitope predictions button button
            #insert line before Plotly.newPlot
            button_pattern = b"""Plotly.newPlot"""
            plotly_java_download_button = b"""var config = {
              modeBarButtonsToAdd: [
                {
                  name: 'Download epitope predictions',
                  icon: Plotly.Icons.disk,
                  direction: 'up',
                  click: function(gd){let str = new String(gd.layout.annotations[0].text.toString()); let filename = new String(gd.layout.title.text.toString()).replaceAll(" ", "_"); let seq = ">" + str.replaceAll("<b>", "").replaceAll("</b>", "").replaceAll("<br>", "\\n"); let blob = new Blob([seq], {type: "text/plain"}); let link = document.createElement("a"); let url = URL.createObjectURL(blob); link.setAttribute("href", url); link.setAttribute("download", filename + ".fasta"); link.style.visibility = 'hidden'; document.body.appendChild(link); link.click(); document.body.removeChild(link);
                }}],}\n"""

            #set download button in config
            #insert before {"responsive": true}
            config_pattern = b"""{"responsive": true}"""
            plotly_config = b"""config, """

            ## edit interactive html ##

            with open(outfile_path / "output_interactive_figures.html", "rb") as infile:
                html_file_content = infile.read()

            #insert java code
            new_html_content = self.insert_into_html(button_pattern, html_file_content, plotly_java_download_button)
            new_html_content = self.insert_into_html(config_pattern, new_html_content, plotly_config)
            new_html_content = new_html_content.decode("utf-8")
            with open(outfile_path / "output_interactive_figures.html", "w") as outfile:
                outfile.write(new_html_content)
