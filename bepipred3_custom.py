### IMPORTS AND STATIC PATHS ###
import sys
import time
from pathlib import Path
import argparse
from bp3 import bepipred3

WORK_DIR = Path( Path(__file__).parent.resolve() )

### COMMAND LINE ARGUMENTS ###
parser = argparse.ArgumentParser("Make B-cell epitope predictions from fasta file.")
parser.add_argument("-i", required=True, action="store", dest="fasta_file", type=Path, help="Fasta file contianing antigens")
parser.add_argument("-o", required=True, action="store", dest="out_dir", type=Path, help="Output directory to store B-cell epitope predictions.")
parser.add_argument("-add_seq_len", action="store_true", dest="add_seq_len", help="Add sequence lengths to esm-encodings. Default is false. This option is set to true for the web server.")
parser.add_argument("-esm_dir", action="store", default= WORK_DIR / "esm_encodings", dest="esm_dir", type=Path, help="Directory to save esm encodings to. Default is current working directory.")
parser.add_argument("-top", action="store", default=0.2, type=float, dest="top_cands", help="Top percentage of epitope residues Default is top 20 pct.")
parser.add_argument("-rolling_window_size", default=9, type=int, dest="rolling_window_size", help="Window size to use for rolling average on B-cell epitope probability scores. Default is 9.")
parser.add_argument("-batch_size", "--batch_size", default=10, type=int, dest="batch_size", help="Number of protein sequences per ESM-2 batch. Superseded by -token_budget; kept for backwards compatibility."
)
parser.add_argument("-token_budget", "--token_budget", default=None, type=int, dest="token_budget", help="Maximum number of residues per ESM-2 batch. Batches are built by token count after sorting by length, which removes padding waste and bounds peak memory. Default: derived from available VRAM.")
parser.add_argument("-precision", "--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"], dest="precision", help="Numerical precision for the ESM-2 encoder (GPU only). The BepiPred classifier always runs in fp32. Default: auto (bf16 when supported, else fp16).")
parser.add_argument("-cpu", "--cpu", action="store_true", dest="force_cpu", help="Force CPU execution even when a GPU is visible.")
parser.add_argument("-keep_encodings", "--keep_encodings", action="store_true", dest="keep_encodings", help="Also write the ESM-2 embeddings to -esm_dir. Off by default: they are consumed immediately and cost ~2 MB per 400 residues.")

args = parser.parse_args()
fasta_file = args.fasta_file
out_dir = args.out_dir
add_seq_len = args.add_seq_len
esm_dir = args.esm_dir
top_cands = args.top_cands
rolling_window_size = args.rolling_window_size
batch_size = args.batch_size

import torch
device = torch.device("cpu") if args.force_cpu else None

start = time.time()

#on webservices, we have the esm2 model stored locally. To work you need both esm2_t33_650M_UR50D.pt and the esm2_t33_650M_UR50D-contact-regression.pt stored in same directory
MyAntigens = bepipred3.Antigens(fasta_file, esm_dir, add_seq_len=add_seq_len,
                                run_esm_model_local=str(WORK_DIR / "models" / "esm2_t33_650M_UR50D.pt"),
                                batch_size=batch_size,
                                token_budget=args.token_budget,
                                precision=args.precision,
                                keep_encodings=args.keep_encodings,
                                device=device)

#MyAntigens = bepipred3.Antigens(fasta_file, esm_dir, add_seq_len=add_seq_len)
MyBP3EnsemblePredict = bepipred3.BP3EnsemblePredict(MyAntigens, device=MyAntigens.device, rolling_window_size=rolling_window_size, top_pred_pct = top_cands)
MyBP3EnsemblePredict.run_bp3_ensemble()
MyBP3EnsemblePredict.create_csvfile(out_dir)

print(f"[TIMING] total wall time: {time.time() - start:.1f}s")
