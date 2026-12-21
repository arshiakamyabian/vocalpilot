# VocalPilot on TRUBA: step by step

Everything here comes from TRUBA's own documentation (links at the end, read 2026-12-21). Check the queue page
again before the first job: queues and rules can change.

## What we will use

| | |
|---|---|
| Cluster | **ARF** (login machines `arf-ui1`–`arf-ui5`, `172.16.6.11`–`.15`) |
| GPU queue | **akya-cuda**: 4× NVIDIA V100 16 GB per node, max 3 days per job, ask **10 CPU cores per GPU** |
| Spare GPU queue | barbun-cuda: 2× P100 16 GB per node, 20 cores per GPU |
| Short tests | `debug` queue, max 4 hours (also for building the container) |
| Not for us | palamut-cuda (A100) and kolyoz-cuda (H100/H200) are only for research-centre and ULAKBİM-contracted projects |
| Storage | `/arf/home/$USER` (keep) and `/arf/scratch/$USER` (fast, **deleted after 30 days**); 2 TB and 500 000 files per user; **no backups** |
| Python | **No conda/pip installs on /arf** (TRUBA rule). We use one Apptainer container file instead |

## The plan in one picture

```
Mac (write + test code)  --sync_to_truba.sh-->  arf-ui (submit jobs)  --sbatch-->  akya-cuda node (train on a V100)
        ^                                                                                  |
        +------------------------------- fetch_results.sh <-------- runs/ (logs, metrics, checkpoints)
```

TRUBA rule: the cluster is not for developing code. Write and test on the Mac (with the 7-second sample data),
send finished code to TRUBA, and only run jobs there.

## Steps

1. **Account.** Dr. Parlak creates the project in the TRUBA portal and adds you. In your application, name the
   software you will run: *Python, PyTorch (deep learning, GPU), audio processing*. TRUBA expects you to run only
   what you declared; for anything new, email trubadestek@tubitak.gov.tr first.
2. **VPN.** Install OpenVPN with the TRUBA profile (docs: *OpenVPN Bağlantısı*). The login machines are only
   reachable while the VPN is on.
3. **Log in.** `ssh YOUR_USER@172.16.6.11`
4. **Settings.** On the Mac, put your user name into the first line of `scripts/truba/config.sh`.
5. **Send the code** (on the Mac, VPN on): `bash scripts/truba/sync_to_truba.sh`
6. **Internet check on a compute node.** Open a short interactive job and test whether it can reach Zenodo:
   ```
   srun -p debug -C barbun -N 1 -n 1 -c 20 -A YOUR_USER -J test --time=0:30:00 --pty /usr/bin/bash -i
   curl -sI https://zenodo.org | head -1        # "HTTP/2 200" = the data job can download by itself
   ```
7. **Build the container** in that same interactive session (TRUBA rule: never on arf-ui):
   `bash ~/vocalpilot/scripts/truba/build_container.sh`. It ends with `container OK`.
8. **Data job:** `sbatch -A YOUR_USER ~/vocalpilot/scripts/truba/data.sbatch`. It downloads MUSDB18-HQ (22.7 GB)
   to scratch, builds the dataset and saves it as **one .tar in home** (scratch is wiped after 30 days).
   If step 6 showed no internet: run the download line from `data.sbatch` on arf-ui, then submit the job.
9. **First GPU job:** `sbatch -A YOUR_USER ~/vocalpilot/scripts/truba/gpu_check.sbatch`. Its log must show a V100
   and `sm_70` in the "compiled for" list. This is also a good screenshot for the progress report.
10. **Training** (after you have written `vocalpilot/training/train.py`):
    `sbatch --array=0-2 -A YOUR_USER ~/vocalpilot/scripts/truba/train.sbatch configs/e2_frozen.json`
    = the same experiment with 3 seeds. Watch it with `squeue -u YOUR_USER`, cancel with `scancel JOBID`.
11. **Results home** (on the Mac): `bash scripts/truba/fetch_results.sh`

## How much we need (for the request to Dr. Parlak / TRUBA)

* About 30–40 training runs (experiments E1–E9 × 3 seeds), each about 4–10 hours on one V100:
  **about 150–300 GPU-hours** in total, spread over the spring semester.
* Storage: about 25 GB download + about 10 GB built dataset + checkpoints: **under 100 GB**.
* No multi-node jobs: one GPU per run. The 16 GB of a V100 is enough for a CLAP-size encoder with small batches.

## Must not forget

* **Thank TRUBA in the thesis** (required for every thesis that uses TRUBA results). TRUBA gives the exact
  sentence on its *Kullanım Kuralları* page.
* Copy anything important home: there are no backups, and scratch is wiped after 30 days.
* Projects are reviewed every year.

## Sources

* Queues: https://docs.truba.gov.tr/1-kaynaklar/arf/arf_kuyruk_bilgisi.html
* A100/H100 access rule: https://docs.truba.gov.tr/1-kaynaklar/arf_acc/arf_acc_kuyruk_bilgisi.html
* GPU jobs (`--gres`, cores per GPU): https://docs.truba.gov.tr/2-temel_bilgiler/gpu.html
* Login machines + VPN: https://docs.truba.gov.tr/1-kaynaklar/arf/arf_baglanti.html
* Storage + quotas: https://docs.truba.gov.tr/1-kaynaklar/arf/arf_depolama_kaynaklari.html
* Python + containers: https://docs.truba.gov.tr/2-temel_bilgiler/uygulamalar/Python/python.html
* Interactive jobs: https://docs.truba.gov.tr/2-temel_bilgiler/interaktif-is-calistirma.html
* Usage rules: https://docs.truba.gov.tr/0-truba/kullanim_kurallari.html
