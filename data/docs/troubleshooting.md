# Lab troubleshooting guide (simulated)

## CUDA out of memory (OOM)
Symptom: `torch.OutOfMemoryError: CUDA out of memory`.
Fix: halve `batch_size` and relaunch from scratch. Do not request more GPUs to fix OOM; per-GPU memory is the limit.

## NaN / exploding loss
Symptom: `loss=nan`, `grad norm = inf`, `FloatingPointError: loss became NaN`.
Fix: lower `lr` by at least 10x (the lab default is 3e-4) and relaunch from scratch.

## Missing dataset file
Symptom: `FileNotFoundError ... Unable to open file`.
Fix: set `dataset_path` to an existing file. All offline datasets live in `/data/d4rl/` and end in `.hdf5`.
Use the `list_datasets` tool to see the exact available paths.

## Preemption
Symptom: `CANCELLED ... DUE TO PREEMPTION` (partition `gpu-preempt`).
Fix: nothing is wrong with the code. Relaunch with `resume_from` set to the latest `Saved checkpoint:` path in the log.

## Wall-clock time limit
Symptom: `CANCELLED ... DUE TO TIME LIMIT`.
Fix: relaunch with `resume_from` set to the latest checkpoint and raise `time_limit_hours` (maximum 8 on partition `gpu`).

## GPU quota / QOS rejection
Symptom: `QOSMaxGRESPerUser` or `Job violates accounting/QOS policy`.
Fix: set `num_gpus` to at most 4 (the per-user limit) and resubmit.

## Import / dependency errors
Symptom: `ImportError`, `ModuleNotFoundError`, version mismatch.
Fix: the software environment must be repaired by the user (e.g. `pip install ...`). Relaunching the same job
will fail again, so do NOT relaunch. Report the diagnosis and the suggested install command, and ask the user.

## Runs that completed or are still running
A `completed` run needs no fix. A `running` run should be left alone; do not cancel or relaunch it unless the user
explicitly asks.
