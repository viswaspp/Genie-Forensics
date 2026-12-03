import subprocess, sys, os, time

os.chdir("C:/Users/viswa/Work/GENIE/genie-forensics")

configs = [
    ("T1", "configs/v0.3_spatial.json", "runs/v03_t1_spatial"),
    ("T2", "configs/v0.3_fusion.json", "runs/v03_t2_fusion"),
    ("T3", "configs/v0.3_holdout_diffusion.json", "runs/v03_t3_holdout_diffusion"),
    ("T4", "configs/v0.3_holdout_gan.json", "runs/v03_t4_holdout_gan"),
]

for name, config, output in configs:
    print(f"Starting {name}...")
    # Clean output dir
    import shutil
    if os.path.exists(output):
        shutil.rmtree(output)
    
    # Run training
    cmd = [sys.executable, "-m", "src.genie.cli", "train",
           "--manifest", "data/v0.3/manifest.csv",
           "--config", config,
           "--output", output,
           "--device", "cpu"]
    
    with open(f"logs/step4_{name.lower()}.txt", "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        proc.wait()
    
    print(f"{name} completed with exit code {proc.returncode}")
    
    # Check results
    if os.path.exists(os.path.join(output, "history.jsonl")):
        with open(os.path.join(output, "history.jsonl")) as f:
            lines = f.readlines()
        print(f"  {len(lines)} epochs completed")
    else:
        print(f"  No history.jsonl found - training failed")