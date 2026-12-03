@echo off
cd C:\Users\viswa\Work\GENIE\genie-forensics
python -m src.genie.cli train --manifest data/v0.3/manifest.csv --config configs/v0.3_spatial.json --output runs/test_t1 --device cpu > logs/step4_t1_bat.txt 2>&1
echo DONE > logs/step4_t1_bat_done.txt