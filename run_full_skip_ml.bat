@echo off
python run_eswa_final.py --mode full --repeats 5 --train_sizes 3 5 10 20 50 100 --horizons 1 2 3 5 10 --skip_ml
pause
