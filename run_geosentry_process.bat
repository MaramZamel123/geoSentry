@echo off
cd /d D:\geoSentry-japan
git pull origin main
python -m scripts.run_automation_pipeline --roi all --mode process
git add data/processed/*/building_timeseries_*.csv data/processed/*/building_timeseries_*.parquet
git add data/processed/*/building_features_*.csv data/processed/*/building_features_*.parquet
git diff --staged --quiet || git commit -m "chore: auto-update GeoSentry outputs"
git push origin main