# EDABench

## OpenROAD (TCL)

LibreLane detects and imports all Python modules found that have the prefix `librelane_plugin_`.

```
nix-shell ~/librelane/shell.nix
python -m librelane designs/pm32/config.json
```

The script is available at [librelane_plugin_ml/scripts](https://github.com/wuhanstudio/EDABench/tree/main/librelane_plugin_ml/scripts)

## Streamlit GUI

```
sudo apt install libcairo-dev
```

Install Docker:

```
curl -fsSL https://get.docker.com | sh
```

Install `uv`

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Create a Python virtual environment:

```
uv sync
```

Run app:

```
uv run streamlit run app.py
```

## Model Training

Install `pyenv` to train the model using `MLFlow`:

```
sudo apt install  libsqlite3-dev
curl -fsSL https://pyenv.run | bash
```

`rq` is used to schedule training tasks:

```
docker run -d -p 6379:6379 redis
uv run rq worker --with-scheduler
```

Starting up `MLFlow` to monitor the training progess:

```
uv run mlflow server -p 3333 --host 0.0.0.0 --backend-store-uri sqlite:///mlflow.db
```

```
export MLFLOW_TRACKING_URI=http://localhost:3333
uv run mlflow run --experiment-name congestion-baseline --run-name default-run .
```


## Librelane Dataset

```
uv run python congestion/dataloader.py 
```
