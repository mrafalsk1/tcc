# Guia de Replicação dos Experimentos

Este guia fornece instruções passo a passo para replicar todos os experimentos e gráficos do TCC.

## 🚀 Pré-requisitos

### Software

- Python 3.8+
- CUDA Toolkit 11.0+ (para GPU)
- Git

## 📦 Instalação

### 1. Clonar o Repositório

```bash
git clone git@github.com:mrafalsk1/tcc.git
cd tcc
```

### 2. Criar Ambiente Virtual

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows
```

### 3. Instalar Dependências

```bash
pip install -r requirements.txt
```

## 🔬 Replicação dos Experimentos

### Experimento 1: Dados Sintéticos (VAE e GANomaly)

#### 1.1. Gerar Dados Sintéticos

```bash
cd data/scripts
python generate_synthetic_data.py \
  --output-dir ../raw/ \
  --n-samples 15000 \
  --n-features 30 \
  --anomaly-ratio 0.08 \
  --pattern mixed \
  --visualize
```

**Saída esperada:**

- `data/raw/synthetic_data.csv`
- `data/raw/synthetic_data_info.json`
- Gráficos de visualização dos dados

#### 1.2. Preprocessar Dados

```bash
python preprocess.py \
  --data-path ../raw/synthetic_data.csv \
  --output-dir ../processed/ \
  --config ../../config.yaml
```

**Saída esperada:**

- `data/processed/train.pt`
- `data/processed/val.pt`
- `data/processed/test.pt`
- `data/processed/scaler.pkl`

#### 1.3. Treinar VAE

```bash
cd ../../experiments
python train_baseline.py \
  --model vae \
  --epochs 50 \
  --gpu \
  --data-dir ../data/processed/ \
  --output-dir ../results/v2/vae
```

**Saída esperada:**

- `results/v2/vae/baseline/best_model.pt`
- `results/v2/vae/baseline/training_history.json`
- Gráficos de treinamento

#### 1.4. Treinar GANomaly

```bash
python train_baseline.py \
  --model ganomaly \
  --epochs 50 \
  --gpu \
  --data-dir ../data/processed/ \
  --output-dir ../results/v2/ganomaly
```

**Saída esperada:**

- `results/v2/ganomaly/baseline/best_model.pt`
- `results/v2/ganomaly/baseline/training_history.json`

#### 1.5. Avaliar Modelos (Point-Level)

```bash
# VAE
python evaluate_pointwise.py \
  --model vae \
  --checkpoint ../results/v2/vae/baseline/best_model.pt \
  --data-dir ../data/processed/ \
  --output-dir ../results/v2/vae/baseline

# GANomaly
python evaluate_pointwise.py \
  --model ganomaly \
  --checkpoint ../results/v2/ganomaly/baseline/best_model.pt \
  --data-dir ../data/processed/ \
  --output-dir ../results/v2/ganomaly/baseline
```

**Saída esperada:**

- `results/v2/[model]/baseline/pointwise_evaluation/pointwise_metrics.json`
- Curvas ROC e PR
- Matriz de confusão

### Experimento 2: NASA MSL Dataset

#### 2.1. Download e Preprocessamento

```bash
cd ../data/scripts
python download_nasa.py --dataset msl

python preprocess_nasa.py \
  --input ../raw/nasa/ \
  --output ../processed/nasa/msl/ \
  --dataset msl
```

#### 2.2. Treinar Modelos

```bash
cd ../../experiments

# VAE
python train_baseline.py \
  --model vae \
  --epochs 50 \
  --gpu \
  --data-dir ../data/processed/nasa/msl \
  --output-dir ../results/v2/nasa_msl/vae

# GANomaly
python train_baseline.py \
  --model ganomaly \
  --epochs 50 \
  --gpu \
  --data-dir ../data/processed/nasa/msl \
  --output-dir ../results/v2/nasa_msl/ganomaly
```

#### 2.3. Avaliar

```bash
python evaluate_pointwise.py \
  --model vae \
  --checkpoint ../results/v2/nasa_msl/vae/baseline/best_model.pt \
  --data-dir ../data/processed/nasa/msl \
  --output-dir ../results/v2/nasa_msl/vae/baseline

python evaluate_pointwise.py \
  --model ganomaly \
  --checkpoint ../results/v2/nasa_msl/ganomaly/baseline/best_model.pt \
  --data-dir ../data/processed/nasa/msl \
  --output-dir ../results/v2/nasa_msl/ganomaly/baseline
```

### Experimento 3: NASA SMAP Dataset

#### 3.1. Download e Preprocessamento

```bash
cd ../data/scripts
python download_nasa.py --dataset smap

python preprocess_nasa.py \
  --input ../raw/nasa/ \
  --output ../processed/nasa/smap/ \
  --dataset smap
```

#### 3.2. Treinar Modelos

```bash
cd ../../experiments

# VAE
python train_baseline.py \
  --model vae \
  --epochs 50 \
  --gpu \
  --data-dir ../data/processed/nasa/smap \
  --output-dir ../results/v2/nasa_smap/vae

# GANomaly
python train_baseline.py \
  --model ganomaly \
  --epochs 50 \
  --gpu \
  --data-dir ../data/processed/nasa/smap \
  --output-dir ../results/v2/nasa_smap/ganomaly
```

#### 3.3. Avaliar

```bash
python evaluate_pointwise.py \
  --model vae \
  --checkpoint ../results/v2/nasa_smap/vae/baseline/best_model.pt \
  --data-dir ../data/processed/nasa/smap \
  --output-dir ../results/v2/nasa_smap/vae/baseline

python evaluate_pointwise.py \
  --model ganomaly \
  --checkpoint ../results/v2/nasa_smap/ganomaly/baseline/best_model.pt \
  --data-dir ../data/processed/nasa/smap \
  --output-dir ../results/v2/nasa_smap/ganomaly/baseline
```

### Experimento 4: Multi-Run (Estabilidade)

Para análise de variância e estabilidade dos modelos:

```bash
cd experiments

# VAE - 5 execuções com diferentes seeds
python run_multiple_experiments.py \
  --models vae \
  --n-runs 5 \
  --epochs 50 \
  --start-seed 42

# GANomaly - 5 execuções
python run_multiple_experiments.py \
  --models ganomaly \
  --n-runs 5 \
  --epochs 50 \
  --start-seed 42
```

**Saída esperada:**

- `results/multi_run_experiments/vae_all_runs.json`
- `results/multi_run_experiments/ganomaly_all_runs.json`

## 📊 Geração de Gráficos

### Gráficos Usados no TCC

Para gerar apenas os gráficos que aparecem no TCC final:

```bash
cd experiments
python generate_used_charts.py
```

**Saída esperada** (em `../used charts v2/`):

- `performance_comparison_global.png` - Comparação de performance
- `variance_comparison.png` - Análise de estabilidade
- `dataset_difficulty_progression.png` - Dificuldade dos datasets
- `confusion_matrices_*.png` - Matrizes de confusão (3 datasets)
- `roc_comparison_*.png` - Curvas ROC
- `pr_comparison_*.png` - Curvas Precision-Recall
- `training_convergence_synthetic.png` - Convergência de treinamento
- `gpu_speedup.png` - Aceleração GPU
- `window_vs_point_metrics.png` - Comparação de métricas

### Todos os Gráficos

Para gerar todos os gráficos (incluindo análises adicionais):

```bash
python generate_all_plots.py --individual-only
python generate_all_plots.py --comparisons-only
```

## 🎯 Benchmarking

Para medir performance GPU vs CPU:

```bash
# VAE
python benchmark.py \
  --model vae \
  --checkpoint ../results/v2/vae/baseline/best_model.pt \
  --cpu-vs-gpu

# GANomaly
python benchmark.py \
  --model ganomaly \
  --checkpoint ../results/v2/ganomaly/baseline/best_model.pt \
  --cpu-vs-gpu
```
