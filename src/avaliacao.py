"""Divisões temporais, modelos, tuning com janelas expansivas e métricas."""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import stats

SEMENTE = 42

# --- Divisões temporais -----------------------------------------------------
FIM_DESENVOLVIMENTO = pd.Timestamp("2025-12-31")   # treino + validação
INICIO_TESTE = pd.Timestamp("2026-01-01")          # teste final (nunca usado para escolher nada)

# Validação com janela expansiva: cada dobra treina com tudo antes do início e
# valida nos 6 meses seguintes.
DOBRAS = ["2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01"]
DOBRAS_PREVISAO = ["2025-01-01", "2025-07-01"]     # a previsão de vento só existe desde mar/2024


def dividir(tabela: pd.DataFrame, inicio: str | None = None):
    """Separa desenvolvimento (treino + validação) e teste, em ordem cronológica."""
    t = tabela if inicio is None else tabela.loc[inicio:]
    return t.loc[:FIM_DESENVOLVIMENTO], t.loc[INICIO_TESTE:]


def dobras_expansivas(dev: pd.DataFrame, inicios=DOBRAS):
    """Lista de (índices de treino, índices de validação) para a validação temporal."""
    dobras = []
    for i, ini in enumerate(inicios):
        ini = pd.Timestamp(ini)
        fim = pd.Timestamp(inicios[i + 1]) - pd.Timedelta(days=1) if i + 1 < len(inicios) else dev.index.max()
        treino = dev.index[dev.index < ini]
        valid = dev.index[(dev.index >= ini) & (dev.index <= fim)]
        dobras.append((treino, valid))
    return dobras


# --- Métricas ----------------------------------------------------------------
def metricas(y, previsto) -> dict:
    erro = np.asarray(previsto) - np.asarray(y)
    return {"MAE": float(np.mean(np.abs(erro))), "RMSE": float(np.sqrt(np.mean(erro ** 2))), "viés": float(np.mean(erro))}


def diebold_mariano(y, prev_a, prev_b, defasagens: int = 7) -> tuple[float, float]:
    """Teste de Diebold-Mariano (perda = erro absoluto) com variância de Newey-West.

    Diferença negativa = o modelo A erra menos que o B. Retorna (diferença média de MAE, p-valor)."""
    d = np.abs(np.asarray(prev_a) - np.asarray(y)) - np.abs(np.asarray(prev_b) - np.asarray(y))
    n, media = len(d), d.mean()
    dc = d - media
    var = np.sum(dc ** 2) / n
    for k in range(1, defasagens + 1):
        var += 2 * (1 - k / (defasagens + 1)) * np.sum(dc[k:] * dc[:-k]) / n
    estat = media / np.sqrt(var / n)
    return float(media), float(2 * (1 - stats.norm.cdf(abs(estat))))


# --- Modelos -----------------------------------------------------------------
def criar_modelo(nome: str, **params):
    if nome == "Regressão Ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), Ridge(**params))
    if nome == "Random Forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=300, random_state=SEMENTE, n_jobs=-1, **params)
    if nome == "LightGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=SEMENTE, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             verbose=-1, **params)
    if nome == "TabPFN":
        from tabpfn import TabPFNRegressor
        return TabPFNRegressor(random_state=SEMENTE, **params)
    raise ValueError(nome)


GRADES = {
    "Regressão Ridge": {"alpha": [0.1, 1.0, 10.0, 100.0]},
    "Random Forest": {"max_depth": [6, 12], "min_samples_leaf": [3, 10], "max_features": [0.5, 1.0]},
    "LightGBM": {"n_estimators": [100, 300, 600], "learning_rate": [0.02, 0.05], "num_leaves": [4, 7, 15],
                 "min_child_samples": [10, 30]},
    "TabPFN": {},   # usado com a configuração padrão (não precisa de tuning)
}


def combinacoes(grade: dict):
    chaves = list(grade)
    for valores in itertools.product(*[grade[c] for c in chaves]):
        yield dict(zip(chaves, valores))


def validar(nome: str, params: dict, dev: pd.DataFrame, atributos: list, dobras) -> float:
    """MAE médio nas dobras de validação temporal."""
    maes = []
    for treino, valid in dobras:
        m = criar_modelo(nome, **params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(dev.loc[treino, atributos], dev.loc[treino, "fc"])
            prev = m.predict(dev.loc[valid, atributos])
        maes.append(metricas(dev.loc[valid, "fc"], prev)["MAE"])
    return float(np.mean(maes))


def ajustar(nome: str, dev: pd.DataFrame, atributos: list, dobras) -> tuple[dict, float]:
    """Escolhe os hiperparâmetros com menor MAE de validação temporal."""
    resultados = [(validar(nome, p, dev, atributos, dobras), p) for p in combinacoes(GRADES[nome])]
    mae, melhor = min(resultados, key=lambda r: r[0])
    return melhor, mae


def treinar_e_prever(nome: str, params: dict, treino: pd.DataFrame, alvo: pd.DataFrame, atributos: list):
    m = criar_modelo(nome, **params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(treino[atributos], treino["fc"])
        return m, m.predict(alvo[atributos])


def validar_baseline(coluna: str, dev: pd.DataFrame, dobras) -> float:
    return float(np.mean([metricas(dev.loc[v, "fc"], dev.loc[v, coluna])["MAE"] for _, v in dobras]))


def rodar_experimento(tabela: pd.DataFrame, conjuntos: dict, modelos: list, inicio: str | None = None,
                      inicios_dobras=DOBRAS, baselines=("baseline_ontem", "baseline_semana_anterior")):
    """Roda todos os conjuntos de atributos x modelos com as MESMAS divisões temporais.

    Para cada combinação: escolhe hiperparâmetros na validação temporal (janelas expansivas),
    treina com todo o desenvolvimento e avalia uma única vez no teste.
    Retorna (tabela de resultados, previsões no teste)."""
    dev, teste = dividir(tabela, inicio)
    dobras = dobras_expansivas(dev, inicios_dobras)
    linhas, previsoes = [], {}
    for col in baselines:
        m = metricas(teste["fc"], teste[col])
        nome = {"baseline_ontem": "Baseline: repetir ontem",
                "baseline_semana_anterior": "Baseline: repetir semana anterior"}[col]
        linhas.append({"atributos": "-", "modelo": nome, "MAE validação": validar_baseline(col, dev, dobras),
                       "MAE teste": m["MAE"], "RMSE teste": m["RMSE"], "parâmetros": "-"})
        previsoes[("-", nome)] = teste[col].to_numpy()
    for conjunto, atributos in conjuntos.items():
        for modelo in modelos:
            params, mae_val = ajustar(modelo, dev, atributos, dobras)
            _, prev = treinar_e_prever(modelo, params, dev, teste, atributos)
            m = metricas(teste["fc"], prev)
            linhas.append({"atributos": conjunto, "modelo": modelo, "MAE validação": mae_val,
                           "MAE teste": m["MAE"], "RMSE teste": m["RMSE"], "parâmetros": params})
            previsoes[(conjunto, modelo)] = prev
    return pd.DataFrame(linhas), previsoes, dev, teste
